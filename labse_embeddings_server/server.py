import asyncio
import json
import logging
import math
import multiprocessing as mp
import os
import random
import signal
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from huggingface_hub import snapshot_download
from vecalign.dp_utils import make_alignment_types, make_doc_embedding, vecalign

try:
    from vecalign.dp_utils import yield_overlaps
except ImportError:  # pragma: no cover - fallback depending on vecalign commit
    from vecalign.overlap import yield_overlaps

# --- H100 Server Configuration ---
MODEL_ID = os.getenv("MODEL_ID", "sentence-transformers/LaBSE")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "512"))
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "256"))
FP16 = os.getenv("FP16", "true").strip().lower() in {"1", "true", "yes"}
ALIGNMENT_MAX_SIZE = int(os.getenv("ALIGNMENT_MAX_SIZE", "4"))
DEL_PERCENTILE_FRAC = float(os.getenv("DEL_PERCENTILE_FRAC", "0.2"))
SEARCH_BUFFER_SIZE = int(os.getenv("SEARCH_BUFFER_SIZE", "5"))
MAX_SIZE_FULL_DP = int(os.getenv("MAX_SIZE_FULL_DP", "300"))
COSTS_SAMPLE_SIZE = int(os.getenv("COSTS_SAMPLE_SIZE", "20000"))
NUM_SAMPS_FOR_NORM = int(os.getenv("NUM_SAMPS_FOR_NORM", "100"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/workspace/outputs"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

_WORKER_CTX: dict[str, Any] = {}
_EXECUTOR: ProcessPoolExecutor | None = None
_GPU_IDS: list[str] = []
_WORKER_INFO: list[dict[str, Any]] = []


def setup_logging(role: str = "main") -> logging.Logger:
    logger = logging.getLogger(f"vecalign_server.{role}")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | pid=%(process)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
    logger.propagate = False
    return logger


logger = setup_logging("main")


def detect_gpus() -> list[str]:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() != "all":
        return [g.strip() for g in visible.split(",") if g.strip()]
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def clean_sentences(sents: list[Any]) -> list[str]:
    """Ensures every sentence is a non-empty single-line string so indices match vecalign."""
    cleaned: list[str] = []
    for s in sents:
        line = " ".join(str(s).splitlines()).strip()
        if line:
            cleaned.append(line)
    return cleaned


def _inspect_model_placement(model: Any, torch_mod: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": bool(torch_mod.cuda.is_available()),
        "device_name": "cpu",
        "compute_capability": None,
        "param_device": "unknown",
        "param_dtype": "unknown",
    }
    if torch_mod.cuda.is_available():
        info["device_name"] = torch_mod.cuda.get_device_name(0)
        major, minor = torch_mod.cuda.get_device_capability(0)
        info["compute_capability"] = f"{major}.{minor}"

    first_param = next(model.parameters(), None)
    if first_param is not None:
        info["param_device"] = str(first_param.device)
        info["param_dtype"] = str(first_param.dtype)

    return info


def _align_single_article_from_lookup(
    en_sents: list[str],
    hi_sents: list[str],
    sent2line: dict[str, int],
    line_embeddings: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    n_en = len(en_sents)
    n_hi = len(hi_sents)

    if n_en == 0 or n_hi == 0:
        missing_en = [{"index": i, "text": s} for i, s in enumerate(en_sents)]
        extra_hi = [{"index": j, "text": s} for j, s in enumerate(hi_sents)]
        return {
            "sentences_en": [],
            "sentences_hi": [],
            "bead_types": [],
            "bead_type_counts": {},
            "alignment_beads": [],
            "alignment_costs": [],
            "alignment_cost_mean": None,
            "missing_en": missing_en,
            "missing_en_count": len(missing_en),
            "extra_hi": extra_hi,
            "extra_hi_count": len(extra_hi),
            "original_sentence_count_en": n_en,
            "original_sentence_count_hi": n_hi,
            "en_coverage": 0.0,
            "hi_coverage": 0.0,
            "alignment_status": "empty_sentences",
        }

    # Fast path for 1-sentence articles (avoids zero-variance sampling in vecalign norm)
    if n_en == 1 and n_hi == 1:
        idx0 = sent2line[en_sents[0]]
        idx1 = sent2line[hi_sents[0]]
        cos_sim = float(np.dot(line_embeddings[idx0], line_embeddings[idx1]))
        cost = round(max(0.0, 1.0 - cos_sim), 6)
        return {
            "sentences_en": [en_sents[0]],
            "sentences_hi": [hi_sents[0]],
            "bead_types": ["1:1"],
            "bead_type_counts": {"1:1": 1},
            "alignment_beads": [
                {"en_indices": [0], "hi_indices": [0], "type": "1:1", "cost": cost}
            ],
            "alignment_costs": [cost],
            "alignment_cost_mean": cost,
            "missing_en": [],
            "missing_en_count": 0,
            "extra_hi": [],
            "extra_hi_count": 0,
            "original_sentence_count_en": 1,
            "original_sentence_count_hi": 1,
            "en_coverage": 1.0,
            "hi_coverage": 1.0,
            "alignment_status": "ok",
        }

    alignment_max_size = cfg["alignment_max_size"]
    vecs0 = make_doc_embedding(sent2line, line_embeddings, en_sents, alignment_max_size)
    vecs1 = make_doc_embedding(sent2line, line_embeddings, hi_sents, alignment_max_size)

    final_alignment_types = make_alignment_types(alignment_max_size)
    width_over2 = math.ceil(alignment_max_size / 2.0) + cfg["search_buffer_size"]

    # Deterministic sampling per document for reproducible alignment costs
    random.seed(42)
    np.random.seed(42)

    stack = vecalign(
        vecs0=vecs0,
        vecs1=vecs1,
        final_alignment_types=final_alignment_types,
        del_percentile_frac=cfg["del_percentile_frac"],
        width_over2=width_over2,
        max_size_full_dp=cfg["max_size_full_dp"],
        costs_sample_size=cfg["costs_sample_size"],
        num_samps_for_norm=cfg["num_samps_for_norm"],
    )

    raw_alignments = stack[0]["final_alignments"]
    raw_scores = stack[0]["alignment_scores"]

    aligned_en: list[str] = []
    aligned_hi: list[str] = []
    bead_types: list[str] = []
    alignment_costs: list[float] = []
    alignment_beads: list[dict[str, Any]] = []
    missing_en: list[dict[str, Any]] = []
    extra_hi: list[dict[str, Any]] = []
    all_bead_counter: Counter[str] = Counter()
    covered_en = 0
    covered_hi = 0

    for (src_ids, tgt_ids), raw_score in zip(raw_alignments, raw_scores):
        src_list = [int(i) for i in src_ids]
        tgt_list = [int(j) for j in tgt_ids]
        n_src, n_tgt = len(src_list), len(tgt_list)
        b_type = f"{n_src}:{n_tgt}"
        cost_val = round(float(raw_score), 6)

        all_bead_counter[b_type] += 1
        alignment_beads.append(
            {
                "en_indices": src_list,
                "hi_indices": tgt_list,
                "type": b_type,
                "cost": cost_val,
            }
        )

        if n_src > 0 and n_tgt > 0:
            aligned_en.append(" ".join(en_sents[i] for i in src_list))
            aligned_hi.append(" ".join(hi_sents[j] for j in tgt_list))
            bead_types.append(b_type)
            alignment_costs.append(cost_val)
            covered_en += n_src
            covered_hi += n_tgt
        elif n_src > 0 and n_tgt == 0:
            for i in src_list:
                missing_en.append({"index": i, "text": en_sents[i]})
        elif n_src == 0 and n_tgt > 0:
            for j in tgt_list:
                extra_hi.append({"index": j, "text": hi_sents[j]})

    status = "ok" if aligned_en else "no_aligned_pairs"
    cost_mean = (
        round(sum(alignment_costs) / len(alignment_costs), 6) if alignment_costs else None
    )

    return {
        "sentences_en": aligned_en,
        "sentences_hi": aligned_hi,
        "bead_types": bead_types,
        "bead_type_counts": dict(all_bead_counter),
        "alignment_beads": alignment_beads,
        "alignment_costs": alignment_costs,
        "alignment_cost_mean": cost_mean,
        "missing_en": missing_en,
        "missing_en_count": len(missing_en),
        "extra_hi": extra_hi,
        "extra_hi_count": len(extra_hi),
        "original_sentence_count_en": n_en,
        "original_sentence_count_hi": n_hi,
        "en_coverage": round(covered_en / n_en, 6),
        "hi_coverage": round(covered_hi / n_hi, 6),
        "alignment_status": status,
    }


def _build_embeddings_and_align(
    items: list[tuple[list[str], list[str]]],
    model: Any,
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    alignment_max_size = cfg["alignment_max_size"]
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    sent2line: dict[str, int] = {}

    def register_doc_overlaps(sents: list[str]) -> None:
        if not sents:
            return
        for ov in yield_overlaps(sents, alignment_max_size):
            norm_ov = ov.strip()
            if norm_ov not in text_to_idx:
                idx = len(unique_texts)
                text_to_idx[norm_ov] = idx
                unique_texts.append(norm_ov)
            else:
                idx = text_to_idx[norm_ov]
            sent2line[ov] = idx
            sent2line[norm_ov] = idx

    for en_sents, hi_sents in items:
        register_doc_overlaps(en_sents)
        register_doc_overlaps(hi_sents)

    if unique_texts:
        embs = model.encode(
            unique_texts,
            batch_size=cfg["batch_size"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # Cast to float32 to match Vecalign binary format & prevent fp16 square overflow
        line_embeddings = np.asarray(embs, dtype=np.float32)
    else:
        line_embeddings = np.zeros((0, 768), dtype=np.float32)

    results = [
        _align_single_article_from_lookup(en_sents, hi_sents, sent2line, line_embeddings, cfg)
        for en_sents, hi_sents in items
    ]
    return results, len(unique_texts)


def _init_worker(gpu_queue: Any, model_cfg: dict[str, Any]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gpu_id = gpu_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    wlog = setup_logging(f"gpu.{gpu_id}")
    t0 = time.perf_counter()

    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        wlog.error("CUDA is NOT available on assigned GPU %s! Aborting worker.", gpu_id)
        raise RuntimeError(f"CUDA unavailable in worker assigned to GPU {gpu_id}")

    torch.set_float32_matmul_precision("high")

    model = SentenceTransformer(model_cfg["model_path"], device="cuda")
    model.max_seq_length = model_cfg["max_seq_length"]
    if model_cfg["fp16"]:
        model.half()
    model.eval()

    # Warm up CUDA + Vecalign DP path on 1x1, 1x2, and multi-sentence inputs
    warmup_cfg = {
        "batch_size": model_cfg["batch_size"],
        "alignment_max_size": model_cfg["alignment_max_size"],
        "del_percentile_frac": model_cfg["del_percentile_frac"],
        "search_buffer_size": model_cfg["search_buffer_size"],
        "max_size_full_dp": model_cfg["max_size_full_dp"],
        "costs_sample_size": model_cfg["costs_sample_size"],
        "num_samps_for_norm": model_cfg["num_samps_for_norm"],
    }
    warmup_items = [
        (["Warmup sentence."], ["वार्मअप वाक्य।"]),
        (["First warmup sentence.", "Second warmup sentence."], ["पहला वार्मअप वाक्य।", "दूसरा वाक्य।"]),
        (["Single source sentence."], ["पहला लक्ष्य वाक्य।", "दूसरा लक्ष्य वाक्य।"]),
    ]
    with torch.no_grad():
        _ = _build_embeddings_and_align(warmup_items, model, warmup_cfg)

    torch.cuda.synchronize(0)
    vram_alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
    vram_reserved_mb = torch.cuda.memory_reserved(0) / (1024**2)
    placement = _inspect_model_placement(model, torch)
    init_s = time.perf_counter() - t0

    wlog.info(
        "Ready | physical_gpu=%s | device='%s' (sm_%s) | param_device=%s | dtype=%s | "
        "vram_alloc=%.1fMB | vram_reserved=%.1fMB | init_time=%.2fs",
        gpu_id,
        placement["device_name"],
        placement["compute_capability"],
        placement["param_device"],
        placement["param_dtype"],
        vram_alloc_mb,
        vram_reserved_mb,
        init_s,
    )

    global _WORKER_CTX
    _WORKER_CTX = {
        "gpu_id": gpu_id,
        "pid": os.getpid(),
        "model": model,
        "logger": wlog,
        "placement": placement,
        "vram_alloc_mb": round(vram_alloc_mb, 1),
    }


def _probe_worker_status() -> dict[str, Any]:
    import torch

    vram_alloc_mb = (
        round(torch.cuda.memory_allocated(0) / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "gpu_id": _WORKER_CTX["gpu_id"],
        "pid": _WORKER_CTX["pid"],
        "vram_alloc_mb": vram_alloc_mb,
        **_WORKER_CTX["placement"],
    }


def _align_shard(
    items: list[dict[str, list[str]]],
    align_cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gpu_id = _WORKER_CTX["gpu_id"]
    wlog: logging.Logger = _WORKER_CTX["logger"]
    model = _WORKER_CTX["model"]

    if not items:
        return [], {
            "gpu_id": gpu_id,
            "articles": 0,
            "unique_overlaps": 0,
            "elapsed_ms": 0.0,
            "peak_vram_mb": 0.0,
        }

    import torch

    torch.cuda.synchronize(0)
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()

    cleaned_items = [
        (clean_sentences(item["sentences_en"]), clean_sentences(item["sentences_hi"]))
        for item in items
    ]

    with torch.no_grad():
        results, unique_overlap_count = _build_embeddings_and_align(
            cleaned_items, model, align_cfg
        )

    torch.cuda.synchronize(0)
    alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
    peak_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
    elapsed_s = time.perf_counter() - t0
    art_per_sec = len(items) / max(elapsed_s, 1e-6)

    wlog.info(
        "Shard done | gpu=%s | articles=%d | unique_overlaps=%d | time=%.3fs (%.1f art/s) | "
        "vram_alloc=%.1fMB | vram_peak=%.1fMB",
        gpu_id,
        len(items),
        unique_overlap_count,
        elapsed_s,
        art_per_sec,
        alloc_mb,
        peak_mb,
    )

    stats = {
        "gpu_id": gpu_id,
        "articles": len(items),
        "unique_overlaps": unique_overlap_count,
        "elapsed_ms": round(elapsed_s * 1000.0, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }
    return results, stats


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _EXECUTOR, _GPU_IDS, _WORKER_INFO
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Pre-warming Hugging Face cache for embedding model '%s'...", MODEL_ID)
    local_model_path = snapshot_download(repo_id=MODEL_ID)

    _GPU_IDS = detect_gpus()
    if not _GPU_IDS:
        raise RuntimeError("No H100 GPUs detected on worker node.")

    logger.info("Detected %d GPU(s): %s. Spawning worker pool...", len(_GPU_IDS), _GPU_IDS)

    model_cfg = {
        "model_path": local_model_path,
        "batch_size": BATCH_SIZE,
        "max_seq_length": MAX_SEQ_LENGTH,
        "fp16": FP16,
        "alignment_max_size": max(2, ALIGNMENT_MAX_SIZE),
        "del_percentile_frac": DEL_PERCENTILE_FRAC,
        "search_buffer_size": SEARCH_BUFFER_SIZE,
        "max_size_full_dp": MAX_SIZE_FULL_DP,
        "costs_sample_size": COSTS_SAMPLE_SIZE,
        "num_samps_for_norm": NUM_SAMPS_FOR_NORM,
    }

    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    gpu_queue = manager.Queue()
    for gid in _GPU_IDS:
        gpu_queue.put(gid)

    _EXECUTOR = ProcessPoolExecutor(
        max_workers=len(_GPU_IDS),
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(gpu_queue, model_cfg),
    )

    loop = asyncio.get_running_loop()
    probe_tasks = [loop.run_in_executor(_EXECUTOR, _probe_worker_status) for _ in _GPU_IDS]
    _WORKER_INFO = sorted(await asyncio.gather(*probe_tasks), key=lambda w: w["gpu_id"])
    logger.info("All %d GPU worker(s) warmed up and ready.", len(_WORKER_INFO))

    yield
    if _EXECUTOR:
        logger.info("Shutting down GPU worker pool...")
        _EXECUTOR.shutdown(wait=True)


app = FastAPI(title="Vecalign + LaBSE EN-HI Sentence Aligner (H100)", lifespan=lifespan)


def _extract_article_record(obj: dict[str, Any], line_no: int) -> dict[str, Any]:
    sentences_en = obj.get("sentences_en")
    sentences_hi = obj.get("sentences_hi")
    if not isinstance(sentences_en, list) or not isinstance(sentences_hi, list):
        raise ValueError(
            f"Line {line_no}: JSONL record must contain list fields 'sentences_en' and 'sentences_hi'."
        )

    item = dict(obj)
    item["query"] = obj.get("query", "")
    item["article_index"] = obj.get("article_index", 0)
    item["url"] = obj.get("url", "") or ""
    item["title_en"] = obj.get("title_en") or obj.get("title") or ""
    item["title_hi"] = obj.get("title_hi") or ""
    item["sentences_en"] = [str(s) for s in sentences_en]
    item["sentences_hi"] = [str(s) for s in sentences_hi]
    return item


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "gpus_active": len(_GPU_IDS),
        "gpu_ids": _GPU_IDS,
        "workers": _WORKER_INFO,
        "batch_size": BATCH_SIZE,
        "max_seq_length": MAX_SEQ_LENGTH,
        "fp16": FP16,
        "alignment_max_size": max(2, ALIGNMENT_MAX_SIZE),
        "del_percentile_frac": DEL_PERCENTILE_FRAC,
        "search_buffer_size": SEARCH_BUFFER_SIZE,
        "max_size_full_dp": MAX_SIZE_FULL_DP,
        "costs_sample_size": COSTS_SAMPLE_SIZE,
        "num_samps_for_norm": NUM_SAMPS_FOR_NORM,
    }


@app.post("/align")
async def align_jsonl(
    file: UploadFile = File(...),
    alignment_max_size: int = Query(
        default=max(2, ALIGNMENT_MAX_SIZE),
        ge=2,
        le=10,
        description="Max N+M sentences in an N:M alignment bead (must be >= 2)",
    ),
    del_percentile_frac: float = Query(
        default=DEL_PERCENTILE_FRAC,
        ge=0.0,
        le=1.0,
        description="Deletion penalty percentile of sampled cost matrix",
    ),
    search_buffer_size: int = Query(
        default=SEARCH_BUFFER_SIZE,
        ge=1,
        description="One-sided FastDTW DP search buffer width",
    ),
    max_size_full_dp: int = Query(
        default=MAX_SIZE_FULL_DP,
        ge=10,
        description="Threshold below which full N^2 DP is used instead of FastDTW",
    ),
    costs_sample_size: int = Query(
        default=COSTS_SAMPLE_SIZE,
        ge=100,
        description="Sample size for estimating deletion penalty percentile",
    ),
    num_samps_for_norm: int = Query(
        default=NUM_SAMPS_FOR_NORM,
        ge=10,
        description="Random background samples for Vecalign cosine normalization",
    ),
    keep_raw_sentences: bool = Query(
        default=False,
        description="Preserve pre-alignment raw_sentences_en and raw_sentences_hi in output",
    ),
    save_to_fsx: bool = Query(
        default=True,
        description="Also write aligned JSONL to /workspace/outputs",
    ),
) -> Response:
    req_t0 = time.perf_counter()
    raw_bytes = await file.read()
    lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="Uploaded JSONL file is empty.")

    articles: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {idx}: JSON value must be an object.")
            articles.append(_extract_article_record(obj, idx))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    align_cfg = {
        "batch_size": BATCH_SIZE,
        "alignment_max_size": alignment_max_size,
        "del_percentile_frac": del_percentile_frac,
        "search_buffer_size": search_buffer_size,
        "max_size_full_dp": max_size_full_dp,
        "costs_sample_size": costs_sample_size,
        "num_samps_for_norm": num_samps_for_norm,
    }

    num_workers = min(len(_GPU_IDS), len(articles))
    chunk_size = (len(articles) + num_workers - 1) // num_workers
    shards = [
        [
            {"sentences_en": art["sentences_en"], "sentences_hi": art["sentences_hi"]}
            for art in articles[i : i + chunk_size]
        ]
        for i in range(0, len(articles), chunk_size)
    ]

    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_EXECUTOR, _align_shard, shard, align_cfg)
        for shard in shards
    ]
    shard_outputs = await asyncio.gather(*tasks)
    aligned_results = [res for group, _ in shard_outputs for res in group]
    shard_stats = sorted([stat for _, stat in shard_outputs], key=lambda s: s["gpu_id"])

    gpu_summary = "; ".join(
        f"gpu{s['gpu_id']}:{s['articles']}art/{s['unique_overlaps']}ov/{s['elapsed_ms']}ms/peak{s['peak_vram_mb']}MB"
        for s in shard_stats
    )
    total_ms = (time.perf_counter() - req_t0) * 1000.0
    logger.info(
        "Batch '%s' complete | articles=%d | shards=%d | total_ms=%.1f | [%s]",
        file.filename or "upload.jsonl",
        len(articles),
        len(shards),
        total_ms,
        gpu_summary,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    output_lines: list[str] = []

    for art, res in zip(articles, aligned_results):
        out_record: dict[str, Any] = {
            "query": art["query"],
            "article_index": art["article_index"],
            "url": art["url"],
            "title_en": art["title_en"],
            "title_hi": art["title_hi"],
            "sentences_en": res["sentences_en"],
            "sentences_hi": res["sentences_hi"],
            "sentence_count_en": len(res["sentences_en"]),
            "sentence_count_hi": len(res["sentences_hi"]),
            "aligned_pair_count": len(res["sentences_en"]),
            "original_sentence_count_en": res["original_sentence_count_en"],
            "original_sentence_count_hi": res["original_sentence_count_hi"],
            "bead_types": res["bead_types"],
            "bead_type_counts": res["bead_type_counts"],
            "alignment_beads": res["alignment_beads"],
            "alignment_costs": res["alignment_costs"],
            "alignment_cost_mean": res["alignment_cost_mean"],
            "missing_en": res["missing_en"],
            "missing_en_count": res["missing_en_count"],
            "extra_hi": res["extra_hi"],
            "extra_hi_count": res["extra_hi_count"],
            "en_coverage": res["en_coverage"],
            "hi_coverage": res["hi_coverage"],
            "alignment_status": res["alignment_status"],
            "segmentation_model": art.get("segmentation_model") or art.get("model"),
            "source_translated_at": art.get("source_translated_at"),
            "source_segmented_at": art.get("segmented_at") or art.get("source_segmented_at"),
            "aligned_at": now_iso,
            "alignment_model": MODEL_ID,
        }
        if "_idx" in art:
            out_record["_idx"] = art["_idx"]
        if keep_raw_sentences:
            out_record["raw_sentences_en"] = art["sentences_en"]
            out_record["raw_sentences_hi"] = art["sentences_hi"]

        output_lines.append(json.dumps(out_record, ensure_ascii=False))

    payload = "\n".join(output_lines) + "\n"

    if save_to_fsx:
        safe_name = Path(file.filename or "aligned.jsonl").name
        out_path = OUTPUT_DIR / f"aligned_{safe_name}"
        out_path.write_text(payload, encoding="utf-8")

    return Response(
        content=payload,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="aligned_{Path(file.filename or "output.jsonl").name}"',
            "X-GPUs-Used": ",".join(s["gpu_id"] for s in shard_stats),
            "X-GPU-Stats": gpu_summary,
        },
    )
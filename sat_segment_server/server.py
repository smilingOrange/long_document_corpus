import asyncio
import json
import logging
import multiprocessing as mp
import os
import re
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

# --- H100 Server Configuration ---
MODEL_ID = os.getenv("MODEL_ID", "sat-12l-sm")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "256"))
BLOCK_SIZE = int(os.getenv("BLOCK_SIZE", "512"))
STRIDE = int(os.getenv("STRIDE", "64"))
WEIGHTING = os.getenv("WEIGHTING", "uniform")
DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD")) if os.getenv("THRESHOLD") else None
FP16 = os.getenv("FP16", "true").strip().lower() in {"1", "true", "yes"}
OPTIMIZE = os.getenv("OPTIMIZE", "true").strip().lower() in {"1", "true", "yes"}
ORT_PROVIDERS = [p.strip() for p in os.getenv("ORT_PROVIDERS", "").split(",") if p.strip()] or None
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/workspace/outputs"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

_WORKER_CTX: dict[str, Any] = {}
_EXECUTOR: ProcessPoolExecutor | None = None
_GPU_IDS: list[str] = []
_WORKER_INFO: list[dict[str, Any]] = []


def setup_logging(role: str = "main") -> logging.Logger:
    """Configures unbuffered stdout logging for both the main server and spawned GPU workers."""
    logger = logging.getLogger(f"sat_server.{role}")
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


def strip_structural_markdown(text: str) -> str:
    """Strips purely structural Markdown syntax, matching verify_sentence_segmentation.py."""
    if not text:
        return ""
    cleaned = re.sub(r"(?m)^\s*(?:```|~~~).*$", "", text)
    cleaned = re.sub(r"(?m)^\s*(?:[-*_]\s*){3,}$", "", cleaned)
    cleaned = re.sub(
        r"(?m)^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?m)^\s*(?:>\s*)+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s+", "", cleaned)
    cleaned = re.sub(
        r"(?m)^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__(.+?)__", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned


def preprocess_text(text: str, strip_markdown: bool) -> str:
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_markdown:
        normalized = strip_structural_markdown(normalized)
    return normalized


def _inspect_sat_placement(sat: Any, torch_mod: Any) -> dict[str, Any]:
    """Inspects actual model parameter device/dtype or ONNX Runtime providers."""
    info: dict[str, Any] = {
        "cuda_available": bool(torch_mod.cuda.is_available()),
        "device_name": "cpu",
        "compute_capability": None,
        "param_device": "unknown",
        "param_dtype": "unknown",
        "ort_providers": None,
    }
    if torch_mod.cuda.is_available():
        info["device_name"] = torch_mod.cuda.get_device_name(0)
        major, minor = torch_mod.cuda.get_device_capability(0)
        info["compute_capability"] = f"{major}.{minor}"

    ort_session = getattr(sat, "ort_session", None)
    if ort_session is not None and hasattr(ort_session, "get_providers"):
        info["ort_providers"] = ort_session.get_providers()
        info["param_device"] = "onnxruntime"

    model_obj = getattr(sat, "model", None)
    if model_obj is not None and hasattr(model_obj, "parameters"):
        first_param = next(model_obj.parameters(), None)
        if first_param is not None:
            info["param_device"] = str(first_param.device)
            info["param_dtype"] = str(first_param.dtype)

    return info


def _init_worker(gpu_queue: Any, model_cfg: dict[str, Any]) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    gpu_id = gpu_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    wlog = setup_logging(f"gpu.{gpu_id}")
    t0 = time.perf_counter()

    import torch
    from wtpsplit import SaT

    if not model_cfg["ort_providers"] and not torch.cuda.is_available():
        wlog.error("CUDA is NOT available on assigned GPU %s! Aborting worker.", gpu_id)
        raise RuntimeError(f"CUDA unavailable in worker assigned to GPU {gpu_id}")

    torch.set_float32_matmul_precision("high")

    sat_kwargs: dict[str, Any] = {}
    model_name = model_cfg["model"]
    if "/" in model_name or os.path.exists(model_name):
        sat_kwargs["hub_prefix"] = None
    if model_cfg["ort_providers"]:
        sat_kwargs["ort_providers"] = model_cfg["ort_providers"]

    sat = SaT(model_name, **sat_kwargs)

    if not model_cfg["ort_providers"]:
        sat.to("cuda")
        if model_cfg["fp16"]:
            sat.half()
        if model_cfg["optimize"]:
            sat.optimize()

    # Warm up CUDA / TorchInductor graphs before serving live requests
    _ = list(
        sat.split(
            [
                "Warmup sentence for English segmentation on H100.",
                "हिंदी वाक्य विभाजन के लिए वार्मअप वाक्य।",
            ],
            stride=model_cfg["stride"],
            block_size=model_cfg["block_size"],
            batch_size=model_cfg["batch_size"],
            weighting=model_cfg["weighting"],
        )
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize(0)
        vram_alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
        vram_reserved_mb = torch.cuda.memory_reserved(0) / (1024**2)
    else:
        vram_alloc_mb = 0.0
        vram_reserved_mb = 0.0

    placement = _inspect_sat_placement(sat, torch)
    init_s = time.perf_counter() - t0

    wlog.info(
        "Ready | physical_gpu=%s | device='%s' (sm_%s) | param_device=%s | dtype=%s | "
        "ort_providers=%s | vram_alloc=%.1fMB | vram_reserved=%.1fMB | init_time=%.2fs",
        gpu_id,
        placement["device_name"],
        placement["compute_capability"],
        placement["param_device"],
        placement["param_dtype"],
        placement["ort_providers"],
        vram_alloc_mb,
        vram_reserved_mb,
        init_s,
    )

    global _WORKER_CTX
    _WORKER_CTX = {
        "gpu_id": gpu_id,
        "pid": os.getpid(),
        "sat": sat,
        "logger": wlog,
        "placement": placement,
        "vram_alloc_mb": round(vram_alloc_mb, 1),
    }


def _probe_worker_status() -> dict[str, Any]:
    """Returns initialized GPU placement metadata from a worker process."""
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


def _segment_shard(
    items: list[dict[str, str]],
    split_cfg: dict[str, Any],
) -> tuple[list[tuple[list[str], list[str]]], dict[str, Any]]:
    """Segments a shard of {markdown_en, markdown_hi} dicts in one batched sat.split() call."""
    gpu_id = _WORKER_CTX["gpu_id"]
    wlog: logging.Logger = _WORKER_CTX["logger"]
    sat = _WORKER_CTX["sat"]

    if not items:
        return [], {"gpu_id": gpu_id, "articles": 0, "elapsed_ms": 0.0, "peak_vram_mb": 0.0}

    import torch

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.perf_counter()

    raw_texts: list[str] = []
    for item in items:
        raw_texts.append(item["markdown_en"])
        raw_texts.append(item["markdown_hi"])

    prepared = [preprocess_text(t, split_cfg["strip_markdown"]) for t in raw_texts]
    non_empty_indices = [i for i, t in enumerate(prepared) if t.strip()]
    split_results: list[list[str]] = [[] for _ in raw_texts]

    if non_empty_indices:
        inputs = [prepared[i] for i in non_empty_indices]
        split_kwargs: dict[str, Any] = {
            "stride": split_cfg["stride"],
            "block_size": split_cfg["block_size"],
            "batch_size": split_cfg["batch_size"],
            "weighting": split_cfg["weighting"],
            "strip_whitespace": True,
            "remove_whitespace_before_inference": split_cfg["remove_whitespace_before_inference"],
        }
        if split_cfg["threshold"] is not None:
            split_kwargs["threshold"] = split_cfg["threshold"]

        outputs = list(sat.split(inputs, **split_kwargs))
        for idx, sent_list in zip(non_empty_indices, outputs):
            split_results[idx] = [s.strip() for s in sent_list if s and s.strip()]

    if use_cuda:
        torch.cuda.synchronize(0)
        alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
        peak_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
    else:
        alloc_mb = 0.0
        peak_mb = 0.0

    elapsed_s = time.perf_counter() - t0
    art_per_sec = len(items) / max(elapsed_s, 1e-6)

    wlog.info(
        "Shard done | gpu=%s | articles=%d | non_empty_texts=%d | time=%.3fs (%.1f art/s) | "
        "vram_alloc=%.1fMB | vram_peak=%.1fMB",
        gpu_id,
        len(items),
        len(non_empty_indices),
        elapsed_s,
        art_per_sec,
        alloc_mb,
        peak_mb,
    )

    pairs = [(split_results[2 * i], split_results[2 * i + 1]) for i in range(len(items))]
    stats = {
        "gpu_id": gpu_id,
        "articles": len(items),
        "elapsed_ms": round(elapsed_s * 1000.0, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }
    return pairs, stats


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _EXECUTOR, _GPU_IDS, _WORKER_INFO
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if WEIGHTING not in {"uniform", "hat"}:
        raise RuntimeError(f"Invalid WEIGHTING '{WEIGHTING}'; expected 'uniform' or 'hat'.")

    logger.info("Pre-warming Hugging Face cache for model '%s'...", MODEL_ID)
    from wtpsplit import SaT

    warm_kwargs: dict[str, Any] = {}
    if "/" in MODEL_ID or os.path.exists(MODEL_ID):
        warm_kwargs["hub_prefix"] = None
    if ORT_PROVIDERS:
        warm_kwargs["ort_providers"] = ORT_PROVIDERS
    _ = SaT(MODEL_ID, **warm_kwargs)
    del _

    _GPU_IDS = detect_gpus()
    if not _GPU_IDS:
        raise RuntimeError("No H100 GPUs detected on worker node.")

    logger.info("Detected %d GPU(s): %s. Spawning worker pool...", len(_GPU_IDS), _GPU_IDS)

    model_cfg = {
        "model": MODEL_ID,
        "fp16": FP16,
        "optimize": OPTIMIZE,
        "ort_providers": ORT_PROVIDERS,
        "stride": STRIDE,
        "block_size": BLOCK_SIZE,
        "batch_size": BATCH_SIZE,
        "weighting": WEIGHTING,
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

    # Probe all workers to confirm every GPU initialized properly
    loop = asyncio.get_running_loop()
    probe_tasks = [loop.run_in_executor(_EXECUTOR, _probe_worker_status) for _ in _GPU_IDS]
    _WORKER_INFO = sorted(await asyncio.gather(*probe_tasks), key=lambda w: w["gpu_id"])
    logger.info("All %d GPU worker(s) warmed up and ready.", len(_WORKER_INFO))

    yield
    if _EXECUTOR:
        logger.info("Shutting down GPU worker pool...")
        _EXECUTOR.shutdown(wait=True)


app = FastAPI(title="SaT EN-HI Sentence Segmenter (H100)", lifespan=lifespan)


def _extract_articles_from_line(obj: dict[str, Any], line_no: int) -> list[dict[str, Any]]:
    """Extracts one or more article dicts from a JSONL line (supports flat or query-grouped records)."""
    query = obj.get("query", "")
    if isinstance(obj.get("articles"), list):
        extracted: list[dict[str, Any]] = []
        for idx, art in enumerate(obj["articles"]):
            if not isinstance(art, dict):
                raise ValueError(f"Line {line_no}: 'articles[{idx}]' must be a JSON object.")
            md_en = art.get("markdown_en") if "markdown_en" in art else art.get("markdown")
            md_hi = art.get("markdown_hi")
            if not isinstance(md_en, str) or not isinstance(md_hi, str):
                raise ValueError(
                    f"Line {line_no} article {idx}: requires string 'markdown_en' (or 'markdown') and 'markdown_hi'."
                )
            extracted.append(
                {
                    "query": query,
                    "article_index": art.get("article_index", idx),
                    "url": art.get("url", "") or "",
                    "title_en": art.get("title_en") or art.get("title") or "",
                    "title_hi": art.get("title_hi") or "",
                    "markdown_en": md_en,
                    "markdown_hi": md_hi,
                    "translated_at": art.get("translated_at", obj.get("translated_at")),
                }
            )
        return extracted

    md_en = obj.get("markdown_en") if "markdown_en" in obj else obj.get("markdown")
    md_hi = obj.get("markdown_hi")
    if not isinstance(md_en, str) or not isinstance(md_hi, str):
        raise ValueError(
            f"Line {line_no}: each JSONL record must contain string 'markdown_en' (or 'markdown') and 'markdown_hi'."
        )

    item = dict(obj)
    item["query"] = query
    item["article_index"] = obj.get("article_index", 0)
    item["url"] = obj.get("url", "") or ""
    item["title_en"] = obj.get("title_en") or obj.get("title") or ""
    item["title_hi"] = obj.get("title_hi") or ""
    item["markdown_en"] = md_en
    item["markdown_hi"] = md_hi
    return [item]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "gpus_active": len(_GPU_IDS),
        "gpu_ids": _GPU_IDS,
        "workers": _WORKER_INFO,
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "stride": STRIDE,
        "weighting": WEIGHTING,
        "threshold": DEFAULT_THRESHOLD,
        "fp16": FP16,
        "optimize": OPTIMIZE,
    }


@app.post("/segment")
async def segment_jsonl(
    file: UploadFile = File(...),
    strip_markdown: bool = Query(
        default=True,
        description="Strip structural Markdown syntax (#, *, -, ---, >) before segmentation",
    ),
    keep_markdown: bool = Query(
        default=False,
        description="Include original markdown_en and markdown_hi in returned JSONL records",
    ),
    threshold: float | None = Query(
        default=DEFAULT_THRESHOLD,
        ge=0.0,
        le=1.0,
        description="Optional sentence boundary probability threshold override",
    ),
    block_size: int = Query(default=BLOCK_SIZE, ge=16, description="Token block size for SaT sliding window"),
    stride: int = Query(default=STRIDE, ge=1, description="Token stride for SaT sliding window"),
    weighting: str = Query(default=WEIGHTING, description="Window overlap weighting ('uniform' or 'hat')"),
    remove_whitespace_before_inference: bool = Query(
        default=False,
        description="Pass remove_whitespace_before_inference=True to sat.split()",
    ),
    save_to_fsx: bool = Query(
        default=True,
        description="Also write segmented JSONL to /workspace/outputs",
    ),
) -> Response:
    if weighting not in {"uniform", "hat"}:
        raise HTTPException(status_code=400, detail="weighting must be 'uniform' or 'hat'.")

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
            articles.extend(_extract_articles_from_line(obj, idx))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not articles:
        raise HTTPException(status_code=400, detail="No articles found in uploaded JSONL file.")

    split_cfg = {
        "strip_markdown": strip_markdown,
        "threshold": threshold,
        "block_size": block_size,
        "stride": stride,
        "batch_size": BATCH_SIZE,
        "weighting": weighting,
        "remove_whitespace_before_inference": remove_whitespace_before_inference,
    }

    num_workers = min(len(_GPU_IDS), len(articles))
    chunk_size = (len(articles) + num_workers - 1) // num_workers
    shards = [
        [
            {"markdown_en": art["markdown_en"], "markdown_hi": art["markdown_hi"]}
            for art in articles[i : i + chunk_size]
        ]
        for i in range(0, len(articles), chunk_size)
    ]

    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_EXECUTOR, _segment_shard, shard, split_cfg)
        for shard in shards
    ]
    shard_outputs = await asyncio.gather(*tasks)
    segmented_pairs = [pair for group, _ in shard_outputs for pair in group]
    shard_stats = sorted([stat for _, stat in shard_outputs], key=lambda s: s["gpu_id"])

    gpu_summary = "; ".join(
        f"gpu{s['gpu_id']}:{s['articles']}art/{s['elapsed_ms']}ms/peak{s['peak_vram_mb']}MB"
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

    for art, (sentences_en, sentences_hi) in zip(articles, segmented_pairs):
        out_record: dict[str, Any] = {
            "query": art["query"],
            "article_index": art["article_index"],
            "url": art["url"],
            "title_en": art["title_en"],
            "title_hi": art["title_hi"],
            "sentences_en": sentences_en,
            "sentences_hi": sentences_hi,
            "sentence_count_en": len(sentences_en),
            "sentence_count_hi": len(sentences_hi),
            "source_translated_at": art.get("translated_at"),
            "segmented_at": now_iso,
            "model": MODEL_ID,
        }
        if "_idx" in art:
            out_record["_idx"] = art["_idx"]
        if keep_markdown:
            out_record["markdown_en"] = art["markdown_en"]
            out_record["markdown_hi"] = art["markdown_hi"]

        output_lines.append(json.dumps(out_record, ensure_ascii=False))

    payload = "\n".join(output_lines) + "\n"

    if save_to_fsx:
        safe_name = Path(file.filename or "segmented.jsonl").name
        out_path = OUTPUT_DIR / f"segmented_{safe_name}"
        out_path.write_text(payload, encoding="utf-8")

    return Response(
        content=payload,
        media_type="application/x-ndjson",
        headers={
            "Content-Disposition": f'attachment; filename="segmented_{Path(file.filename or "output.jsonl").name}"',
            "X-GPUs-Used": ",".join(s["gpu_id"] for s in shard_stats),
            "X-GPU-Stats": gpu_summary,
        },
    )
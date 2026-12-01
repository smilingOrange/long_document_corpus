import asyncio
import gc
import json
import multiprocessing as mp
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from huggingface_hub import snapshot_download

MODEL_ID = os.getenv("MODEL_ID", "Unbabel/wmt23-cometkiwi-da-xl")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
OUTPUT_DIR = Path("/workspace/outputs")

_WORKER_MODEL = None
_EXECUTOR: ProcessPoolExecutor | None = None
_GPU_IDS: list[str] = []


def detect_gpus() -> list[str]:
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() != "all":
        return [g.strip() for g in visible.split(",") if g.strip()]
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def _init_worker(gpu_queue: Any, model_ckpt: str) -> None:
    gpu_id = gpu_queue.get()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    from comet import load_from_checkpoint

    torch.set_float32_matmul_precision("high")
    global _WORKER_MODEL
    _WORKER_MODEL = load_from_checkpoint(model_ckpt)
    _WORKER_MODEL.eval()
    _WORKER_MODEL.to("cuda")


def _predict_shard(pairs: list[dict[str, str]], batch_size: int) -> list[float]:
    if not pairs:
        return []

    import torch

    bs = max(1, batch_size)
    while True:
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                result = _WORKER_MODEL.predict(
                    pairs,
                    batch_size=bs,
                    gpus=1,
                    num_workers=0,  # Avoid forking CUDA-initialized DataLoader workers
                    progress_bar=False,
                )
            return [float(s) for s in result.scores]
        except torch.OutOfMemoryError:
            _WORKER_MODEL._trainer = None
            gc.collect()
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
        finally:
            _WORKER_MODEL._trainer = None
            gc.collect()
            torch.cuda.empty_cache()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _EXECUTOR, _GPU_IDS
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-download checkpoint once to cache so workers do not race on download
    repo_dir = Path(snapshot_download(repo_id=MODEL_ID))
    ckpt_candidates = list(repo_dir.rglob("*.ckpt"))
    if not ckpt_candidates:
        raise RuntimeError(f"No .ckpt file found in {repo_dir}")
    model_ckpt = str(ckpt_candidates[0])

    _GPU_IDS = detect_gpus()
    if not _GPU_IDS:
        raise RuntimeError("No H100 GPUs detected on worker node.")

    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    gpu_queue = manager.Queue()
    for gid in _GPU_IDS:
        gpu_queue.put(gid)

    _EXECUTOR = ProcessPoolExecutor(
        max_workers=len(_GPU_IDS),
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(gpu_queue, model_ckpt),
    )
    yield
    if _EXECUTOR:
        _EXECUTOR.shutdown(wait=True)


app = FastAPI(title="COMETKiwi-DA-XL EN-HI Scorer", lifespan=lifespan)


def _extract_pair(record: dict[str, Any], src_key: str | None, mt_key: str | None) -> dict[str, str]:
    if src_key and mt_key:
        src, mt = record.get(src_key), record.get(mt_key)
    else:
        src = record.get("src") or record.get("en") or record.get("source")
        mt = record.get("mt") or record.get("hi") or record.get("target")

    if not isinstance(src, str) or not isinstance(mt, str):
        raise ValueError(
            "Each JSONL line must contain string fields ('src'/'mt', 'en'/'hi', or 'source'/'target')."
        )
    return {"src": src, "mt": mt}


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "gpus_active": len(_GPU_IDS),
        "gpu_ids": _GPU_IDS,
    }


@app.post("/score")
async def score_jsonl(
    file: UploadFile = File(...),
    src_key: str | None = Query(default=None, description="Optional JSON key for English source"),
    mt_key: str | None = Query(default=None, description="Optional JSON key for Hindi translation"),
    save_to_fsx: bool = Query(default=True, description="Also write scored JSONL to /workspace/outputs"),
) -> Response:
    raw_bytes = await file.read()
    lines = [line for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if not lines:
        raise HTTPException(status_code=400, detail="Uploaded JSONL file is empty.")

    records: list[dict[str, Any]] = []
    pairs: list[dict[str, str]] = []
    for idx, line in enumerate(lines, start=1):
        try:
            obj = json.loads(line)
            pair = _extract_pair(obj, src_key, mt_key)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Line {idx} error: {exc}") from exc
        records.append(obj)
        pairs.append(pair)

    num_workers = min(len(_GPU_IDS), len(pairs))
    chunk_size = (len(pairs) + num_workers - 1) // num_workers
    shards = [pairs[i : i + chunk_size] for i in range(0, len(pairs), chunk_size)]

    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_EXECUTOR, _predict_shard, shard, BATCH_SIZE)
        for shard in shards
    ]
    shard_scores = await asyncio.gather(*tasks)
    scores = [score for group in shard_scores for score in group]

    output_lines = []
    for obj, score in zip(records, scores):
        obj["comet_score"] = round(score, 6)
        output_lines.append(json.dumps(obj, ensure_ascii=False))

    payload = "\n".join(output_lines) + "\n"

    if save_to_fsx:
        safe_name = Path(file.filename or "scored.jsonl").name
        out_path = OUTPUT_DIR / f"scored_{safe_name}"
        out_path.write_text(payload, encoding="utf-8")

    return Response(
        content=payload,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="scored_{Path(file.filename or "output.jsonl").name}"'},
    )
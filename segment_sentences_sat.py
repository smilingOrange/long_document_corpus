import argparse
import json
import os
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore[assignment]

# --- Default Configuration ---
DEFAULT_INPUT_JSONL = "translated_articles.jsonl"
DEFAULT_OUTPUT_JSONL = "article_sentences.jsonl"
DEFAULT_FAILURES_JSONL = "sentence_failures.jsonl"
DEFAULT_BATCH_ARTICLES = 128  # ~16 articles per GPU across 8x H100s; safely under Cloudflare 100MB limit
DEFAULT_HEADERS = {
    "User-Agent": "SatSegmentClient/1.0",
}

_ACTIVE_PBAR: Any = None


class _FallbackProgressBar:
    """Zero-dependency terminal progress bar used if tqdm is not installed."""

    def __init__(self, total: int, desc: str = "", unit: str = "it", width: int = 30) -> None:
        self.total = max(total, 1)
        self.desc = desc
        self.unit = unit
        self.width = width
        self.n = 0
        self.start_time = time.monotonic()
        self.postfix = ""
        self._last_line_len = 0
        self._render()

    def update(self, n: int = 1) -> None:
        self.n = min(self.n + n, self.total)
        self._render()

    def set_postfix(self, **kwargs: Any) -> None:
        self.postfix = ", ".join(f"{k}={v}" for k, v in kwargs.items())
        self._render()

    def clear(self) -> None:
        if self._last_line_len:
            sys.stderr.write("\r" + (" " * self._last_line_len) + "\r")
            sys.stderr.flush()

    def _render(self) -> None:
        elapsed = max(time.monotonic() - self.start_time, 1e-6)
        rate = self.n / elapsed
        pct = (self.n / self.total) * 100.0
        filled = int(self.width * self.n / self.total)
        bar = "█" * filled + "░" * (self.width - filled)
        extra = f" | {self.postfix}" if self.postfix else ""
        line = f"{self.desc}: |{bar}| {self.n}/{self.total} ({pct:5.1f}%) [{rate:.1f} {self.unit}/s{extra}]"
        padded = line.ljust(self._last_line_len)
        self._last_line_len = len(line)
        sys.stderr.write("\r" + padded)
        sys.stderr.flush()

    def close(self) -> None:
        self._render()
        sys.stderr.write("\n")
        sys.stderr.flush()

    def __enter__(self) -> "_FallbackProgressBar":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def create_progress_bar(total: int, desc: str = "Segmenting", unit: str = "article") -> Any:
    if tqdm is not None:
        return tqdm(total=total, desc=desc, unit=unit, dynamic_ncols=True)
    return _FallbackProgressBar(total=total, desc=desc, unit=unit)


def log_message(msg: str) -> None:
    """Prints status/error messages without corrupting an active progress bar."""
    if _ACTIVE_PBAR is not None:
        if tqdm is not None and isinstance(_ACTIVE_PBAR, tqdm):
            tqdm.write(msg)
            return
        if isinstance(_ACTIVE_PBAR, _FallbackProgressBar):
            _ACTIVE_PBAR.clear()
            print(msg)
            _ACTIVE_PBAR._render()
            return
    print(msg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment translated EN-HI articles into sentences against the SaT H100 FastAPI server."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("SAT_SERVER_URL", ""),
        required=not bool(os.getenv("SAT_SERVER_URL")),
        help="SaT server Cloudflare URL (e.g., https://xxxx.trycloudflare.com or SAT_SERVER_URL env)",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_JSONL,
        help=f"Translated articles JSONL (default: {DEFAULT_INPUT_JSONL})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSONL,
        help=f"Segmented sentences output JSONL (default: {DEFAULT_OUTPUT_JSONL})",
    )
    parser.add_argument(
        "--failures",
        default=DEFAULT_FAILURES_JSONL,
        help=f"Segmentation failures JSONL (default: {DEFAULT_FAILURES_JSONL})",
    )
    parser.add_argument(
        "--batch-articles",
        type=int,
        default=DEFAULT_BATCH_ARTICLES,
        help=f"Target max articles per /segment request (default: {DEFAULT_BATCH_ARTICLES})",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP request timeout in seconds (default: 300.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retries per HTTP request on transient errors (default: 3)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional sentence boundary probability threshold override",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="Optional SaT sliding-window block size override",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Optional SaT sliding-window stride override",
    )
    parser.add_argument(
        "--weighting",
        choices=["uniform", "hat"],
        default=None,
        help="Optional SaT window overlap weighting override",
    )
    parser.add_argument(
        "--remove-whitespace-before-inference",
        action="store_true",
        help="Pass remove_whitespace_before_inference=true to the server",
    )
    parser.add_argument(
        "--no-strip-markdown",
        action="store_true",
        help="Segment raw Markdown without stripping structural Markdown syntax",
    )
    parser.add_argument(
        "--keep-markdown",
        action="store_true",
        help="Also store full markdown_en and markdown_hi in output JSONL",
    )
    parser.add_argument(
        "--save-to-fsx",
        action="store_true",
        help="Ask the server to also persist each uploaded batch to /workspace/outputs",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry articles previously logged in the failures file",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also log each individual segmented article above the progress bar",
    )
    return parser.parse_args()


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    return (query, url if url else f"__idx_{index}")


def check_server_health(base_url: str, timeout: float) -> dict[str, Any]:
    health_url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(health_url, method="GET", headers=DEFAULT_HEADERS)
    with urllib.request.urlopen(req, timeout=min(timeout, 30.0)) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_segment_batch(
    base_url: str,
    articles: list[dict[str, Any]],
    args: argparse.Namespace,
    batch_name: str,
) -> list[dict[str, Any]]:
    """Uploads a JSONL batch of articles to POST /segment and returns segmented records in order."""
    if not articles:
        return []

    jsonl_lines = [
        json.dumps({"_idx": idx, **art}, ensure_ascii=False)
        for idx, art in enumerate(articles)
    ]
    payload_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")

    boundary = f"----SatSegmentBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{batch_name}"\r\n'
        f"Content-Type: application/x-ndjson\r\n\r\n"
    ).encode("utf-8") + payload_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    params: dict[str, str] = {
        "strip_markdown": "false" if args.no_strip_markdown else "true",
        "keep_markdown": "true" if args.keep_markdown else "false",
        "remove_whitespace_before_inference": "true" if args.remove_whitespace_before_inference else "false",
        "save_to_fsx": "true" if args.save_to_fsx else "false",
    }
    if args.threshold is not None:
        params["threshold"] = str(args.threshold)
    if args.block_size is not None:
        params["block_size"] = str(args.block_size)
    if args.stride is not None:
        params["stride"] = str(args.stride)
    if args.weighting is not None:
        params["weighting"] = args.weighting

    segment_url = f"{base_url.rstrip('/')}/segment?{urllib.parse.urlencode(params)}"

    last_exc: Exception | None = None
    for attempt in range(1, args.retries + 1):
        req = urllib.request.Request(
            segment_url,
            data=body,
            method="POST",
            headers={
                **DEFAULT_HEADERS,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                resp_text = resp.read().decode("utf-8")

            lines = [line for line in resp_text.splitlines() if line.strip()]
            if len(lines) != len(articles):
                raise RuntimeError(
                    f"Server returned {len(lines)} lines for {len(articles)} input articles."
                )

            ordered: list[dict[str, Any] | None] = [None] * len(articles)
            for pos, line in enumerate(lines):
                obj = json.loads(line)
                idx = obj.pop("_idx", pos)
                ordered[idx] = obj
            return [rec for rec in ordered if rec is not None]

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"HTTP {e.code}: {err_body}")
            if 400 <= e.code < 500:
                raise last_exc from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, RuntimeError) as e:
            last_exc = e

        if attempt < args.retries:
            sleep_s = min(2**attempt, 15)
            log_message(
                f"  [!] Batch '{batch_name}' attempt {attempt}/{args.retries} failed ({last_exc}); "
                f"retrying in {sleep_s}s..."
            )
            time.sleep(sleep_s)

    raise RuntimeError(f"Batch '{batch_name}' failed after {args.retries} attempts: {last_exc}")


def load_processed_keys(
    output_path: str, failures_path: str, retry_failed: bool
) -> tuple[set[tuple[str, str]], int, int]:
    processed: set[tuple[str, str]] = set()
    ok_count = 0
    fail_count = 0

    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    query = rec.get("query", "")
                    url = rec.get("url", "")
                    idx = rec.get("article_index", 0)
                    if query:
                        processed.add(make_article_key(query, url, idx))
                        ok_count += 1
                except json.JSONDecodeError:
                    print(f"Warning: Corrupted line at {output_path}:{line_no}, skipping.")

    if not retry_failed and os.path.exists(failures_path):
        with open(failures_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    query = rec.get("query", "")
                    url = rec.get("url", "")
                    idx = rec.get("article_index", 0)
                    if query:
                        processed.add(make_article_key(query, url, idx))
                        fail_count += 1
                except json.JSONDecodeError:
                    print(f"Warning: Corrupted line at {failures_path}:{line_no}, skipping.")

    return processed, ok_count, fail_count


def load_pending_articles(
    input_path: str, processed_keys: set[tuple[str, str]]
) -> list[dict[str, Any]]:
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        sys.exit(1)

    pending: list[dict[str, Any]] = []
    seen_in_input: set[tuple[str, str]] = set()

    with open(input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: Corrupted line at {input_path}:{line_no}, skipping.")
                continue

            query = record.get("query", "")
            if isinstance(record.get("articles"), list):
                items = [
                    {
                        "query": query,
                        "article_index": idx,
                        "url": art.get("url", "") or "",
                        "title_en": art.get("title_en") or art.get("title", "") or "",
                        "markdown_en": art.get("markdown_en") or art.get("markdown", "") or "",
                        "title_hi": art.get("title_hi", "") or "",
                        "markdown_hi": art.get("markdown_hi", "") or "",
                        "translated_at": record.get("translated_at"),
                    }
                    for idx, art in enumerate(record["articles"])
                ]
            else:
                items = [
                    {
                        "query": query,
                        "article_index": record.get("article_index", 0),
                        "url": record.get("url", "") or "",
                        "title_en": record.get("title_en") or record.get("title", "") or "",
                        "markdown_en": record.get("markdown_en") or record.get("markdown", "") or "",
                        "title_hi": record.get("title_hi", "") or "",
                        "markdown_hi": record.get("markdown_hi", "") or "",
                        "translated_at": record.get("translated_at"),
                    }
                ]

            for item in items:
                key = make_article_key(item["query"], item["url"], item["article_index"])
                if key in processed_keys or key in seen_in_input:
                    continue
                seen_in_input.add(key)
                pending.append(item)

    return pending


def write_failure(f_fail, article: dict[str, Any], error_type: str, error_message: str) -> None:
    failure_record = {
        "query": article.get("query", ""),
        "article_index": article.get("article_index", 0),
        "url": article.get("url", ""),
        "error_type": error_type,
        "error_message": error_message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    f_fail.write(json.dumps(failure_record, ensure_ascii=False) + "\n")
    f_fail.flush()


def main() -> None:
    global _ACTIVE_PBAR
    args = parse_args()
    if args.batch_articles < 1:
        print("Error: --batch-articles must be >= 1")
        sys.exit(1)

    stop_requested = False

    def signal_handler(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            log_message("\n[!] Stop requested. Finishing current batch and exiting...")
            stop_requested = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        health = check_server_health(args.url, args.timeout)
    except Exception as e:
        print(f"Error: Unable to reach SaT server at '{args.url}/health': {e}")
        sys.exit(1)

    print(
        f"Connected to SaT server at '{args.url}' "
        f"(model={health.get('model')}, gpus_active={health.get('gpus_active')}, "
        f"optimize={health.get('optimize')})."
    )

    processed_keys, prev_ok, prev_fail = load_processed_keys(
        args.output, args.failures, args.retry_failed
    )
    print(
        f"Already processed: {len(processed_keys)} article(s) "
        f"({prev_ok} segmented, {prev_fail} skipped failures)."
    )

    pending_articles = load_pending_articles(args.input, processed_keys)
    total_pending = len(pending_articles)
    if total_pending == 0:
        print("No pending translated articles to segment into sentences. Exiting.")
        return

    print(f"Found {total_pending} pending article(s) to segment.")

    done = 0
    ok_count = 0
    err_count = 0
    batch_counter = 0

    batches = [
        pending_articles[i : i + args.batch_articles]
        for i in range(0, total_pending, args.batch_articles)
    ]
    total_batches = len(batches)

    with (
        open(args.output, "a", encoding="utf-8") as f_out,
        open(args.failures, "a", encoding="utf-8") as f_fail,
        create_progress_bar(total=total_pending, desc="Segmenting", unit="article") as pbar,
    ):
        _ACTIVE_PBAR = pbar
        try:
            for batch_idx, batch in enumerate(batches, 1):
                if stop_requested:
                    break

                batch_counter += 1
                batch_name = f"seg_batch_{batch_counter:06d}.jsonl"
                pbar.set_postfix(batch=f"{batch_idx}/{total_batches}", ok=ok_count, err=err_count)

                try:
                    segmented_records = post_segment_batch(args.url, batch, args, batch_name)
                    for rec in segmented_records:
                        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                        ok_count += 1
                        if args.verbose:
                            log_message(
                                f"[{done}/{total_pending}] Segmented ({rec.get('query')}) -> "
                                f"{rec.get('url')} [EN: {rec.get('sentence_count_en')}, HI: {rec.get('sentence_count_hi')}]"
                            )
                    f_out.flush()
                    pbar.update(len(segmented_records))
                    pbar.set_postfix(batch=f"{batch_idx}/{total_batches}", ok=ok_count, err=err_count)
                except Exception as batch_err:
                    log_message(
                        f"  [!] Batch {batch_idx}/{total_batches} failed ({batch_err}); "
                        "falling back to per-article segmentation..."
                    )
                    for art in batch:
                        if stop_requested:
                            break
                        batch_counter += 1
                        try:
                            rec = post_segment_batch(
                                args.url, [art], args, f"seg_single_{batch_counter:06d}.jsonl"
                            )[0]
                            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            f_out.flush()
                            done += 1
                            ok_count += 1
                            if args.verbose:
                                log_message(
                                    f"[{done}/{total_pending}] Segmented ({rec.get('query')}) -> "
                                    f"{rec.get('url')} [EN: {rec.get('sentence_count_en')}, HI: {rec.get('sentence_count_hi')}]"
                                )
                        except Exception as art_err:
                            write_failure(f_fail, art, "segmentation_exception", str(art_err))
                            done += 1
                            err_count += 1
                            log_message(f"[{done}/{total_pending}] Failed ({art.get('query')}): {art_err}")
                        finally:
                            pbar.update(1)
                            pbar.set_postfix(
                                batch=f"{batch_idx}/{total_batches}", ok=ok_count, err=err_count
                            )
        finally:
            _ACTIVE_PBAR = None

    print("\nSentence segmentation finished.")
    print(f" - Newly segmented: {ok_count} -> {args.output}")
    print(f" - Newly failed:    {err_count} -> {args.failures}")


if __name__ == "__main__":
    main()
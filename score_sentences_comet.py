import argparse
import json
import os
import signal
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone

# --- Default Configuration ---
DEFAULT_INPUT_JSONL = "aligned_articles.jsonl"
DEFAULT_OUTPUT_JSONL = "scored_articles.jsonl"
DEFAULT_FAILURES_JSONL = "scoring_failures.jsonl"
DEFAULT_BATCH_PAIRS = 4096  # ~512 pairs per GPU across 8x H100s


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score aligned EN-HI sentence pairs against the COMETKiwi FastAPI server."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("COMET_SERVER_URL", "http://localhost:8000"),
        help="COMETKiwi server base URL (default: COMET_SERVER_URL env or http://localhost:8000)",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_JSONL,
        help=f"Aligned (or segmented) articles JSONL (default: {DEFAULT_INPUT_JSONL})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSONL,
        help=f"Scored articles output JSONL (default: {DEFAULT_OUTPUT_JSONL})",
    )
    parser.add_argument(
        "--failures",
        default=DEFAULT_FAILURES_JSONL,
        help=f"Scoring failures JSONL (default: {DEFAULT_FAILURES_JSONL})",
    )
    parser.add_argument(
        "--batch-pairs",
        type=int,
        default=DEFAULT_BATCH_PAIRS,
        help=f"Target max sentence pairs per /score request (default: {DEFAULT_BATCH_PAIRS})",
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
        "--mismatch-policy",
        choices=["fail", "truncate"],
        default="fail",
        help="How to handle articles where len(sentences_en) != len(sentences_hi) (default: fail)",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.0,
        help=(
            "Minimum Vecalign sentence coverage [0.0..1.0] required on both EN and HI "
            "to score an aligned article (default: 0.0 = disabled)"
        ),
    )
    parser.add_argument(
        "--ddof",
        type=int,
        choices=[0, 1],
        default=0,
        help="Delta degrees of freedom for std dev: 0=population (default), 1=sample",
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
    return parser.parse_args()


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    return (query, url if url else f"__idx_{index}")


def check_server_health(base_url: str, timeout: float) -> dict:
    health_url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(health_url, method="GET")
    with urllib.request.urlopen(req, timeout=min(timeout, 30.0)) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_score_batch(
    base_url: str,
    pairs: list[dict[str, str]],
    save_to_fsx: bool,
    timeout: float,
    retries: int,
    batch_name: str,
) -> list[float]:
    """Uploads a JSONL batch of {src, mt, _idx} records to POST /score and returns scores in order."""
    if not pairs:
        return []

    jsonl_lines = [
        json.dumps({"_idx": idx, "src": p["src"], "mt": p["mt"]}, ensure_ascii=False)
        for idx, p in enumerate(pairs)
    ]
    payload_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")

    boundary = f"----CometKiwiBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{batch_name}"\r\n'
        f"Content-Type: application/x-ndjson\r\n\r\n"
    ).encode("utf-8") + payload_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    query_params = urllib.parse.urlencode(
        {
            "src_key": "src",
            "mt_key": "mt",
            "save_to_fsx": "true" if save_to_fsx else "false",
        }
    )
    score_url = f"{base_url.rstrip('/')}/score?{query_params}"

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            score_url,
            data=body,
            method="POST",
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Content-Length": str(len(body)),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp_text = resp.read().decode("utf-8")

            lines = [line for line in resp_text.splitlines() if line.strip()]
            if len(lines) != len(pairs):
                raise RuntimeError(
                    f"Server returned {len(lines)} lines for {len(pairs)} input pairs."
                )

            scores = [0.0] * len(pairs)
            for pos, line in enumerate(lines):
                obj = json.loads(line)
                idx = obj.get("_idx", pos)
                scores[idx] = float(obj["comet_score"])
            return scores

        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"HTTP {e.code}: {err_body}")
            # Do not retry client 4xx errors
            if 400 <= e.code < 500:
                raise last_exc from e
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, RuntimeError) as e:
            last_exc = e

        if attempt < retries:
            sleep_s = min(2**attempt, 15)
            print(f"  [!] Batch '{batch_name}' attempt {attempt}/{retries} failed ({last_exc}); retrying in {sleep_s}s...")
            time.sleep(sleep_s)

    raise RuntimeError(f"Batch '{batch_name}' failed after {retries} attempts: {last_exc}")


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
                    url = rec.get("url") or ""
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
                    url = rec.get("url") or ""
                    idx = rec.get("article_index", 0)
                    if query:
                        processed.add(make_article_key(query, url, idx))
                        fail_count += 1
                except json.JSONDecodeError:
                    print(f"Warning: Corrupted line at {failures_path}:{line_no}, skipping.")

    return processed, ok_count, fail_count


def load_pending_articles(
    input_path: str, processed_keys: set[tuple[str, str]]
) -> list[dict]:
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        sys.exit(1)

    pending: list[dict] = []
    seen_in_input: set[tuple[str, str]] = set()

    with open(input_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: Corrupted line at {input_path}:{line_no}, skipping.")
                continue

            query = rec.get("query", "")
            url = rec.get("url") or ""
            idx = rec.get("article_index", 0)
            key = make_article_key(query, url, idx)

            if key in processed_keys or key in seen_in_input:
                continue
            seen_in_input.add(key)
            pending.append(rec)

    return pending


def compute_stats(scores: list[float], ddof: int) -> dict[str, float]:
    n = len(scores)
    mean_val = statistics.fmean(scores)
    if ddof == 0:
        std_val = statistics.pstdev(scores)
    else:
        std_val = statistics.stdev(scores) if n >= 2 else 0.0

    return {
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "max": round(max(scores), 6),
        "min": round(min(scores), 6),
    }


def build_scored_record(
    article: dict,
    sentences_en: list[str],
    sentences_hi: list[str],
    scores: list[float],
    ddof: int,
    comet_model: str,
    truncated: bool,
) -> dict:
    stats = compute_stats(scores, ddof)
    record = {
        "query": article.get("query", ""),
        "article_index": article.get("article_index", 0),
        "url": article.get("url", ""),
        "title_en": article.get("title_en", ""),
        "title_hi": article.get("title_hi", ""),
        "sentences_en": sentences_en,
        "sentences_hi": sentences_hi,
        "sentence_count_en": article.get("sentence_count_en", len(sentences_en)),
        "sentence_count_hi": article.get("sentence_count_hi", len(sentences_hi)),
        "scored_pair_count": len(scores),
        "comet_scores": scores,
        "comet_score_mean": stats["mean"],
        "comet_score_std": stats["std"],
        "comet_score_max": stats["max"],
        "comet_score_min": stats["min"],
        "comet_model": comet_model,
        "source_translated_at": article.get("source_translated_at"),
        "source_segmented_at": article.get("source_segmented_at") or article.get("segmented_at"),
        "source_aligned_at": article.get("aligned_at"),
        "scored_at": datetime.now(timezone.utc).isoformat(),
    }

    # Carry forward Vecalign diagnostic metadata when input comes from aligned_articles.jsonl
    optional_alignment_fields = (
        "original_sentence_count_en",
        "original_sentence_count_hi",
        "bead_types",
        "bead_type_counts",
        "missing_en",
        "missing_en_count",
        "extra_hi",
        "extra_hi_count",
        "en_coverage",
        "hi_coverage",
        "alignment_costs",
        "alignment_cost_mean",
        "alignment_model",
        "segmentation_model",
    )
    for field in optional_alignment_fields:
        if field in article and article[field] is not None:
            record[field] = article[field]

    if truncated:
        record["count_mismatch_truncated"] = True
    return record


def write_failure(f_fail, article: dict, error_type: str, error_message: str) -> None:
    failure_record = {
        "query": article.get("query", ""),
        "article_index": article.get("article_index", 0),
        "url": article.get("url", ""),
        "sentence_count_en": len(article.get("sentences_en") or []),
        "sentence_count_hi": len(article.get("sentences_hi") or []),
        "error_type": error_type,
        "error_message": error_message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if "en_coverage" in article:
        failure_record["en_coverage"] = article["en_coverage"]
    if "hi_coverage" in article:
        failure_record["hi_coverage"] = article["hi_coverage"]
    f_fail.write(json.dumps(failure_record, ensure_ascii=False) + "\n")
    f_fail.flush()


def score_single_article_chunked(
    article: dict,
    sentences_en: list[str],
    sentences_hi: list[str],
    args: argparse.Namespace,
    batch_counter: list[int],
) -> list[float]:
    """Scores one article, chunking if it exceeds args.batch_pairs."""
    pairs = [{"src": en, "mt": hi} for en, hi in zip(sentences_en, sentences_hi)]
    all_scores: list[float] = []
    for start in range(0, len(pairs), args.batch_pairs):
        chunk = pairs[start : start + args.batch_pairs]
        batch_counter[0] += 1
        chunk_scores = post_score_batch(
            base_url=args.url,
            pairs=chunk,
            save_to_fsx=args.save_to_fsx,
            timeout=args.timeout,
            retries=args.retries,
            batch_name=f"batch_{batch_counter[0]:06d}.jsonl",
        )
        all_scores.extend(chunk_scores)
    return all_scores


def main() -> None:
    args = parse_args()
    if args.batch_pairs < 1:
        print("Error: --batch-pairs must be >= 1")
        sys.exit(1)
    if not 0.0 <= args.min_coverage <= 1.0:
        print("Error: --min-coverage must be between 0.0 and 1.0")
        sys.exit(1)

    stop_requested = False

    def signal_handler(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            print("\n[!] Stop requested. Finishing current batch and exiting...")
            stop_requested = True

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        health = check_server_health(args.url, args.timeout)
    except Exception as e:
        print(f"Error: Unable to reach COMETKiwi server at '{args.url}/health': {e}")
        sys.exit(1)

    comet_model = health.get("model", "Unbabel/wmt23-cometkiwi-da-xl")
    print(
        f"Connected to COMETKiwi server at '{args.url}' "
        f"(model={comet_model}, gpus_active={health.get('gpus_active')})."
    )

    processed_keys, prev_ok, prev_fail = load_processed_keys(
        args.output, args.failures, args.retry_failed
    )
    print(
        f"Already processed: {len(processed_keys)} article(s) "
        f"({prev_ok} scored, {prev_fail} skipped failures)."
    )

    pending_articles = load_pending_articles(args.input, processed_keys)
    total_pending = len(pending_articles)
    if total_pending == 0:
        print("No pending articles to score. Exiting.")
        return

    print(f"Found {total_pending} pending article(s) to score.")

    done = 0
    ok_count = 0
    err_count = 0
    batch_counter = [0]

    # Validate & separate immediate failures vs batchable articles
    valid_queue: list[tuple[dict, list[str], list[str], bool]] = []

    with (
        open(args.output, "a", encoding="utf-8") as f_out,
        open(args.failures, "a", encoding="utf-8") as f_fail,
    ):
        for article in pending_articles:
            en_list = [str(s) for s in (article.get("sentences_en") or [])]
            hi_list = [str(s) for s in (article.get("sentences_hi") or [])]

            if not en_list or not hi_list:
                write_failure(
                    f_fail,
                    article,
                    "empty_sentences",
                    f"Empty sentences (EN={len(en_list)}, HI={len(hi_list)}).",
                )
                done += 1
                err_count += 1
                print(f"[{done}/{total_pending}] Failed ({article.get('query')}) -> empty sentences")
                continue

            if args.min_coverage > 0.0:
                en_cov = article.get("en_coverage")
                hi_cov = article.get("hi_coverage")
                if en_cov is not None and hi_cov is not None:
                    if float(en_cov) < args.min_coverage or float(hi_cov) < args.min_coverage:
                        write_failure(
                            f_fail,
                            article,
                            "low_alignment_coverage",
                            f"Alignment coverage below {args.min_coverage:.2f} (en={en_cov}, hi={hi_cov}).",
                        )
                        done += 1
                        err_count += 1
                        print(
                            f"[{done}/{total_pending}] Failed ({article.get('query')}) -> "
                            f"low coverage (en={en_cov}, hi={hi_cov})"
                        )
                        continue

            truncated = False
            if len(en_list) != len(hi_list):
                if args.mismatch_policy == "fail":
                    write_failure(
                        f_fail,
                        article,
                        "sentence_count_mismatch",
                        f"EN sentence count ({len(en_list)}) != HI sentence count ({len(hi_list)}).",
                    )
                    done += 1
                    err_count += 1
                    print(
                        f"[{done}/{total_pending}] Failed ({article.get('query')}) -> "
                        f"mismatch EN={len(en_list)} vs HI={len(hi_list)}"
                    )
                    continue
                pair_len = min(len(en_list), len(hi_list))
                en_list = en_list[:pair_len]
                hi_list = hi_list[:pair_len]
                truncated = True

            # Drop any accidental blank pairs safely while keeping EN/HI lists synchronized
            non_empty_pairs = [
                (en.strip(), hi.strip())
                for en, hi in zip(en_list, hi_list)
                if en.strip() and hi.strip()
            ]
            if not non_empty_pairs:
                write_failure(
                    f_fail,
                    article,
                    "empty_sentences",
                    "All sentence pairs were whitespace-only.",
                )
                done += 1
                err_count += 1
                print(f"[{done}/{total_pending}] Failed ({article.get('query')}) -> whitespace-only pairs")
                continue

            en_list = [p[0] for p in non_empty_pairs]
            hi_list = [p[1] for p in non_empty_pairs]
            valid_queue.append((article, en_list, hi_list, truncated))

        # Group articles into batches up to args.batch_pairs for optimal 8x H100 sharding
        idx = 0
        while idx < len(valid_queue) and not stop_requested:
            batch_items: list[tuple[dict, list[str], list[str], bool]] = []
            batch_pairs: list[dict[str, str]] = []

            # Handle oversized single article cleanly
            first_art, first_en, first_hi, first_trunc = valid_queue[idx]
            if len(first_en) > args.batch_pairs:
                idx += 1
                try:
                    scores = score_single_article_chunked(
                        first_art, first_en, first_hi, args, batch_counter
                    )
                    rec = build_scored_record(
                        first_art, first_en, first_hi, scores, args.ddof, comet_model, first_trunc
                    )
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f_out.flush()
                    done += 1
                    ok_count += 1
                    print(
                        f"[{done}/{total_pending}] Scored ({first_art.get('query')}) -> "
                        f"{first_art.get('url')} [n={len(scores)}, mean={rec['comet_score_mean']:.4f}, "
                        f"std={rec['comet_score_std']:.4f}, min={rec['comet_score_min']:.4f}, "
                        f"max={rec['comet_score_max']:.4f}]"
                    )
                except Exception as e:
                    write_failure(f_fail, first_art, "scoring_exception", str(e))
                    done += 1
                    err_count += 1
                    print(f"[{done}/{total_pending}] Failed ({first_art.get('query')}): {e}")
                continue

            while idx < len(valid_queue):
                art, en_l, hi_l, trunc = valid_queue[idx]
                if batch_items and len(batch_pairs) + len(en_l) > args.batch_pairs:
                    break
                batch_items.append((art, en_l, hi_l, trunc))
                batch_pairs.extend({"src": en, "mt": hi} for en, hi in zip(en_l, hi_l))
                idx += 1

            batch_counter[0] += 1
            try:
                all_scores = post_score_batch(
                    base_url=args.url,
                    pairs=batch_pairs,
                    save_to_fsx=args.save_to_fsx,
                    timeout=args.timeout,
                    retries=args.retries,
                    batch_name=f"batch_{batch_counter[0]:06d}.jsonl",
                )
                offset = 0
                for art, en_l, hi_l, trunc in batch_items:
                    n = len(en_l)
                    art_scores = all_scores[offset : offset + n]
                    offset += n
                    rec = build_scored_record(
                        art, en_l, hi_l, art_scores, args.ddof, comet_model, trunc
                    )
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
                    ok_count += 1
                    print(
                        f"[{done}/{total_pending}] Scored ({art.get('query')}) -> "
                        f"{art.get('url')} [n={n}, mean={rec['comet_score_mean']:.4f}, "
                        f"std={rec['comet_score_std']:.4f}, min={rec['comet_score_min']:.4f}, "
                        f"max={rec['comet_score_max']:.4f}]"
                    )
                f_out.flush()
            except Exception as batch_err:
                # Fall back to per-article scoring so one bad article does not fail the whole batch
                print(f"  [!] Batch failed ({batch_err}); falling back to per-article scoring...")
                for art, en_l, hi_l, trunc in batch_items:
                    if stop_requested:
                        break
                    try:
                        art_scores = score_single_article_chunked(
                            art, en_l, hi_l, args, batch_counter
                        )
                        rec = build_scored_record(
                            art, en_l, hi_l, art_scores, args.ddof, comet_model, trunc
                        )
                        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f_out.flush()
                        done += 1
                        ok_count += 1
                        print(
                            f"[{done}/{total_pending}] Scored ({art.get('query')}) -> "
                            f"{art.get('url')} [n={len(art_scores)}, mean={rec['comet_score_mean']:.4f}]"
                        )
                    except Exception as art_err:
                        write_failure(f_fail, art, "scoring_exception", str(art_err))
                        done += 1
                        err_count += 1
                        print(f"[{done}/{total_pending}] Failed ({art.get('query')}): {art_err}")

    print("\nCOMETKiwi scoring finished.")
    print(f" - Newly scored: {ok_count} -> {args.output}")
    print(f" - Newly failed: {err_count} -> {args.failures}")


if __name__ == "__main__":
    main()
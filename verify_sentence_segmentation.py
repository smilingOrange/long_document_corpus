#!/usr/bin/env python3
"""
Standalone multiprocessing verification script for segment_sentences_vllm.py outputs.

Rejoins segmented EN and HI sentences and compares them against the original
article text while accounting for whitespace lost during segmentation.
Utilizes all available CPUs via multiprocessing and displays live progress.
Does not modify any existing pipeline files.
"""

import argparse
import difflib
import json
import os
import re
import signal
import statistics
import sys
import time
import unicodedata
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from typing import Any

# --- Default Configuration ---
DEFAULT_SEGMENTED_JSONL = "article_sentences.jsonl"
DEFAULT_TRANSLATED_JSONL = "translated_articles.jsonl"
DEFAULT_REPORT_JSONL = "segmentation_verification.jsonl"
DEFAULT_FAILURES_JSONL = "segmentation_verification_failures.jsonl"

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff]")
ALL_WS_RE = re.compile(r"\s+")


def detect_cpu_count() -> int:
    """Returns usable CPU count (respecting Linux cgroups/affinity when available)."""
    if hasattr(os, "sched_getaffinity"):
        try:
            count = len(os.sched_getaffinity(0))
            if count > 0:
                return count
        except OSError:
            pass
    return os.cpu_count() or 1


def parse_args() -> argparse.Namespace:
    default_workers = detect_cpu_count()
    parser = argparse.ArgumentParser(
        description=(
            "Verify segmented EN/HI sentences against original articles while "
            "accounting for lost whitespace (parallelized across CPUs)."
        )
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_SEGMENTED_JSONL,
        help=f"Segmented sentences JSONL (default: {DEFAULT_SEGMENTED_JSONL})",
    )
    parser.add_argument(
        "--translated",
        default=DEFAULT_TRANSLATED_JSONL,
        help=(
            f"Translated articles JSONL used to look up original markdown when "
            f"--keep-markdown was not used (default: {DEFAULT_TRANSLATED_JSONL})"
        ),
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_REPORT_JSONL,
        help=f"Full verification report JSONL (default: {DEFAULT_REPORT_JSONL})",
    )
    parser.add_argument(
        "--failures",
        default=DEFAULT_FAILURES_JSONL,
        help=f"Verification failures JSONL (default: {DEFAULT_FAILURES_JSONL})",
    )
    parser.add_argument(
        "--passed-output",
        default=None,
        help=(
            "Optional path to write only passing article_sentences records "
            "(can be passed directly to score_sentences_comet.py --input)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Number of worker processes (default: all usable CPUs = {default_workers})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="Articles per worker task batch (default: 0 = auto)",
    )
    parser.add_argument(
        "--strict-word-spaces",
        action="store_true",
        help=(
            "Require collapsed-whitespace equality (' '.join(sentences) == original) "
            "instead of ignoring all whitespace differences"
        ),
    )
    parser.add_argument(
        "--allow-markdown-strip",
        action="store_true",
        help=(
            "Also pass if the rejoined sentences match after stripping structural "
            "Markdown syntax (#, *, -, ---, >) from the original text"
        ),
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=1.0,
        help=(
            "Minimum SequenceMatcher similarity ratio [0.0..1.0] on whitespace-stripped "
            "text to count as passing (default: 1.0 = exact match)"
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print details for each failing article during execution",
    )
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit with status code 1 if any article fails verification",
    )
    return parser.parse_args()


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    return (query, url if url else f"__idx_{index}")


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", text))


def strip_all_whitespace(text: str) -> str:
    return ALL_WS_RE.sub("", normalize_unicode(text))


def collapse_whitespace(text: str) -> str:
    return ALL_WS_RE.sub(" ", normalize_unicode(text)).strip()


def strip_structural_markdown(text: str) -> str:
    """Strips structural Markdown syntax per segment_sentences_vllm.py rules."""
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


def compute_similarity(a: str, b: str) -> float:
    """Computes exact SequenceMatcher ratio quickly by trimming matching ends first."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0

    len_a, len_b = len(a), len(b)
    min_len = min(len_a, len_b)

    prefix = 0
    while prefix < min_len and a[prefix] == b[prefix]:
        prefix += 1

    suffix = 0
    max_suffix = min_len - prefix
    while suffix < max_suffix and a[len_a - 1 - suffix] == b[len_b - 1 - suffix]:
        suffix += 1

    a_mid = a[prefix : len_a - suffix]
    b_mid = b[prefix : len_b - suffix]

    if not a_mid and not b_mid:
        mid_matches = 0.0
    elif max(len(a_mid), len(b_mid)) <= 10_000:
        sm = difflib.SequenceMatcher(None, a_mid, b_mid, autojunk=False)
        mid_matches = float(sum(block.size for block in sm.get_matching_blocks()))
    else:
        sm = difflib.SequenceMatcher(None, a_mid, b_mid, autojunk=False)
        mid_matches = sm.quick_ratio() * (len(a_mid) + len(b_mid)) / 2.0

    return round((2.0 * (prefix + suffix + mid_matches)) / (len_a + len_b), 6)


def find_first_mismatch(orig: str, seg: str, context: int = 40) -> dict[str, Any]:
    min_len = min(len(orig), len(seg))
    diff_idx = min_len
    for i in range(min_len):
        if orig[i] != seg[i]:
            diff_idx = i
            break

    start = max(0, diff_idx - context)
    end = diff_idx + context
    return {
        "index": diff_idx,
        "orig_snippet": orig[start:end],
        "seg_snippet": seg[start:end],
    }


def verify_language(
    original_markdown: str,
    sentences: list[str],
    strict_word_spaces: bool,
    allow_markdown_strip: bool,
    min_similarity: float,
) -> dict[str, Any]:
    rejoined = " ".join(str(s) for s in sentences)

    orig_no_ws = strip_all_whitespace(original_markdown)
    seg_no_ws = strip_all_whitespace(rejoined)

    orig_collapsed = collapse_whitespace(original_markdown)
    seg_collapsed = collapse_whitespace(rejoined)

    match_no_ws = orig_no_ws == seg_no_ws
    match_collapsed_ws = orig_collapsed == seg_collapsed

    orig_md_stripped_no_ws = strip_all_whitespace(strip_structural_markdown(original_markdown))
    seg_md_stripped_no_ws = strip_all_whitespace(strip_structural_markdown(rejoined))
    match_strip_md_no_ws = orig_md_stripped_no_ws == seg_md_stripped_no_ws

    similarity_no_ws = compute_similarity(orig_no_ws, seg_no_ws)
    similarity_strip_md_no_ws = (
        1.0
        if match_strip_md_no_ws
        else compute_similarity(orig_md_stripped_no_ws, seg_md_stripped_no_ws)
    )

    char_ratio_no_ws = (
        round(len(seg_no_ws) / len(orig_no_ws), 6)
        if orig_no_ws
        else (1.0 if not seg_no_ws else 0.0)
    )

    if strict_word_spaces:
        passed = match_collapsed_ws
    elif min_similarity < 1.0:
        effective_sim = (
            max(similarity_no_ws, similarity_strip_md_no_ws)
            if allow_markdown_strip
            else similarity_no_ws
        )
        passed = effective_sim >= min_similarity
    else:
        passed = match_no_ws or (allow_markdown_strip and match_strip_md_no_ws)

    result: dict[str, Any] = {
        "passed": passed,
        "match_no_ws": match_no_ws,
        "match_collapsed_ws": match_collapsed_ws,
        "match_strip_md_no_ws": match_strip_md_no_ws,
        "similarity_no_ws": similarity_no_ws,
        "similarity_strip_md_no_ws": similarity_strip_md_no_ws,
        "orig_chars_no_ws": len(orig_no_ws),
        "seg_chars_no_ws": len(seg_no_ws),
        "char_ratio_no_ws": char_ratio_no_ws,
        "sentence_count": len(sentences),
    }

    if not passed:
        compare_orig = orig_md_stripped_no_ws if allow_markdown_strip else orig_no_ws
        compare_seg = seg_md_stripped_no_ws if allow_markdown_strip else seg_no_ws
        result["first_mismatch"] = find_first_mismatch(compare_orig, compare_seg)

    return result


# --- Multiprocessing Worker Functions ---
def _init_worker() -> None:
    # Let only the main process handle Ctrl+C cleanly
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _verify_batch_worker(
    batch: list[tuple[int, str, str, list[str], list[str], bool, bool, float]],
) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    results: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for (
        seq_id,
        md_en,
        md_hi,
        sentences_en,
        sentences_hi,
        strict_word_spaces,
        allow_markdown_strip,
        min_similarity,
    ) in batch:
        en_res = verify_language(
            md_en,
            sentences_en,
            strict_word_spaces,
            allow_markdown_strip,
            min_similarity,
        )
        hi_res = verify_language(
            md_hi,
            sentences_hi,
            strict_word_spaces,
            allow_markdown_strip,
            min_similarity,
        )
        results.append((seq_id, en_res, hi_res))
    return results


# --- Progress Reporter ---
class ProgressReporter:
    def __init__(self) -> None:
        self.start_time = time.monotonic()
        self.last_update = 0.0
        self.last_pct_milestone = -10
        self.last_line_len = 0
        self.is_tty = sys.stdout.isatty()
        encoding = (sys.stdout.encoding or "").lower()
        self.fill_char, self.empty_char = ("█", "░") if "utf" in encoding else ("#", "-")

    @staticmethod
    def _format_duration(seconds: float) -> str:
        if seconds < 60:
            return f"{seconds:.1f}s"
        if seconds < 3600:
            return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
        return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"

    def clear_line(self) -> None:
        if self.is_tty and self.last_line_len > 0:
            sys.stdout.write("\r" + (" " * self.last_line_len) + "\r")
            sys.stdout.flush()
            self.last_line_len = 0

    def log(self, message: str) -> None:
        self.clear_line()
        print(message, flush=True)

    def update(
        self,
        done: int,
        total: int,
        passed: int,
        failed: int,
        missing: int,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        total_safe = max(total, done, 1)
        pct = (done / total_safe) * 100.0

        if not force:
            if self.is_tty:
                if (now - self.last_update) < 0.1:
                    return
            else:
                pct_milestone = int(pct // 10) * 10
                if (now - self.last_update) < 5.0 and pct_milestone <= self.last_pct_milestone:
                    return
                self.last_pct_milestone = pct_milestone

        self.last_update = now
        elapsed = max(now - self.start_time, 1e-6)
        rate = done / elapsed
        eta_str = (
            self._format_duration((total_safe - done) / rate)
            if done > 0 and total_safe >= done
            else "--"
        )

        if self.is_tty:
            bar_width = 24
            filled = int(round(bar_width * min(done, total_safe) / total_safe))
            bar = (self.fill_char * filled) + (self.empty_char * (bar_width - filled))
            msg = (
                f"[{bar}] {done:,}/{total_safe:,} ({pct:5.1f}%) | "
                f"pass: {passed:,} | fail: {failed:,} | "
                f"{rate:,.1f} art/s | ETA: {eta_str}"
            )
            if missing:
                msg += f" | miss: {missing:,}"
            pad = " " * max(0, self.last_line_len - len(msg))
            sys.stdout.write(f"\r{msg}{pad}")
            sys.stdout.flush()
            self.last_line_len = len(msg)
        else:
            msg = (
                f"[{done:,}/{total_safe:,} ({pct:5.1f}%)] "
                f"pass={passed:,} fail={failed:,} missing={missing:,} | "
                f"{rate:,.1f} art/s | ETA: {eta_str}"
            )
            print(msg, flush=True)

    def finish(
        self,
        done: int,
        total: int,
        passed: int,
        failed: int,
        missing: int,
    ) -> float:
        self.update(done, total, passed, failed, missing, force=True)
        if self.is_tty and self.last_line_len > 0:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self.last_line_len = 0
        return time.monotonic() - self.start_time


# --- Data Loading Helpers ---
def count_nonempty_lines(path: str) -> int:
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def load_translated_lookup(translated_path: str) -> dict[tuple[str, str], dict[str, str]]:
    """Loads original markdown_en/markdown_hi keyed by (query, url/index)."""
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    if not translated_path or not os.path.exists(translated_path):
        return lookup

    with open(translated_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: Corrupted line at {translated_path}:{line_no}, skipping.")
                continue

            query = record.get("query", "")
            if isinstance(record.get("articles"), list):
                items = [
                    (
                        idx,
                        art.get("url", "") or "",
                        art.get("markdown_en") or art.get("markdown", "") or "",
                        art.get("markdown_hi", "") or "",
                    )
                    for idx, art in enumerate(record["articles"])
                ]
            else:
                items = [
                    (
                        record.get("article_index", 0),
                        record.get("url", "") or "",
                        record.get("markdown_en") or record.get("markdown", "") or "",
                        record.get("markdown_hi", "") or "",
                    )
                ]

            for idx, url, md_en, md_hi in items:
                key = make_article_key(query, url, idx)
                if key not in lookup:
                    lookup[key] = {"markdown_en": md_en, "markdown_hi": md_hi}

    return lookup


def drain_completed_ordered(
    completed_results: dict[int, tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]],
    next_write_seq: int,
    f_out,
    f_fail,
    f_pass,
) -> int:
    while next_write_seq in completed_results:
        report_rec, fail_rec, pass_rec = completed_results.pop(next_write_seq)
        f_out.write(json.dumps(report_rec, ensure_ascii=False) + "\n")
        if fail_rec is not None:
            f_fail.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
        if pass_rec is not None and f_pass is not None:
            f_pass.write(json.dumps(pass_rec, ensure_ascii=False) + "\n")
        next_write_seq += 1
    return next_write_seq


def main() -> None:
    args = parse_args()

    if args.workers < 1:
        print("Error: --workers must be >= 1.")
        sys.exit(1)
    if args.chunk_size < 0:
        print("Error: --chunk-size must be >= 0.")
        sys.exit(1)
    if not 0.0 <= args.min_similarity <= 1.0:
        print("Error: --min-similarity must be between 0.0 and 1.0.")
        sys.exit(1)
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)

    total_lines = count_nonempty_lines(args.input)
    if total_lines == 0:
        print(f"No records found in '{args.input}'. Exiting.")
        return

    translated_lookup = load_translated_lookup(args.translated)
    if os.path.exists(args.translated):
        print(f"Loaded {len(translated_lookup):,} source article(s) from '{args.translated}'.")
    else:
        print(
            f"Note: '{args.translated}' not found; relying on embedded "
            f"markdown_en/markdown_hi fields in '{args.input}'."
        )

    num_workers = min(args.workers, total_lines)
    chunk_size = (
        args.chunk_size
        if args.chunk_size > 0
        else max(1, min(32, total_lines // max(num_workers * 8, 1)))
    )
    print(
        f"Verifying ~{total_lines:,} record(s) using {num_workers} CPU worker(s) "
        f"(chunk_size={chunk_size})..."
    )

    progress = ProgressReporter()
    stop_requested = False

    def handle_signal(signum, frame) -> None:
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            progress.log("\n[!] Stop requested. Finishing active tasks and flushing results...")
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    seen_keys: set[tuple[str, str]] = set()
    effective_total = total_lines
    done_count = 0
    passed_count = 0
    failed_count = 0
    missing_source_count = 0
    en_pass_count = 0
    hi_pass_count = 0
    en_sims: list[float] = []
    hi_sims: list[float] = []

    next_seq_id = 0
    next_write_seq = 0
    completed_results: dict[
        int, tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]
    ] = {}
    pending_recs: dict[int, dict[str, Any]] = {}
    pending_meta: dict[int, tuple[str, int, str]] = {}
    pending_batch: list[tuple[int, str, str, list[str], list[str], bool, bool, float]] = []
    in_flight: dict[Future, list[int]] = {}

    max_in_flight = num_workers * 4
    max_buffered = max(num_workers * chunk_size * 8, 256)

    def handle_batch_results(
        batch_seq_ids: list[int],
        batch_outputs: list[tuple[int, dict[str, Any], dict[str, Any]]],
    ) -> None:
        nonlocal done_count, passed_count, failed_count, en_pass_count, hi_pass_count
        now_iso = datetime.now(timezone.utc).isoformat()
        for seq_id, en_res, hi_res in batch_outputs:
            query, idx, url = pending_meta.pop(seq_id)
            orig_rec = pending_recs.pop(seq_id, None)

            en_sims.append(en_res["similarity_no_ws"])
            hi_sims.append(hi_res["similarity_no_ws"])
            if en_res["passed"]:
                en_pass_count += 1
            if hi_res["passed"]:
                hi_pass_count += 1

            article_passed = en_res["passed"] and hi_res["passed"]
            report_rec: dict[str, Any] = {
                "query": query,
                "article_index": idx,
                "url": url,
                "passed": article_passed,
                "en": en_res,
                "hi": hi_res,
                "verified_at": now_iso,
            }

            fail_rec: dict[str, Any] | None = None
            pass_rec: dict[str, Any] | None = None
            if article_passed:
                passed_count += 1
                if args.passed_output is not None:
                    pass_rec = orig_rec
            else:
                failed_count += 1
                reasons = []
                if not en_res["passed"]:
                    reasons.append("en_mismatch")
                if not hi_res["passed"]:
                    reasons.append("hi_mismatch")
                err_type = "+".join(reasons)
                fail_rec = {**report_rec, "error_type": err_type}
                if args.verbose:
                    progress.log(
                        f"FAIL [{err_type}] ({query} #{idx}) {url} | "
                        f"sim_en={en_res['similarity_no_ws']:.4f}, "
                        f"sim_hi={hi_res['similarity_no_ws']:.4f}"
                    )

            completed_results[seq_id] = (report_rec, fail_rec, pass_rec)
            done_count += 1

    def handle_batch_error(batch_seq_ids: list[int], exc: Exception) -> None:
        nonlocal done_count, failed_count
        now_iso = datetime.now(timezone.utc).isoformat()
        for seq_id in batch_seq_ids:
            query, idx, url = pending_meta.pop(seq_id)
            pending_recs.pop(seq_id, None)
            fail_rec = {
                "query": query,
                "article_index": idx,
                "url": url,
                "passed": False,
                "error_type": "worker_exception",
                "error_message": str(exc),
                "verified_at": now_iso,
            }
            completed_results[seq_id] = (fail_rec, fail_rec, None)
            failed_count += 1
            done_count += 1
            if args.verbose:
                progress.log(f"ERROR ({query} #{idx}) {url}: {exc}")

    def wait_one_round(f_out, f_fail, f_pass) -> None:
        nonlocal next_write_seq
        if not in_flight:
            return
        done_futs, _ = wait(in_flight.keys(), timeout=0.5, return_when=FIRST_COMPLETED)
        for fut in done_futs:
            batch_seq_ids = in_flight.pop(fut)
            try:
                batch_outputs = fut.result()
                handle_batch_results(batch_seq_ids, batch_outputs)
            except Exception as exc:
                handle_batch_error(batch_seq_ids, exc)
        next_write_seq = drain_completed_ordered(
            completed_results, next_write_seq, f_out, f_fail, f_pass
        )
        progress.update(done_count, effective_total, passed_count, failed_count, missing_source_count)

    def submit_batch(executor: ProcessPoolExecutor | None) -> None:
        nonlocal next_write_seq
        if not pending_batch:
            return
        batch = list(pending_batch)
        pending_batch.clear()
        batch_seq_ids = [item[0] for item in batch]

        if executor is None:
            batch_outputs = _verify_batch_worker(batch)
            handle_batch_results(batch_seq_ids, batch_outputs)
            next_write_seq = drain_completed_ordered(
                completed_results, next_write_seq, f_out, f_fail, f_pass
            )
            progress.update(
                done_count, effective_total, passed_count, failed_count, missing_source_count
            )
        else:
            fut = executor.submit(_verify_batch_worker, batch)
            in_flight[fut] = batch_seq_ids

    f_pass = open(args.passed_output, "w", encoding="utf-8") if args.passed_output else None
    executor: ProcessPoolExecutor | None = (
        ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker)
        if num_workers > 1
        else None
    )

    elapsed = 0.0
    try:
        with (
            open(args.input, "r", encoding="utf-8") as f_in,
            open(args.output, "w", encoding="utf-8") as f_out,
            open(args.failures, "w", encoding="utf-8") as f_fail,
        ):
            progress.update(0, effective_total, 0, 0, 0, force=True)

            for line_no, raw_line in enumerate(f_in, 1):
                if stop_requested:
                    break

                raw_line = raw_line.strip()
                if not raw_line:
                    continue

                try:
                    rec = json.loads(raw_line)
                except json.JSONDecodeError:
                    effective_total = max(done_count, effective_total - 1)
                    progress.log(f"Warning: Corrupted line at {args.input}:{line_no}, skipping.")
                    continue

                query = rec.get("query", "")
                url = rec.get("url", "") or ""
                idx = rec.get("article_index", 0)
                key = make_article_key(query, url, idx)
                if key in seen_keys:
                    effective_total = max(done_count, effective_total - 1)
                    continue
                seen_keys.add(key)

                seq_id = next_seq_id
                next_seq_id += 1

                md_en = rec.get("markdown_en")
                md_hi = rec.get("markdown_hi")
                src_entry = translated_lookup.pop(key, None) if (md_en is None or md_hi is None) else None

                if (md_en is None or md_hi is None) and src_entry is None:
                    missing_source_count += 1
                    done_count += 1
                    fail_rec = {
                        "query": query,
                        "article_index": idx,
                        "url": url,
                        "passed": False,
                        "error_type": "missing_source_markdown",
                        "error_message": (
                            "Original markdown_en/markdown_hi not present in segmented "
                            "record or translated lookup file."
                        ),
                        "verified_at": datetime.now(timezone.utc).isoformat(),
                    }
                    completed_results[seq_id] = (fail_rec, fail_rec, None)
                    next_write_seq = drain_completed_ordered(
                        completed_results, next_write_seq, f_out, f_fail, f_pass
                    )
                    progress.update(
                        done_count, effective_total, passed_count, failed_count, missing_source_count
                    )
                    continue

                if md_en is None and src_entry is not None:
                    md_en = src_entry["markdown_en"]
                if md_hi is None and src_entry is not None:
                    md_hi = src_entry["markdown_hi"]

                sentences_en = [str(s) for s in (rec.get("sentences_en") or [])]
                sentences_hi = [str(s) for s in (rec.get("sentences_hi") or [])]

                pending_meta[seq_id] = (query, idx, url)
                if args.passed_output is not None:
                    pending_recs[seq_id] = rec
                pending_batch.append(
                    (
                        seq_id,
                        md_en,
                        md_hi,
                        sentences_en,
                        sentences_hi,
                        args.strict_word_spaces,
                        args.allow_markdown_strip,
                        args.min_similarity,
                    )
                )

                if len(pending_batch) >= chunk_size:
                    submit_batch(executor)

                while len(in_flight) >= max_in_flight or len(completed_results) >= max_buffered:
                    if pending_batch:
                        submit_batch(executor)
                    if not in_flight:
                        break
                    wait_one_round(f_out, f_fail, f_pass)

            if not stop_requested and pending_batch:
                submit_batch(executor)
            elif stop_requested and pending_batch:
                # Discard unsubmitted items when stopping early
                for item in pending_batch:
                    pending_meta.pop(item[0], None)
                    pending_recs.pop(item[0], None)
                pending_batch.clear()

            while in_flight:
                wait_one_round(f_out, f_fail, f_pass)

            next_write_seq = drain_completed_ordered(
                completed_results, next_write_seq, f_out, f_fail, f_pass
            )
            elapsed = progress.finish(
                done_count, effective_total, passed_count, failed_count, missing_source_count
            )
    except KeyboardInterrupt:
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            executor = None
        progress.log("\n[!] Force interrupted. Exiting immediately.")
        sys.exit(130)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if f_pass is not None:
            f_pass.close()

    checked = done_count - missing_source_count
    print("=" * 68)
    print("SENTENCE SEGMENTATION RECONSTRUCTION CHECK")
    print("=" * 68)
    print(f"Articles checked:         {done_count:,} ({elapsed:.2f}s, {num_workers} worker(s))")
    print(f"Passed (EN & HI):         {passed_count:,}")
    print(f"Failed (mismatch):        {failed_count:,}")
    if missing_source_count:
        print(f"Missing source markdown:  {missing_source_count:,}")
    if checked > 0:
        print("-" * 68)
        print(
            f"EN passed: {en_pass_count:,}/{checked:,} | "
            f"mean similarity (no ws): {statistics.fmean(en_sims):.6f}"
        )
        print(
            f"HI passed: {hi_pass_count:,}/{checked:,} | "
            f"mean similarity (no ws): {statistics.fmean(hi_sims):.6f}"
        )
    print("=" * 68)
    print(f"Full report:     {args.output}")
    print(f"Failures log:    {args.failures}")
    if args.passed_output:
        print(f"Verified output: {args.passed_output}")

    if args.fail_on_mismatch and (failed_count > 0 or missing_source_count > 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
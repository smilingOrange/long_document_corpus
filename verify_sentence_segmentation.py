#!/usr/bin/env python3
"""
Standalone verification script for segment_sentences_vllm.py outputs.

Rejoins segmented EN and HI sentences and compares them against the original
article text while accounting for whitespace lost during segmentation.
Does not modify any existing pipeline files.
"""

import argparse
import difflib
import json
import os
import re
import statistics
import sys
import unicodedata
from datetime import datetime, timezone
from typing import Any

# --- Default Configuration ---
DEFAULT_SEGMENTED_JSONL = "article_sentences.jsonl"
DEFAULT_TRANSLATED_JSONL = "translated_articles.jsonl"
DEFAULT_REPORT_JSONL = "segmentation_verification.jsonl"
DEFAULT_FAILURES_JSONL = "segmentation_verification_failures.jsonl"

ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff]")
ALL_WS_RE = re.compile(r"\s+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify segmented EN/HI sentences against original articles while "
            "accounting for lost whitespace."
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


def main() -> None:
    args = parse_args()

    if not 0.0 <= args.min_similarity <= 1.0:
        print("Error: --min-similarity must be between 0.0 and 1.0.")
        sys.exit(1)

    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        sys.exit(1)

    translated_lookup = load_translated_lookup(args.translated)
    if os.path.exists(args.translated):
        print(f"Loaded {len(translated_lookup):,} source article(s) from '{args.translated}'.")
    else:
        print(
            f"Note: '{args.translated}' not found; relying on embedded "
            f"markdown_en/markdown_hi fields in '{args.input}'."
        )

    seen_keys: set[tuple[str, str]] = set()
    total = 0
    passed_count = 0
    failed_count = 0
    missing_source_count = 0
    en_pass_count = 0
    hi_pass_count = 0
    en_sims: list[float] = []
    hi_sims: list[float] = []

    f_pass = open(args.passed_output, "w", encoding="utf-8") if args.passed_output else None

    try:
        with (
            open(args.input, "r", encoding="utf-8") as f_in,
            open(args.output, "w", encoding="utf-8") as f_out,
            open(args.failures, "w", encoding="utf-8") as f_fail,
        ):
            for line_no, raw_line in enumerate(f_in, 1):
                raw_line = raw_line.strip()
                if not raw_line:
                    continue

                try:
                    rec = json.loads(raw_line)
                except json.JSONDecodeError:
                    print(f"Warning: Corrupted line at {args.input}:{line_no}, skipping.")
                    continue

                query = rec.get("query", "")
                url = rec.get("url", "") or ""
                idx = rec.get("article_index", 0)
                key = make_article_key(query, url, idx)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                total += 1

                md_en = rec.get("markdown_en")
                md_hi = rec.get("markdown_hi")
                if md_en is None or md_hi is None:
                    src_entry = translated_lookup.get(key)
                    if src_entry is None:
                        missing_source_count += 1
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
                        f_out.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
                        f_fail.write(json.dumps(fail_rec, ensure_ascii=False) + "\n")
                        continue
                    if md_en is None:
                        md_en = src_entry["markdown_en"]
                    if md_hi is None:
                        md_hi = src_entry["markdown_hi"]

                sentences_en = [str(s) for s in (rec.get("sentences_en") or [])]
                sentences_hi = [str(s) for s in (rec.get("sentences_hi") or [])]

                en_res = verify_language(
                    md_en,
                    sentences_en,
                    args.strict_word_spaces,
                    args.allow_markdown_strip,
                    args.min_similarity,
                )
                hi_res = verify_language(
                    md_hi,
                    sentences_hi,
                    args.strict_word_spaces,
                    args.allow_markdown_strip,
                    args.min_similarity,
                )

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
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                }
                f_out.write(json.dumps(report_rec, ensure_ascii=False) + "\n")

                if article_passed:
                    passed_count += 1
                    if f_pass is not None:
                        f_pass.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    failed_count += 1
                    reasons = []
                    if not en_res["passed"]:
                        reasons.append("en_mismatch")
                    if not hi_res["passed"]:
                        reasons.append("hi_mismatch")
                    report_rec["error_type"] = "+".join(reasons)
                    f_fail.write(json.dumps(report_rec, ensure_ascii=False) + "\n")
    finally:
        if f_pass is not None:
            f_pass.close()

    print("=" * 68)
    print("SENTENCE SEGMENTATION RECONSTRUCTION CHECK")
    print("=" * 68)
    print(f"Total articles checked:   {total:,}")
    print(f"Passed (EN & HI):         {passed_count:,}")
    print(f"Failed (mismatch):        {failed_count:,}")
    if missing_source_count:
        print(f"Missing source markdown:  {missing_source_count:,}")
    if total - missing_source_count > 0:
        checked = total - missing_source_count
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
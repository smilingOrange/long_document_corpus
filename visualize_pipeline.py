#!/usr/bin/env python3
"""
Generate diagnostic and progress charts for the EN->HI Scraping, Translation,
Sentence Segmentation, and COMETKiwi Scoring pipeline.

Generates 6 charts in --output-dir:
  01_pipeline_progress.png         - Stage-by-stage Succeeded / Failed / Pending progress
  02_failure_breakdown.png         - Failure counts grouped by pipeline stage & error_type
  03_comet_mean_vs_sd.png          - Bubble scatter of comet_score_mean vs. comet_score_std
  04_article_score_ranges.png      - Sorted article spread (Mean, +/- 1 SD, Min & Max)
  05_score_distributions.png       - Article mean & sentence-level COMETKiwi distributions
  06_sentence_alignment_parity.png - EN vs. HI sentence count parity against y = x
"""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# --- Palette & Global Styling ---
COLORS = {
    "ok": "#2A9D8F",         # Teal green
    "fail": "#E76F51",       # Coral red
    "pending": "#CBD5E1",    # Slate gray
    "warn": "#F4A261",       # Amber orange
    "primary": "#264653",    # Deep navy-slate
    "secondary": "#457B9D",  # Steel blue
    "muted": "#64748B",      # Muted gray
    "grid": "#E2E8F0",       # Light gridline
    "bg": "#FFFFFF",
}

STAGE_COLORS = {
    "1. Scraping": "#3B82F6",
    "2. Translation": "#8B5CF6",
    "3. Segmentation": "#F59E0B",
    "4. COMET Scoring": "#EF4444",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate project status and COMETKiwi quality charts from pipeline JSONL logs."
    )
    parser.add_argument(
        "--data-dir",
        default=".",
        help="Base directory containing CSV/JSONL pipeline files (default: current directory)",
    )
    parser.add_argument(
        "--output-dir",
        default="charts",
        help="Directory to save generated charts (default: ./charts)",
    )
    parser.add_argument("--dict-csv", default=None, help="Override path to clean_dictionary.csv")
    parser.add_argument("--fetched", default=None, help="Override path to fetched_articles.jsonl")
    parser.add_argument("--scrape-failures", default=None, help="Override path to failures.jsonl")
    parser.add_argument("--translated", default=None, help="Override path to translated_articles.jsonl")
    parser.add_argument("--trans-failures", default=None, help="Override path to translation_failures.jsonl")
    parser.add_argument("--segmented", default=None, help="Override path to article_sentences.jsonl")
    parser.add_argument("--seg-failures", default=None, help="Override path to sentence_failures.jsonl")
    parser.add_argument("--scored", default=None, help="Override path to scored_articles.jsonl")
    parser.add_argument("--score-failures", default=None, help="Override path to scoring_failures.jsonl")
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of lowest & highest articles to display in the range plot when corpus is large (default: 20)",
    )
    parser.add_argument(
        "--format",
        choices=["png", "pdf", "svg"],
        default="png",
        help="Output image format (default: png)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=160,
        help="Output image DPI for raster formats (default: 160)",
    )
    return parser.parse_args()


# --- Data Loading Helpers ---
def resolve_path(override: str | None, data_dir: str, default_name: str) -> Path:
    return Path(override) if override else Path(data_dir) / default_name


def read_phrases_csv(path: Path) -> list[str]:
    if not path.exists():
        return []
    seen: set[str] = set()
    phrases: list[str] = []
    with path.open("r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                phrase = row[0].strip()
                if phrase and phrase.lower() not in {"phrase", "word", "keyword"} and phrase not in seen:
                    seen.add(phrase)
                    phrases.append(phrase)
    return phrases


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    return (query, url if url else f"__idx_{index}")


def deduplicate_article_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        key = make_article_key(
            rec.get("query", ""),
            rec.get("url", "") or "",
            rec.get("article_index", 0),
        )
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique


def extract_scraped_articles(fetched_records: list[dict[str, Any]]) -> tuple[list[tuple[str, str]], int]:
    """Matches translate_articles_vllm.py article extraction & deduplication."""
    seen: set[tuple[str, str]] = set()
    articles: list[tuple[str, str]] = []
    partial_failed_urls = 0
    for rec in fetched_records:
        query = rec.get("query", "")
        partial_failed_urls += len(rec.get("failed_urls") or [])
        for idx, art in enumerate(rec.get("articles") or []):
            url = art.get("url", "") or ""
            key = make_article_key(query, url, idx)
            if key not in seen:
                seen.add(key)
                articles.append(key)
    return articles, partial_failed_urls


def render_empty_placeholder(fig: plt.Figure, ax: plt.Axes, title: str, message: str) -> None:
    ax.set_title(title, pad=12)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["muted"],
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()


# --- Chart 1: Pipeline Progress & Attrition ---
def plot_pipeline_progress(data: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, (ax_q, ax_a) = plt.subplots(
        1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.0, 1.45]}
    )
    fig.suptitle("Pipeline Execution Progress & Stage Attrition", y=0.98)

    # Left panel: Stage 1 (Query Level)
    total_queries = data["total_queries"]
    q_ok = data["scrape_ok_queries"]
    q_fail = data["scrape_fail_queries"]
    q_pend = max(0, total_queries - q_ok - q_fail) if total_queries > 0 else 0

    if total_queries == 0 and (q_ok + q_fail) == 0:
        render_empty_placeholder(fig, ax_q, "Stage 1: Query Scraping", "No query data found.")
    else:
        denom_q = max(total_queries, q_ok + q_fail, 1)
        bars_q = [
            ("Succeeded", q_ok, COLORS["ok"]),
            ("Failed", q_fail, COLORS["fail"]),
            ("Pending", q_pend, COLORS["pending"]),
        ]
        left = 0.0
        for label, count, color in bars_q:
            pct = (count / denom_q) * 100.0
            ax_q.barh(["1. Scraping\n(Queries)"], [pct], left=left, height=0.45, color=color, label=label)
            if pct >= 8:
                txt_color = "white" if label != "Pending" else "#1E293B"
                ax_q.text(
                    left + pct / 2,
                    0,
                    f"{count:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontweight="bold",
                    fontsize=9,
                )
            left += pct

        ax_q.set_xlim(0, 100)
        ax_q.set_xlabel("Percentage of Input Queries (%)")
        ax_q.set_title(f"Stage 1: Query Scraping (Total={denom_q:,})", pad=10)
        ax_q.xaxis.set_major_formatter(ticker.PercentFormatter())
        ax_q.grid(axis="y", visible=False)
        ax_q.text(
            0.5,
            -0.26,
            f"Yielded {data['scraped_articles_total']:,} unique articles "
            f"(avg {data['scraped_articles_total'] / max(q_ok, 1):.2f} articles/ok query)",
            ha="center",
            va="center",
            transform=ax_q.transAxes,
            fontsize=8.5,
            color=COLORS["muted"],
        )

    # Right panel: Stages 2-4 (Article Level)
    total_art = data["scraped_articles_total"]
    stages = [
        ("4. COMET Scoring", data["score_ok"], data["score_fail"], data["seg_ok"]),
        ("3. Segmentation", data["seg_ok"], data["seg_fail"], data["trans_ok"]),
        ("2. Translation", data["trans_ok"], data["trans_fail"], total_art),
    ]

    if total_art == 0:
        render_empty_placeholder(
            fig, ax_a, "Stages 2–4: Article Processing", "No fetched articles found yet."
        )
    else:
        y_pos = np.arange(len(stages))
        for idx, (stage_name, ok_c, fail_c, upstream_ready) in enumerate(stages):
            stage_pending = max(0, upstream_ready - ok_c - fail_c)
            cumulative_fail = (
                data["trans_fail"]
                + (data["seg_fail"] if idx <= 1 else 0)
                + (data["score_fail"] if idx == 0 else 0)
            )
            upstream_unreached = max(0, total_art - ok_c - cumulative_fail - stage_pending)

            segments = [
                ("Succeeded", ok_c, COLORS["ok"]),
                ("Failed (Cumulative)", cumulative_fail, COLORS["fail"]),
                ("Ready / Pending", stage_pending, "#93C5FD"),
                ("Awaiting Upstream", upstream_unreached, COLORS["pending"]),
            ]
            left = 0.0
            for seg_label, cnt, color in segments:
                pct = (cnt / total_art) * 100.0
                ax_a.barh(
                    y_pos[idx],
                    pct,
                    left=left,
                    height=0.52,
                    color=color,
                    label=seg_label if idx == 0 else "",
                )
                if pct >= 9:
                    txt_color = "white" if seg_label in {"Succeeded", "Failed (Cumulative)"} else "#1E293B"
                    ax_a.text(
                        left + pct / 2,
                        y_pos[idx],
                        f"{cnt:,}\n({pct:.1f}%)",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontweight="bold",
                        fontsize=8.5,
                    )
                left += pct

        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels([s[0] for s in stages])
        ax_a.set_xlim(0, 100)
        ax_a.set_xlabel("Percentage of Fetched Articles (%)")
        ax_a.set_title(f"Stages 2–4: Article Pipeline (Total Fetched={total_art:,})", pad=10)
        ax_a.xaxis.set_major_formatter(ticker.PercentFormatter())
        ax_a.grid(axis="y", visible=False)
        ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)

    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Chart 2: Failure Breakdown by Stage & Error Type ---
def plot_failure_breakdown(data: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    failure_groups = [
        ("1. Scraping", data["scrape_failures"], "queries"),
        ("2. Translation", data["trans_failures"], "articles"),
        ("3. Segmentation", data["seg_failures"], "articles"),
        ("4. COMET Scoring", data["score_failures"], "articles"),
    ]

    rows: list[tuple[str, str, int, str]] = []
    for stage_label, records, unit in failure_groups:
        counts = Counter(rec.get("error_type", "unknown_error") for rec in records)
        for err_type, cnt in counts.most_common():
            rows.append((stage_label, err_type, cnt, unit))

    if not rows:
        render_empty_placeholder(
            fig,
            ax,
            "Pipeline Failures Breakdown by Stage & Error Type",
            "Zero failures recorded across all 4 pipeline stages.",
        )
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    rows = rows[::-1]
    labels = [f"{stage}  |  {err}" for stage, err, _, _ in rows]
    counts = [cnt for _, _, cnt, _ in rows]
    units = [unit for _, _, _, unit in rows]
    colors = [STAGE_COLORS[stage] for stage, _, _, _ in rows]
    total_failures = sum(counts)

    y_pos = np.arange(len(rows))
    bars = ax.barh(y_pos, counts, height=0.6, color=colors, edgecolor="none")

    max_cnt = max(counts)
    ax.set_xlim(0, max_cnt * 1.28)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Failure Count")
    ax.set_title(
        f"Failure Breakdown by Stage & Error Type (Total Logged Failures = {total_failures:,})",
        pad=12,
    )
    ax.grid(axis="y", visible=False)

    for bar, cnt, unit in zip(bars, counts, units):
        pct = (cnt / total_failures) * 100.0
        ax.text(
            bar.get_width() + max_cnt * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} {unit} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#1E293B",
        )

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=STAGE_COLORS[s], label=s)
        for s in STAGE_COLORS
        if any(r[0] == s for r in rows)
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#F8FAFC")

    if data["partial_failed_urls"] > 0:
        ax.text(
            0.0,
            -0.14,
            f"Note: {data['partial_failed_urls']:,} individual URL(s) also failed inside partially successful "
            f"queries in fetched_articles.jsonl.",
            transform=ax.transAxes,
            fontsize=8.5,
            color=COLORS["muted"],
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Chart 3: Mean vs. SD Bubble Scatter ---
def plot_mean_vs_sd(scored_records: list[dict[str, Any]], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    if not scored_records:
        render_empty_placeholder(
            fig,
            ax,
            "Article COMETKiwi Mean Score vs. Standard Deviation",
            "No scored articles found in scored_articles.jsonl yet.",
        )
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    means = np.array([float(r["comet_score_mean"]) for r in scored_records])
    stds = np.array([float(r["comet_score_std"]) for r in scored_records])
    pairs = np.array([int(r.get("scored_pair_count", len(r.get("comet_scores", [])))) for r in scored_records])
    truncated = np.array([bool(r.get("count_mismatch_truncated", False)) for r in scored_records])

    sizes = np.clip(pairs, 1, 300) * 3.5 + 35

    normal_mask = ~truncated
    if np.any(normal_mask):
        ax.scatter(
            means[normal_mask],
            stds[normal_mask],
            s=sizes[normal_mask],
            c=COLORS["secondary"],
            alpha=0.72,
            edgecolors="white",
            linewidth=0.8,
            label=f"Exact Alignment ({np.sum(normal_mask):,})",
        )
    if np.any(truncated):
        ax.scatter(
            means[truncated],
            stds[truncated],
            s=sizes[truncated],
            c=COLORS["fail"],
            alpha=0.82,
            edgecolors="white",
            linewidth=0.8,
            label=f"Truncated Mismatch ({np.sum(truncated):,})",
        )

    med_mean = float(np.median(means))
    med_std = float(np.median(stds))
    ax.axvline(med_mean, color=COLORS["muted"], linestyle="--", linewidth=1.1, alpha=0.85)
    ax.axhline(med_std, color=COLORS["muted"], linestyle="--", linewidth=1.1, alpha=0.85)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    y_min = max(0.0, y_min)
    ax.set_ylim(y_min, y_max * 1.12)
    y_top = y_max * 1.08

    quad_style = dict(fontsize=8.5, color=COLORS["muted"], style="italic", alpha=0.9)
    ax.text(x_max - (x_max - x_min) * 0.02, y_min + (y_top - y_min) * 0.03, "High Mean / Low SD\n(Uniformly Strong)", ha="right", va="bottom", **quad_style)
    ax.text(x_max - (x_max - x_min) * 0.02, y_top - (y_top - y_min) * 0.02, "High Mean / High SD\n(Strong + Bad Outliers)", ha="right", va="top", **quad_style)
    ax.text(x_min + (x_max - x_min) * 0.02, y_min + (y_top - y_min) * 0.03, "Low Mean / Low SD\n(Consistently Weak)", ha="left", va="bottom", **quad_style)
    ax.text(x_min + (x_max - x_min) * 0.02, y_top - (y_top - y_min) * 0.02, "Low Mean / High SD\n(Erratic Quality)", ha="left", va="top", **quad_style)

    outlier_indices = set(np.argsort(means)[:2]).union(set(np.argsort(stds)[-2:]))
    for idx in outlier_indices:
        rec = scored_records[int(idx)]
        label = f"{rec.get('query', '')[:22]} (#{rec.get('article_index', 0)})"
        ax.annotate(
            label,
            (means[idx], stds[idx]),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6),
        )

    ax.set_xlabel("Article Mean COMETKiwi Score (comet_score_mean)")
    ax.set_ylabel("Article Score Standard Deviation (comet_score_std)")
    ax.set_title(
        f"Article Quality vs. Consistency (n={len(scored_records):,} articles; bubble size = sentence count)",
        pad=12,
    )

    ax.legend(
        title=f"Median Mean = {med_mean:.4f} | Median SD = {med_std:.4f}",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Chart 4: Sorted Article Range / Whisker Plot (Mean, +/- 1 SD, Min & Max) ---
def plot_article_score_ranges(
    scored_records: list[dict[str, Any]], out_path: Path, top_n: int, dpi: int
) -> None:
    if not scored_records:
        fig, ax = plt.subplots(figsize=(10.5, 5.5))
        render_empty_placeholder(
            fig,
            ax,
            "Article COMETKiwi Score Spread (Mean, ±1 SD, Min & Max)",
            "No scored articles found in scored_articles.jsonl yet.",
        )
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    sorted_recs = sorted(scored_records, key=lambda r: float(r["comet_score_mean"]))
    total = len(sorted_recs)
    corpus_mean = statistics.fmean(float(r["comet_score_mean"]) for r in sorted_recs)

    if total > 2 * top_n:
        selected = sorted_recs[:top_n] + sorted_recs[-top_n:]
        subtitle = f"Showing Bottom {top_n} & Top {top_n} of {total:,} Scored Articles (Sorted by Mean)"
    else:
        selected = sorted_recs
        subtitle = f"All {total:,} Scored Articles (Sorted by Mean)"

    fig_height = max(5.2, min(14.0, len(selected) * 0.28 + 2.0))
    fig, ax = plt.subplots(figsize=(11, fig_height))

    y_pos = np.arange(len(selected))
    means = np.array([float(r["comet_score_mean"]) for r in selected])
    stds = np.array([float(r["comet_score_std"]) for r in selected])
    mins = np.array([float(r["comet_score_min"]) for r in selected])
    maxs = np.array([float(r["comet_score_max"]) for r in selected])

    ax.hlines(y_pos, mins, maxs, color="#94A3B8", linewidth=1.3, label="Min – Max Range", zorder=2)
    ax.scatter(mins, y_pos, color="#64748B", marker="|", s=45, zorder=3)
    ax.scatter(maxs, y_pos, color="#64748B", marker="|", s=45, zorder=3)

    sd_low = np.maximum(mins, means - stds)
    sd_high = np.minimum(maxs, means + stds)
    ax.hlines(
        y_pos,
        sd_low,
        sd_high,
        color=COLORS["secondary"],
        linewidth=5.0,
        alpha=0.85,
        label="Mean ± 1 SD",
        zorder=4,
    )

    ax.scatter(
        means,
        y_pos,
        color=COLORS["warn"],
        edgecolors="#1E293B",
        linewidth=0.8,
        s=38,
        label="Article Mean",
        zorder=5,
    )

    ax.axvline(
        corpus_mean,
        color=COLORS["fail"],
        linestyle="--",
        linewidth=1.2,
        label=f"Corpus Mean ({corpus_mean:.4f})",
        zorder=1,
    )

    if total > 2 * top_n:
        ax.axhline(top_n - 0.5, color="#CBD5E1", linestyle=":", linewidth=1.2)

    y_labels = [
        f"{r.get('query', '')[:28]} [#{r.get('article_index', 0)}] (n={r.get('scored_pair_count', 0)})"
        for r in selected
    ]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel("COMETKiwi Score")
    ax.set_title(f"Article Score Spread: Mean, ±1 SD, Min & Max\n{subtitle}", pad=12)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Chart 5: Corpus Score Distributions (Article Mean vs. Sentence Scores) ---
def plot_score_distributions(scored_records: list[dict[str, Any]], out_path: Path, dpi: int) -> None:
    fig, (ax_art, ax_sent) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    if not scored_records:
        render_empty_placeholder(
            fig,
            ax_art,
            "COMETKiwi Score Distributions",
            "No scored articles found in scored_articles.jsonl yet.",
        )
        ax_sent.axis("off")
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    art_means = np.array([float(r["comet_score_mean"]) for r in scored_records])
    art_mins = np.array([float(r["comet_score_min"]) for r in scored_records])
    all_sent_scores = np.array(
        [float(s) for r in scored_records for s in (r.get("comet_scores") or [])]
    )

    bins_art = min(30, max(8, int(np.sqrt(len(art_means)) * 1.5)))
    ax_art.hist(
        art_means,
        bins=bins_art,
        color=COLORS["secondary"],
        alpha=0.82,
        edgecolor="white",
        label=f"Article Mean (μ={np.mean(art_means):.4f}, σ={np.std(art_means):.4f})",
    )
    ax_art.hist(
        art_mins,
        bins=bins_art,
        color=COLORS["fail"],
        alpha=0.45,
        edgecolor="white",
        label=f"Article Min (median={np.median(art_mins):.4f})",
    )
    ax_art.axvline(float(np.mean(art_means)), color=COLORS["primary"], linestyle="--", linewidth=1.3)
    ax_art.set_xlabel("COMETKiwi Score")
    ax_art.set_ylabel("Article Count")
    ax_art.set_title(f"Article-Level Mean & Min Distribution (n={len(art_means):,})", pad=10)
    ax_art.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=8.5)

    if len(all_sent_scores) > 0:
        bins_sent = min(45, max(12, int(np.sqrt(len(all_sent_scores)))))
        ax_sent.hist(
            all_sent_scores,
            bins=bins_sent,
            color=COLORS["ok"],
            alpha=0.82,
            edgecolor="white",
            label=f"All Sentences (n={len(all_sent_scores):,})",
        )
        s_mean = float(np.mean(all_sent_scores))
        s_p05 = float(np.percentile(all_sent_scores, 5))
        ax_sent.axvline(s_mean, color=COLORS["primary"], linestyle="--", linewidth=1.3, label=f"Mean = {s_mean:.4f}")
        ax_sent.axvline(s_p05, color=COLORS["fail"], linestyle=":", linewidth=1.3, label=f"5th Pct = {s_p05:.4f}")
        ax_sent.set_xlabel("Sentence COMETKiwi Score")
        ax_sent.set_ylabel("Sentence Pair Count")
        ax_sent.set_title(f"Sentence-Level Score Distribution (n={len(all_sent_scores):,})", pad=10)
        ax_sent.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", fontsize=8.5)
    else:
        ax_sent.text(0.5, 0.5, "No sentence-level scores array found.", ha="center", va="center", transform=ax_sent.transAxes)

    fig.suptitle("Corpus Translation Quality Distributions", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Chart 6: Sentence Count Parity Scatter (EN vs HI) ---
def plot_sentence_parity(
    segmented_records: list[dict[str, Any]],
    score_failures: list[dict[str, Any]],
    out_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 7.2))

    mismatch_failed_keys = {
        make_article_key(r.get("query", ""), r.get("url", "") or "", r.get("article_index", 0))
        for r in score_failures
        if r.get("error_type") == "sentence_count_mismatch"
    }

    aligned_en, aligned_hi = [], []
    mismatch_en, mismatch_hi = [], []
    mismatch_labels: list[tuple[int, int, str]] = []

    seen_keys: set[tuple[str, str]] = set()
    for r in segmented_records:
        key = make_article_key(r.get("query", ""), r.get("url", "") or "", r.get("article_index", 0))
        seen_keys.add(key)
        en_c = int(r.get("sentence_count_en", len(r.get("sentences_en") or [])))
        hi_c = int(r.get("sentence_count_hi", len(r.get("sentences_hi") or [])))
        if en_c == hi_c and key not in mismatch_failed_keys:
            aligned_en.append(en_c)
            aligned_hi.append(hi_c)
        else:
            mismatch_en.append(en_c)
            mismatch_hi.append(hi_c)
            mismatch_labels.append((en_c, hi_c, f"{r.get('query', '')[:20]} (#{r.get('article_index', 0)})"))

    for r in score_failures:
        if r.get("error_type") != "sentence_count_mismatch":
            continue
        key = make_article_key(r.get("query", ""), r.get("url", "") or "", r.get("article_index", 0))
        if key not in seen_keys:
            en_c = int(r.get("sentence_count_en", 0))
            hi_c = int(r.get("sentence_count_hi", 0))
            mismatch_en.append(en_c)
            mismatch_hi.append(hi_c)
            mismatch_labels.append((en_c, hi_c, f"{r.get('query', '')[:20]} (#{r.get('article_index', 0)})"))

    if not aligned_en and not mismatch_en:
        render_empty_placeholder(
            fig,
            ax,
            "EN vs. HI Sentence Segmentation Parity (y = x)",
            "No segmented articles found in article_sentences.jsonl yet.",
        )
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        return

    max_val = max(aligned_en + aligned_hi + mismatch_en + mismatch_hi + [1])
    pad_max = max_val * 1.06

    ax.plot([0, pad_max], [0, pad_max], color=COLORS["primary"], linestyle="--", linewidth=1.2, label="Perfect Parity (y = x)", zorder=1)

    if aligned_en:
        ax.scatter(
            aligned_en,
            aligned_hi,
            color=COLORS["ok"],
            alpha=0.7,
            s=42,
            edgecolors="white",
            linewidth=0.6,
            label=f"Aligned: EN == HI ({len(aligned_en):,})",
            zorder=2,
        )
    if mismatch_en:
        ax.scatter(
            mismatch_en,
            mismatch_hi,
            color=COLORS["fail"],
            marker="X",
            alpha=0.9,
            s=65,
            edgecolors="white",
            linewidth=0.6,
            label=f"Mismatch: EN != HI ({len(mismatch_en):,})",
            zorder=3,
        )
        largest_diffs = sorted(
            mismatch_labels, key=lambda item: abs(item[0] - item[1]), reverse=True
        )[:5]
        for en_c, hi_c, lbl in largest_diffs:
            ax.annotate(
                f"{lbl} [{en_c} vs {hi_c}]",
                (en_c, hi_c),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
                color="#991B1B",
            )

    ax.set_xlim(0, pad_max)
    ax.set_ylim(0, pad_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("English Sentence Count (sentence_count_en)")
    ax.set_ylabel("Hindi Sentence Count (sentence_count_hi)")
    ax.set_title("EN vs. HI Sentence Segmentation Parity", pad=12)
    ax.legend(loc="upper left", frameon=True, facecolor="#F8FAFC")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --- Summary Printing & Entry Point ---
def print_console_summary(data: dict[str, Any], scored_records: list[dict[str, Any]], out_dir: Path) -> None:
    print("=" * 68)
    print("PIPELINE STATUS SUMMARY")
    print("=" * 68)
    print(f"Stage 1 (Scraping - Queries):     {data['scrape_ok_queries']:,} ok | {data['scrape_fail_queries']:,} failed | {data['total_queries']:,} total CSV")
    print(f"Stage 2 (Translation - Articles): {data['trans_ok']:,} ok | {data['trans_fail']:,} failed | {data['scraped_articles_total']:,} fetched")
    print(f"Stage 3 (Segmentation - Articles):{data['seg_ok']:,} ok | {data['seg_fail']:,} failed")
    print(f"Stage 4 (COMETKiwi - Articles):   {data['score_ok']:,} ok | {data['score_fail']:,} failed")

    if scored_records:
        means = [float(r["comet_score_mean"]) for r in scored_records]
        stds = [float(r["comet_score_std"]) for r in scored_records]
        mins = [float(r["comet_score_min"]) for r in scored_records]
        maxs = [float(r["comet_score_max"]) for r in scored_records]
        print("-" * 68)
        print("COMETKIWI ARTICLE SCORE SUMMARY")
        print(f"  Article Mean (avg / median): {statistics.fmean(means):.4f} / {statistics.median(means):.4f}")
        print(f"  Article SD   (avg / median): {statistics.fmean(stds):.4f} / {statistics.median(stds):.4f}")
        print(f"  Global Min / Global Max:     {min(mins):.4f} / {max(maxs):.4f}")
    print("=" * 68)
    print(f"Saved 6 charts to: {out_dir.resolve()}")


def main() -> None:
    args = parse_args()
    configure_style()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dict_csv = resolve_path(args.dict_csv, args.data_dir, "clean_dictionary.csv")
    fetched_path = resolve_path(args.fetched, args.data_dir, "fetched_articles.jsonl")
    scrape_fail_path = resolve_path(args.scrape_failures, args.data_dir, "failures.jsonl")
    trans_path = resolve_path(args.translated, args.data_dir, "translated_articles.jsonl")
    trans_fail_path = resolve_path(args.trans_failures, args.data_dir, "translation_failures.jsonl")
    seg_path = resolve_path(args.segmented, args.data_dir, "article_sentences.jsonl")
    seg_fail_path = resolve_path(args.seg_failures, args.data_dir, "sentence_failures.jsonl")
    scored_path = resolve_path(args.scored, args.data_dir, "scored_articles.jsonl")
    score_fail_path = resolve_path(args.score_failures, args.data_dir, "scoring_failures.jsonl")

    phrases = read_phrases_csv(dict_csv)
    fetched_records = read_jsonl(fetched_path)
    scrape_failures = read_jsonl(scrape_fail_path)
    trans_records = deduplicate_article_records(read_jsonl(trans_path))
    trans_failures = deduplicate_article_records(read_jsonl(trans_fail_path))
    seg_records = deduplicate_article_records(read_jsonl(seg_path))
    seg_failures = deduplicate_article_records(read_jsonl(seg_fail_path))
    scored_records = deduplicate_article_records(read_jsonl(scored_path))
    score_failures = deduplicate_article_records(read_jsonl(score_fail_path))

    scraped_articles, partial_failed_urls = extract_scraped_articles(fetched_records)
    scrape_ok_queries = len({r.get("query") for r in fetched_records if r.get("query")})
    scrape_fail_queries = len({r.get("query") for r in scrape_failures if r.get("query")})

    summary_data = {
        "total_queries": len(phrases),
        "scrape_ok_queries": scrape_ok_queries,
        "scrape_fail_queries": scrape_fail_queries,
        "scraped_articles_total": len(scraped_articles),
        "partial_failed_urls": partial_failed_urls,
        "trans_ok": len(trans_records),
        "trans_fail": len(trans_failures),
        "seg_ok": len(seg_records),
        "seg_fail": len(seg_failures),
        "score_ok": len(scored_records),
        "score_fail": len(score_failures),
        "scrape_failures": scrape_failures,
        "trans_failures": trans_failures,
        "seg_failures": seg_failures,
        "score_failures": score_failures,
    }

    ext = args.format
    plot_pipeline_progress(summary_data, out_dir / f"01_pipeline_progress.{ext}", args.dpi)
    plot_failure_breakdown(summary_data, out_dir / f"02_failure_breakdown.{ext}", args.dpi)
    plot_mean_vs_sd(scored_records, out_dir / f"03_comet_mean_vs_sd.{ext}", args.dpi)
    plot_article_score_ranges(
        scored_records, out_dir / f"04_article_score_ranges.{ext}", args.top_n, args.dpi
    )
    plot_score_distributions(scored_records, out_dir / f"05_score_distributions.{ext}", args.dpi)
    plot_sentence_parity(
        seg_records, score_failures, out_dir / f"06_sentence_alignment_parity.{ext}", args.dpi
    )

    print_console_summary(summary_data, scored_records, out_dir)


if __name__ == "__main__":
    main()

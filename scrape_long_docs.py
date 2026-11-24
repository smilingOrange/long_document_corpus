import csv
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from tinyfish import TinyFish

# --- Configuration ---
INPUT_CSV = "clean_dictionary.csv"
OUTPUT_JSONL = "fetched_articles.jsonl"
FAILURES_JSONL = "failures.jsonl"
MAX_RESULTS_PER_QUERY = 3  # Articles to fetch per word
REQUEST_DELAY_SECONDS = 0.3  # Polite delay to prevent aggressive rate-limiting

# Flag for handling graceful shutdown via Ctrl+C
stop_requested = False


def signal_handler(signum, frame):
    global stop_requested
    print("\n[!] Stop requested (Ctrl+C). Finishing current item and exiting...")
    stop_requested = True


signal.signal(signal.SIGINT, signal_handler)


def read_phrases_from_csv(file_path: str) -> list[str]:
    """Reads the phrases from the input CSV file."""
    if not os.path.exists(file_path):
        print(f"Error: Could not find '{file_path}'")
        sys.exit(1)

    phrases = []
    with open(file_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                phrase = row[0].strip()
                if phrase and phrase.lower() not in ["phrase", "word", "keyword"]:
                    phrases.append(phrase)
    return phrases


def load_processed_queries(
    success_path: str, failure_path: str
) -> tuple[set[str], int, int]:
    """Reads existing JSONL output and failure files to build a resume set."""
    processed = set()
    success_count = 0
    failure_count = 0

    # 1. Load successful queries
    if os.path.exists(success_path):
        with open(success_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        query = record.get("query")
                        if query:
                            processed.add(query)
                            success_count += 1
                    except json.JSONDecodeError:
                        print(
                            f"Warning: Corrupted line at {success_path}:{line_no}, skipping."
                        )

    # 2. Load failed queries (so they are not retried)
    if os.path.exists(failure_path):
        with open(failure_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        query = record.get("query")
                        if query:
                            processed.add(query)
                            failure_count += 1
                    except json.JSONDecodeError:
                        print(
                            f"Warning: Corrupted line at {failure_path}:{line_no}, skipping."
                        )

    return processed, success_count, failure_count


def chunk_list(items: list, chunk_size: int = 10):
    """Chunks URLs to comply with TinyFish batch limits."""
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def main():
    api_key = os.getenv("TINYFISH_API_KEY")
    client = TinyFish(api_key=api_key) if api_key else TinyFish()

    print(f"Reading input from '{INPUT_CSV}'...")
    all_phrases = read_phrases_from_csv(INPUT_CSV)
    total_phrases = len(all_phrases)
    print(f"Loaded {total_phrases} phrase(s).")

    # Load previously completed or failed phrases
    processed_set, prev_success, prev_fail = load_processed_queries(
        OUTPUT_JSONL, FAILURES_JSONL
    )
    print(
        f"Found {len(processed_set)} previously processed phrases "
        f"({prev_success} successful, {prev_fail} failed). Resuming..."
    )

    # Open both JSONL files in append mode ('a')
    with (
        open(OUTPUT_JSONL, "a", encoding="utf-8") as f_success,
        open(FAILURES_JSONL, "a", encoding="utf-8") as f_fail,
    ):
        for index, phrase in enumerate(all_phrases, start=1):
            if stop_requested:
                print("Graceful stop completed. Exiting now.")
                break

            # Skip if already attempted/processed
            if phrase in processed_set:
                continue

            print(f"[{index}/{total_phrases}] Processing: '{phrase}'")

            try:
                # 1. Search with TinyFish
                search_response = client.search.query(query=phrase)
                search_items = getattr(search_response, "results", []) or []

                if not search_items:
                    # No search results found -> record as failure
                    print(f"  -> No search results found.")
                    failure_record = {
                        "query": phrase,
                        "error_type": "no_search_results",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    f_fail.write(
                        json.dumps(failure_record, ensure_ascii=False) + "\n"
                    )
                    f_fail.flush()
                    processed_set.add(phrase)
                    continue

                # 2. Extract top URLs
                top_results = search_items[:MAX_RESULTS_PER_QUERY]
                urls_to_fetch = [
                    item.url for item in top_results if hasattr(item, "url")
                ]
                print(f"  -> Found {len(urls_to_fetch)} URL(s) to fetch.")

                # 3. Fetch content
                fetched_articles = []
                failed_urls = []

                for url_batch in chunk_list(urls_to_fetch, chunk_size=10):
                    fetch_response = client.fetch.get_contents(
                        urls=url_batch, format="markdown"
                    )

                    for page in getattr(fetch_response, "results", []) or []:
                        fetched_articles.append(
                            {
                                "url": page.url,
                                "title": getattr(page, "title", ""),
                                "markdown": getattr(page, "text", ""),
                            }
                        )

                    for err in getattr(fetch_response, "errors", []) or []:
                        failed_urls.append(
                            {"url": err.url, "error": getattr(err, "error", "")}
                        )
                        print(
                            f"  -> Warning: Failed to fetch {err.url} ({getattr(err, 'error', '')})"
                        )

                # If all URLs were blocked or failed to fetch
                if not fetched_articles:
                    print(
                        f"  -> No readable content fetched (all URLs blocked/failed)."
                    )
                    failure_record = {
                        "query": phrase,
                        "error_type": "all_urls_failed_to_fetch",
                        "failed_urls": failed_urls,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                    f_fail.write(
                        json.dumps(failure_record, ensure_ascii=False) + "\n"
                    )
                    f_fail.flush()
                    processed_set.add(phrase)
                    continue

                # 4. Save successful record immediately
                success_record = {
                    "query": phrase,
                    "total_fetched": len(fetched_articles),
                    "articles": fetched_articles,
                    "failed_urls": failed_urls,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                f_success.write(
                    json.dumps(success_record, ensure_ascii=False) + "\n"
                )
                f_success.flush()
                processed_set.add(phrase)

            except Exception as e:
                # Catch unexpected API or network exceptions and record as failed
                print(f"  -> Error: {e}")
                failure_record = {
                    "query": phrase,
                    "error_type": "exception",
                    "error_message": str(e),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                f_fail.write(
                    json.dumps(failure_record, ensure_ascii=False) + "\n"
                )
                f_fail.flush()
                processed_set.add(phrase)

            # Polite pause to respect rate limits
            if REQUEST_DELAY_SECONDS > 0:
                time.sleep(REQUEST_DELAY_SECONDS)

    print("\nProcess finished or interrupted. Output files:")
    print(f" - Successful: {OUTPUT_JSONL}")
    print(f" - Failures:   {FAILURES_JSONL}")


if __name__ == "__main__":
    main()
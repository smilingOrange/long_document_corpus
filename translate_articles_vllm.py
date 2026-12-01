import argparse
import asyncio
import json
import os
import re
import signal
import sys
from datetime import datetime, timezone
from openai import AsyncOpenAI, BadRequestError

# --- Default Configuration ---
DEFAULT_INPUT_JSONL = "fetched_articles.jsonl"
DEFAULT_OUTPUT_JSONL = "translated_articles.jsonl"
DEFAULT_FAILURES_JSONL = "translation_failures.jsonl"
DEFAULT_MODEL = "qwen3.8-27b"

SYSTEM_PROMPT = (
    "You are an expert English-to-Hindi translator. Translate the given content "
    "into natural, accurate Hindi in Devanagari script.\n"
    "Rules:\n"
    "1. Preserve all Markdown formatting (headings, lists, bold/italics, tables, blockquotes, links).\n"
    "2. Do NOT translate URLs, code blocks, inline code, or HTML tags.\n"
    "3. Translate everything faithfully without summarizing, omitting, or adding commentary.\n"
    "4. Output ONLY the translated text."
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate pending scraped articles from English to Hindi using vLLM."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1"),
        help="vLLM server URL (default: VLLM_BASE_URL env or http://localhost:8000/v1)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Served model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_JSONL,
        help=f"Scraped input JSONL (default: {DEFAULT_INPUT_JSONL})",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_JSONL,
        help=f"Translated output JSONL (default: {DEFAULT_OUTPUT_JSONL})",
    )
    parser.add_argument(
        "--failures",
        default=DEFAULT_FAILURES_JSONL,
        help=f"Translation failures JSONL (default: {DEFAULT_FAILURES_JSONL})",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", "EMPTY"),
        help="API key for vLLM if required (default: VLLM_API_KEY env or 'EMPTY')",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent LLM requests (default: 8)",
    )
    parser.add_argument(
        "--max-chunk-chars",
        type=int,
        default=5000,
        help="Max characters per Markdown chunk (default: 5000)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32000,
        help="Max completion tokens per request (default: 4096)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature (default: 0.1)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="HTTP request timeout in seconds (default: 180.0)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry articles previously logged in the failures file",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Allow model thinking/reasoning mode (disabled by default for speed)",
    )
    return parser.parse_args()


def normalize_vllm_url(url: str) -> str:
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    """Deterministic key identifying an article across runs."""
    return (query, url if url else f"__idx_{index}")


def strip_thinking(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def load_processed_keys(
    output_path: str, failures_path: str, retry_failed: bool
) -> tuple[set[tuple[str, str]], int, int]:
    """Loads already-translated (and optionally failed) article keys."""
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
) -> list[dict]:
    """Extracts all untranslated articles from the scraper's JSONL output."""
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
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: Corrupted line at {input_path}:{line_no}, skipping.")
                continue

            query = record.get("query", "")
            source_ts = record.get("timestamp")
            articles = record.get("articles", []) or []

            for idx, art in enumerate(articles):
                url = art.get("url", "") or ""
                key = make_article_key(query, url, idx)
                if key in processed_keys or key in seen_in_input:
                    continue
                seen_in_input.add(key)

                pending.append(
                    {
                        "query": query,
                        "article_index": idx,
                        "url": url,
                        "title_en": art.get("title", "") or "",
                        "markdown_en": art.get("markdown", "") or "",
                        "source_timestamp": source_ts,
                    }
                )

    return pending


def chunk_markdown(text: str, max_chars: int) -> list[str]:
    """Splits Markdown cleanly along paragraph and line boundaries."""
    if not text or not text.strip():
        return []
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for paragraph in text.split("\n\n"):
        para_len = len(paragraph)

        if para_len > max_chars:
            if current_parts:
                chunks.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0

            for line in paragraph.split("\n"):
                if len(line) > max_chars:
                    for i in range(0, len(line), max_chars):
                        chunks.append(line[i : i + max_chars])
                else:
                    added = len(line) + (1 if current_parts else 0)
                    if current_len + added > max_chars and current_parts:
                        chunks.append("\n".join(current_parts))
                        current_parts = [line]
                        current_len = len(line)
                    else:
                        current_parts.append(line)
                        current_len += added

            if current_parts:
                chunks.append("\n".join(current_parts))
                current_parts = []
                current_len = 0
            continue

        added_len = para_len + (2 if current_parts else 0)
        if current_len + added_len > max_chars:
            chunks.append("\n\n".join(current_parts))
            current_parts = [paragraph]
            current_len = para_len
        else:
            current_parts.append(paragraph)
            current_len += added_len

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


async def call_vllm_translate(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    text: str,
    model: str,
    max_tokens: int,
    temperature: float,
    allow_thinking: bool,
    is_title: bool = False,
) -> str:
    if not text or not text.strip():
        return ""

    user_prompt = (
        f"Translate this article title to Hindi:\n\n{text}"
        if is_title
        else f"Translate this Markdown article section to Hindi:\n\n{text}"
    )

    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if not allow_thinking:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    async with semaphore:
        try:
            response = await client.chat.completions.create(**kwargs)
        except BadRequestError:
            # Fallback if the server rejects chat_template_kwargs
            kwargs.pop("extra_body", None)
            response = await client.chat.completions.create(**kwargs)

    content = response.choices[0].message.content or ""
    return strip_thinking(content)


async def translate_single_article(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    item: dict,
    args: argparse.Namespace,
) -> dict:
    title_en = item["title_en"]
    markdown_en = item["markdown_en"]
    chunks = chunk_markdown(markdown_en, args.max_chunk_chars)

    title_task = call_vllm_translate(
        client,
        semaphore,
        title_en,
        args.model,
        max_tokens=min(512, args.max_tokens),
        temperature=args.temperature,
        allow_thinking=args.allow_thinking,
        is_title=True,
    )
    chunk_tasks = [
        call_vllm_translate(
            client,
            semaphore,
            chunk,
            args.model,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            allow_thinking=args.allow_thinking,
            is_title=False,
        )
        for chunk in chunks
    ]

    results = await asyncio.gather(title_task, *chunk_tasks)
    title_hi = results[0]
    markdown_hi = "\n\n".join(results[1:]) if chunks else ""

    return {
        "query": item["query"],
        "article_index": item["article_index"],
        "url": item["url"],
        "title_en": title_en,
        "markdown_en": markdown_en,
        "title_hi": title_hi,
        "markdown_hi": markdown_hi,
        "source_timestamp": item["source_timestamp"],
        "translated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
    }


async def worker(
    queue: asyncio.Queue,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    args: argparse.Namespace,
    f_out,
    f_fail,
    file_lock: asyncio.Lock,
    stop_event: asyncio.Event,
    stats: dict,
):
    while not stop_event.is_set():
        try:
            item = queue.get_nowait()
        except asyncio.QueueEmpty:
            break

        try:
            translated_record = await translate_single_article(
                client, semaphore, item, args
            )
            async with file_lock:
                f_out.write(json.dumps(translated_record, ensure_ascii=False) + "\n")
                f_out.flush()
                stats["done"] += 1
                stats["ok"] += 1
                print(
                    f"[{stats['done']}/{stats['total']}] Translated "
                    f"({item['query']}) -> {item['url']}"
                )
        except Exception as e:
            failure_record = {
                "query": item["query"],
                "article_index": item["article_index"],
                "url": item["url"],
                "error_type": "translation_exception",
                "error_message": str(e),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            async with file_lock:
                f_fail.write(json.dumps(failure_record, ensure_ascii=False) + "\n")
                f_fail.flush()
                stats["done"] += 1
                stats["err"] += 1
                print(
                    f"[{stats['done']}/{stats['total']}] Failed "
                    f"({item['query']}) -> {item['url']}: {e}"
                )
        finally:
            queue.task_done()


async def async_main(args: argparse.Namespace):
    if args.concurrency < 1:
        print("Error: --concurrency must be >= 1")
        sys.exit(1)

    processed_keys, prev_ok, prev_fail = load_processed_keys(
        args.output, args.failures, args.retry_failed
    )
    print(
        f"Already processed: {len(processed_keys)} article(s) "
        f"({prev_ok} translated, {prev_fail} skipped failures)."
    )

    pending_articles = load_pending_articles(args.input, processed_keys)
    total_pending = len(pending_articles)
    if total_pending == 0:
        print("No pending articles to translate. Exiting.")
        return

    base_url = normalize_vllm_url(args.url)
    print(
        f"Found {total_pending} pending article(s). Translating with '{args.model}' "
        f"at '{base_url}' (concurrency={args.concurrency})..."
    )

    stop_event = asyncio.Event()

    def request_stop():
        if not stop_event.is_set():
            print("\n[!] Stop requested. Finishing active translations and exiting...")
            stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_: request_stop())

    queue: asyncio.Queue = asyncio.Queue()
    for item in pending_articles:
        queue.put_nowait(item)

    semaphore = asyncio.Semaphore(args.concurrency)
    file_lock = asyncio.Lock()
    stats = {"done": 0, "ok": 0, "err": 0, "total": total_pending}

    client = AsyncOpenAI(
        base_url=base_url,
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=3,
    )

    try:
        with (
            open(args.output, "a", encoding="utf-8") as f_out,
            open(args.failures, "a", encoding="utf-8") as f_fail,
        ):
            workers = [
                asyncio.create_task(
                    worker(
                        queue,
                        client,
                        semaphore,
                        args,
                        f_out,
                        f_fail,
                        file_lock,
                        stop_event,
                        stats,
                    )
                )
                for _ in range(min(args.concurrency, total_pending))
            ]
            await asyncio.gather(*workers)
    finally:
        await client.close()

    print("\nTranslation run finished.")
    print(f" - Newly translated: {stats['ok']} -> {args.output}")
    print(f" - Newly failed:     {stats['err']} -> {args.failures}")


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
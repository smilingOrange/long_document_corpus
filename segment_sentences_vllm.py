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
DEFAULT_INPUT_JSONL = "translated_articles.jsonl"
DEFAULT_OUTPUT_JSONL = "article_sentences.jsonl"
DEFAULT_FAILURES_JSONL = "sentence_failures.jsonl"
DEFAULT_MODEL = "qwen3.8-27b"

SYSTEM_PROMPT_EN = (
    "You are an expert English sentence segmentation engine.\n"
    "Split the provided English Markdown text into its constituent sentences in exact reading order.\n"
    "Rules:\n"
    "1. Preserve the exact wording of each sentence. Do NOT translate, paraphrase, summarize, or invent text.\n"
    "2. Handle abbreviations (e.g., Dr., U.S., etc.), numbers/decimals, and quotes properly without false splits.\n"
    "3. Strip purely structural Markdown syntax (like leading '#', '*', '-', or separator lines '---') when returning sentences, keeping readable text.\n"
    "4. Return ONLY a valid JSON object with a single key \"sentences\" containing a list of sentence strings: "
    '{"sentences": ["Sentence 1.", "Sentence 2."]}'
)

SYSTEM_PROMPT_HI = (
    "You are an expert Hindi (Devanagari) sentence segmentation engine.\n"
    "Split the provided Hindi Markdown text into its constituent sentences in exact reading order.\n"
    "Rules:\n"
    "1. Preserve the exact wording of each sentence in Hindi. Do NOT translate, paraphrase, summarize, or invent text.\n"
    "2. Respect Hindi sentence endings including purna viram ('।'), '?', '!', and periods where appropriate without breaking numbers or abbreviations.\n"
    "3. Strip purely structural Markdown syntax (like leading '#', '*', '-', or separator lines '---') when returning sentences, keeping readable text.\n"
    "4. Return ONLY a valid JSON object with a single key \"sentences\" containing a list of sentence strings: "
    '{"sentences": ["वाक्य 1।", "वाक्य 2।"]}'
)

THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Break translated articles (English and Hindi) into constituent sentences using vLLM."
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
        default=4000,
        help="Max characters per chunk sent for sentence splitting (default: 4000)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Max completion tokens per request (default: 4096)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0)",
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
        "--keep-markdown",
        action="store_true",
        help="Also store full markdown_en and markdown_hi in output JSONL",
    )
    parser.add_argument(
        "--allow-thinking",
        action="store_true",
        help="Allow model thinking/reasoning mode (disabled by default for speed/JSON reliability)",
    )
    return parser.parse_args()


def normalize_vllm_url(url: str) -> str:
    url = url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def make_article_key(query: str, url: str, index: int = 0) -> tuple[str, str]:
    return (query, url if url else f"__idx_{index}")


def strip_thinking(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def load_processed_keys(
    output_path: str, failures_path: str, retry_failed: bool
) -> tuple[set[tuple[str, str]], int, int]:
    """Loads already-segmented (and optionally failed) article keys."""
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
    """
    Loads translated articles not yet segmented into sentences.
    Supports both per-article records (from translate_articles_vllm.py)
    and query-grouped records (if 'articles' list is present).
    """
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

            # Handle query-grouped schema vs flat per-article schema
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
                key = make_article_key(
                    item["query"], item["url"], item["article_index"]
                )
                if key in processed_keys or key in seen_in_input:
                    continue
                seen_in_input.add(key)
                pending.append(item)

    return pending


def chunk_markdown(text: str, max_chars: int) -> list[str]:
    """Splits Markdown along paragraph and line boundaries."""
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


def parse_sentences_json(raw_text: str) -> list[str]:
    """Extracts the list of sentence strings from LLM JSON output."""
    cleaned = strip_thinking(raw_text)
    cleaned = CODE_FENCE_RE.sub("", cleaned).strip()

    candidates = [cleaned]
    obj_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if obj_match:
        candidates.append(obj_match.group(0))
    arr_match = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
    if arr_match:
        candidates.append(arr_match.group(0))

    last_err = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("sentences"), list):
                return [
                    str(s).strip()
                    for s in parsed["sentences"]
                    if str(s).strip()
                ]
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed if str(s).strip()]
        except json.JSONDecodeError as e:
            last_err = e

    raise ValueError(f"Failed to parse JSON sentences from model output: {last_err}")


async def segment_chunk(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    chunk: str,
    lang: str,
    model: str,
    max_tokens: int,
    temperature: float,
    allow_thinking: bool,
) -> list[str]:
    if not chunk or not chunk.strip():
        return []

    system_prompt = SYSTEM_PROMPT_EN if lang == "en" else SYSTEM_PROMPT_HI
    lang_label = "English" if lang == "en" else "Hindi"

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Break the following {lang_label} text into constituent sentences. "
                f'Respond ONLY with JSON matching {{"sentences": [...]}}.\n\n{chunk}'
            ),
        },
    ]

    max_attempts = 3
    use_json_mode = True
    use_extra_body = not allow_thinking

    for attempt in range(1, max_attempts + 1):
        kwargs: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if use_extra_body:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        async with semaphore:
            try:
                response = await client.chat.completions.create(**kwargs)
            except BadRequestError as e:
                err_str = str(e).lower()
                if "response_format" in err_str and use_json_mode:
                    use_json_mode = False
                    kwargs.pop("response_format", None)
                if ("extra_body" in err_str or "chat_template_kwargs" in err_str) and use_extra_body:
                    use_extra_body = False
                    kwargs.pop("extra_body", None)
                response = await client.chat.completions.create(**kwargs)

        raw = response.choices[0].message.content or ""
        try:
            return parse_sentences_json(raw)
        except ValueError:
            if attempt == max_attempts:
                raise
            # Nudge on retry if JSON formatting failed
            messages = messages + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "Your previous output was not valid JSON. "
                        'Return ONLY a valid JSON object: {"sentences": ["...", "..."]}'
                    ),
                },
            ]

    return []


async def segment_text(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    text: str,
    lang: str,
    args: argparse.Namespace,
) -> list[str]:
    chunks = chunk_markdown(text, args.max_chunk_chars)
    if not chunks:
        return []

    chunk_results = await asyncio.gather(
        *(
            segment_chunk(
                client,
                semaphore,
                chunk,
                lang,
                args.model,
                args.max_tokens,
                args.temperature,
                args.allow_thinking,
            )
            for chunk in chunks
        )
    )
    sentences: list[str] = []
    for part in chunk_results:
        sentences.extend(part)
    return sentences


async def segment_single_article(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    item: dict,
    args: argparse.Namespace,
) -> dict:
    sentences_en, sentences_hi = await asyncio.gather(
        segment_text(client, semaphore, item["markdown_en"], "en", args),
        segment_text(client, semaphore, item["markdown_hi"], "hi", args),
    )

    out_record = {
        "query": item["query"],
        "article_index": item["article_index"],
        "url": item["url"],
        "title_en": item["title_en"],
        "title_hi": item["title_hi"],
        "sentences_en": sentences_en,
        "sentences_hi": sentences_hi,
        "sentence_count_en": len(sentences_en),
        "sentence_count_hi": len(sentences_hi),
        "source_translated_at": item["translated_at"],
        "segmented_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
    }
    if args.keep_markdown:
        out_record["markdown_en"] = item["markdown_en"]
        out_record["markdown_hi"] = item["markdown_hi"]

    return out_record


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
            segmented_record = await segment_single_article(
                client, semaphore, item, args
            )
            async with file_lock:
                f_out.write(json.dumps(segmented_record, ensure_ascii=False) + "\n")
                f_out.flush()
                stats["done"] += 1
                stats["ok"] += 1
                print(
                    f"[{stats['done']}/{stats['total']}] Segmented "
                    f"({item['query']}) -> {item['url']} "
                    f"[EN: {segmented_record['sentence_count_en']}, "
                    f"HI: {segmented_record['sentence_count_hi']}]"
                )
        except Exception as e:
            failure_record = {
                "query": item["query"],
                "article_index": item["article_index"],
                "url": item["url"],
                "error_type": "segmentation_exception",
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
        f"({prev_ok} segmented, {prev_fail} skipped failures)."
    )

    pending_articles = load_pending_articles(args.input, processed_keys)
    total_pending = len(pending_articles)
    if total_pending == 0:
        print("No pending translated articles to segment into sentences. Exiting.")
        return

    base_url = normalize_vllm_url(args.url)
    print(
        f"Found {total_pending} pending article(s). Segmenting EN & HI sentences with "
        f"'{args.model}' at '{base_url}' (concurrency={args.concurrency})..."
    )

    stop_event = asyncio.Event()

    def request_stop():
        if not stop_event.is_set():
            print("\n[!] Stop requested. Finishing active articles and exiting...")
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

    print("\nSentence segmentation finished.")
    print(f" - Newly segmented: {stats['ok']} -> {args.output}")
    print(f" - Newly failed:    {stats['err']} -> {args.failures}")


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
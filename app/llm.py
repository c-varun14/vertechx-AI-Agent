"""One LLM client for every provider.

Every major provider (OpenAI, Anthropic, Google Gemini, xAI Grok, OpenRouter, Groq) offers an
OpenAI-compatible chat-completions endpoint, so we only need the `openai` SDK and a base URL.
Providers differ in which optional parameters they accept, so we retry without the parameter a
provider rejects instead of hard-coding per-provider rules.
"""

import asyncio
import contextvars
import json
import os
import re

from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError, RateLimitError

load_dotenv()

# Limits parallel calls so a 20-resume batch doesn't hit free-tier rate limits.
LLM_CONCURRENCY = asyncio.Semaphore(int(os.getenv("LLM_CONCURRENCY", "12")))

# Per-run counters (model calls, tokens, rate-limit waits). A ContextVar follows the run into every
# parallel task, so concurrent runs never mix their numbers.
RUN_USAGE: contextvars.ContextVar = contextvars.ContextVar("run_usage", default=None)


def start_usage() -> dict:
    usage = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "rate_limit_waits": 0}
    RUN_USAGE.set(usage)
    return usage


def _count(field: str, amount: int = 1) -> None:
    usage = RUN_USAGE.get()
    if usage is not None:
        usage[field] += amount


# Optional parameters a provider has rejected, remembered per (base_url, model).
_REJECTED_PARAMS: dict[tuple, set] = {}

# Dropped one by one if a provider rejects them; the first is dropped first when the error is vague.
OPTIONAL_PARAMS = ["reasoning_effort", "response_format", "temperature", "parallel_tool_calls"]
RATE_LIMIT_RETRIES = 4
MAX_RATE_LIMIT_WAIT_S = 65


def default_config() -> dict:
    load_dotenv(override=True)  # re-read .env so a changed key works without a restart
    return {
        "base_url": os.getenv("LLM_BASE_URL", "").strip(),
        "api_key": os.getenv("LLM_API_KEY", "").strip(),
        "model": os.getenv("LLM_MODEL", "").strip(),
    }


def resolve_config(override: dict | None) -> dict:
    """Per-request settings from the UI win over .env, field by field."""
    cfg = default_config()
    for key, value in (override or {}).items():
        if key in cfg and value and str(value).strip():
            cfg[key] = str(value).strip()
    return cfg


def make_client(cfg: dict) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=cfg["base_url"] or None,
        api_key=cfg["api_key"] or "missing-key",
        timeout=90,
        max_retries=2,
    )


def retry_delay(error: Exception, attempt: int) -> float:
    """How long the provider asked us to wait ('retry in 40.8s' / Retry-After), else exponential backoff."""
    text = describe_error(error)
    match = re.search(r"retry in ([\d.]+)\s*s", text, re.I) or re.search(r'"retryDelay":\s*"([\d.]+)s"', text)
    response = getattr(error, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    if match:
        seconds = float(match.group(1))
    elif header and header.replace(".", "", 1).isdigit():
        seconds = float(header)
    else:
        seconds = 2 ** (attempt + 2)
    return min(seconds + 1, MAX_RATE_LIMIT_WAIT_S)


def _param_named_in_error(error: Exception, kwargs: dict) -> str | None:
    """Pick which optional parameter to drop after a 400 error."""
    message = str(error).lower()
    present = [p for p in OPTIONAL_PARAMS if p in kwargs]
    for param in present:
        if param in message or param.replace("_", " ") in message:
            return param
    # The error didn't name a parameter: drop the riskiest one still present.
    return present[0] if present else None


async def create_completion(cfg: dict, **kwargs):
    """chat.completions.create with automatic fallback for unsupported parameters."""
    client = make_client(cfg)
    key = (cfg["base_url"], cfg["model"])
    rejected = _REJECTED_PARAMS.setdefault(key, set())
    for param in rejected:
        kwargs.pop(param, None)
    rate_limited = 0
    for _ in range(len(OPTIONAL_PARAMS) + RATE_LIMIT_RETRIES + 1):
        try:
            async with LLM_CONCURRENCY:
                _count("llm_calls")
                response = await client.chat.completions.create(model=cfg["model"], **kwargs)
            if response.usage:
                _count("prompt_tokens", response.usage.prompt_tokens or 0)
                _count("completion_tokens", response.usage.completion_tokens or 0)
            return response
        except BadRequestError as error:
            param = _param_named_in_error(error, kwargs)
            if not param:
                raise
            rejected.add(param)
            kwargs.pop(param)
        except RateLimitError as error:
            # Wait outside the semaphore so other calls aren't blocked by our sleep.
            if rate_limited >= RATE_LIMIT_RETRIES or "per day" in describe_error(error).lower():
                raise
            _count("rate_limit_waits")
            await asyncio.sleep(retry_delay(error, rate_limited))
            rate_limited += 1
    raise RuntimeError("model rejected every parameter combination")


async def chat(cfg: dict, messages: list, tools: list | None = None, temperature: float = 0.2, effort: str | None = None):
    """One chat turn; returns the assistant message object.
    effort="low" asks reasoning models to think less: used for copy/write jobs to save time and tokens."""
    kwargs = {"messages": messages, "temperature": temperature}
    if effort:
        kwargs["reasoning_effort"] = effort
    if tools:
        kwargs["tools"] = tools
    response = await create_completion(cfg, **kwargs)
    return response.choices[0].message


def describe_error(error: Exception) -> str:
    """Provider errors often hide the useful message in the response body."""
    response = getattr(error, "response", None)
    body = ""
    if response is not None:
        try:
            body = response.text
        except Exception:
            body = ""
    return f"{error} {body}".strip()[:400]


def parse_json(text: str):
    """Extract the first JSON object from model text (handles code fences and <think> blocks)."""
    if not text:
        raise ValueError("empty model reply")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"```(?:json)?", "", text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[{\[]", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
            return value
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no JSON found in model reply: {text[:200]}")


async def chat_json(cfg: dict, system: str, user: str, temperature: float = 0.0, effort: str | None = None) -> dict:
    """Ask for JSON and always return a dict; one repair retry if the reply doesn't parse."""
    messages = [
        {"role": "system", "content": system + "\nReply with one JSON object only, no prose."},
        {"role": "user", "content": user},
    ]
    kwargs = {"messages": messages, "temperature": temperature, "response_format": {"type": "json_object"}}
    if effort:
        kwargs["reasoning_effort"] = effort
    response = await create_completion(cfg, **kwargs)
    reply = response.choices[0].message.content or ""
    try:
        return parse_json(reply)
    except ValueError as error:
        messages += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"That was not valid JSON ({error}). Reply with the JSON object only."},
        ]
        response = await create_completion(cfg, messages=messages, temperature=0)
        return parse_json(response.choices[0].message.content or "")

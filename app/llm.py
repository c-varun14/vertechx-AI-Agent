"""One LLM client for every provider.

Every major provider (OpenAI, Anthropic, Google Gemini, xAI Grok, OpenRouter, Groq) offers an
OpenAI-compatible chat-completions endpoint, so we only need the `openai` SDK and a base URL.
Providers differ in which optional parameters they accept, so we retry without the parameter a
provider rejects instead of hard-coding per-provider rules.
"""

import asyncio
import json
import os
import re

from dotenv import load_dotenv
from openai import AsyncOpenAI, BadRequestError

load_dotenv()

# Limits parallel calls so a 20-resume batch doesn't hit free-tier rate limits.
LLM_CONCURRENCY = asyncio.Semaphore(int(os.getenv("LLM_CONCURRENCY", "6")))

# Optional parameters a provider has rejected, remembered per (base_url, model).
_REJECTED_PARAMS: dict[tuple, set] = {}

OPTIONAL_PARAMS = ["response_format", "temperature", "parallel_tool_calls"]


def default_config() -> dict:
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
    async with LLM_CONCURRENCY:
        for _ in range(len(OPTIONAL_PARAMS) + 1):
            try:
                return await client.chat.completions.create(model=cfg["model"], **kwargs)
            except BadRequestError as error:
                param = _param_named_in_error(error, kwargs)
                if not param:
                    raise
                rejected.add(param)
                kwargs.pop(param)
    raise RuntimeError("model rejected every parameter combination")


async def chat(cfg: dict, messages: list, tools: list | None = None, temperature: float = 0.2):
    """One chat turn; returns the assistant message object."""
    kwargs = {"messages": messages, "temperature": temperature}
    if tools:
        kwargs["tools"] = tools
    response = await create_completion(cfg, **kwargs)
    return response.choices[0].message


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


async def chat_json(cfg: dict, system: str, user: str, temperature: float = 0.0) -> dict:
    """Ask for JSON and always return a dict; one repair retry if the reply doesn't parse."""
    messages = [
        {"role": "system", "content": system + "\nReply with one JSON object only, no prose."},
        {"role": "user", "content": user},
    ]
    response = await create_completion(
        cfg, messages=messages, temperature=temperature, response_format={"type": "json_object"}
    )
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

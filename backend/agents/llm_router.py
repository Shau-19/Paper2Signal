"""
PaperSignal — LLM Router

Priority chain:
  Agent 1 & 3  → Groq openai/gpt-oss-120b      (fast, free, with retry)
  Agent 2      → DeepSeek direct API,           (reasoning)
                 falls back to DeepSeek via HF router
  Agent 4      → Sentinel local port 8001       (GRPO hype detection)
  Direct       → OpenAI GPT-4o-mini            (when model_pref="openai")
  Fallback     → OpenAI GPT-4o-mini            (when all else fails)

Changes vs previous:
  - ModelType.OPENAI added for direct model selection
  - Groq: exponential backoff retry on 429 (rate limit)
  - Groq: 3 attempts max before falling back to OpenAI
  - Agent 2: direct DeepSeek API (deepseek-flash) preferred over the HF
    router — lower latency, no router queueing. HF router kept as fallback.
"""

import asyncio
import json
import logging
import re
import time
from enum import Enum
from typing import AsyncIterator, Optional

import httpx
from config.settings import settings

logger = logging.getLogger(__name__)

GROQ_URL      = "https://api.groq.com/openai/v1/chat/completions"
OPENAI_URL    = "https://api.openai.com/v1/chat/completions"
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
DEEPSEEK_URL  = "https://api.deepseek.com/chat/completions"

DEFAULT_TEMPERATURE = 0.3


# ── Pooled HTTP client ────────────────────────────────────────────────────────
# One keep-alive client per event loop: every call reuses open TLS connections
# instead of paying a fresh handshake (~100–300 ms) per LLM request.

_client: Optional[httpx.AsyncClient] = None
_client_loop = None


def _http() -> httpx.AsyncClient:
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client_loop is not loop or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=10.0),
            limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
        )
        _client_loop = loop
    return _client


def _is_reasoning_model(model: str) -> bool:
    """OpenAI reasoning models take reasoning_effort + max_completion_tokens and
    reject sampling params like temperature."""
    m = model.lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def _openai_payload(model: str, messages: list[dict], max_tokens: int,
                    reasoning_effort: Optional[str] = None,
                    temperature: Optional[float] = None) -> dict:
    payload: dict = {"model": model, "messages": messages}
    if _is_reasoning_model(model):
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = DEFAULT_TEMPERATURE if temperature is None else temperature
    return payload


class ModelType(str, Enum):
    REASONING = "reasoning"
    FAST      = "fast"
    HYPE      = "hype"
    OPENAI    = "openai"    # direct OpenAI, no fallback chain


# ── Sentinel state tracker ────────────────────────────────────────────────────

class SentinelState:
    last_call_time: float = 0.0
    last_latency_s: float = 0.0
    avg_latency_s:  float = 0.0
    call_count:     int   = 0
    fail_count:     int   = 0
    is_warm:        bool  = False
    last_error:     str   = ""

    def record_success(self, latency: float):
        self.last_call_time = time.time()
        self.last_latency_s = round(latency, 1)
        self.call_count    += 1
        self.avg_latency_s  = round(
            0.3 * latency + 0.7 * self.avg_latency_s if self.avg_latency_s else latency, 1
        )
        self.is_warm   = True
        self.last_error = ""

    def record_failure(self, error: str):
        self.fail_count += 1
        self.last_error  = error

    def check_warmth(self):
        if self.last_call_time and (time.time() - self.last_call_time) > 1500:
            self.is_warm = False

    def to_dict(self) -> dict:
        self.check_warmth()
        return {
            "is_warm":         self.is_warm,
            "last_latency_s":  self.last_latency_s,
            "avg_latency_s":   self.avg_latency_s,
            "call_count":      self.call_count,
            "fail_count":      self.fail_count,
            "last_error":      self.last_error,
            "last_call_ago_s": round(time.time() - self.last_call_time, 0) if self.last_call_time else None,
        }


sentinel_state = SentinelState()


# ── Agent 1 & 3: Groq openai/gpt-oss-120b ───────────────────────────────────
# Exponential backoff on 429 — handles rate limits gracefully
# without failing the entire request chain.
# Falls back to openai/gpt-oss-20b if 120b returns 404.

async def _call_groq(system: str, user: str, max_retries: int = 3,
                     temperature: float = DEFAULT_TEMPERATURE) -> Optional[str]:
    if not settings.GROQ_API_KEY:
        return None

    # Try primary model first, fallback to lighter model on 404
    models_to_try = [settings.GROQ_FAST_MODEL, settings.GROQ_FALLBACK_MODEL]

    for model_id in models_to_try:
        for attempt in range(max_retries):
            try:
                resp = await _http().post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"},
                    timeout=60.0,
                    json={
                        "model":       model_id,
                        "messages":    [
                            {"role": "system", "content": system},
                            {"role": "user",   "content": user},
                        ],
                        "max_tokens":  settings.LLM_MAX_TOKENS,
                        "temperature": temperature,
                    },
                )

                if resp.status_code == 200:
                    content = resp.json()["choices"][0]["message"]["content"]
                    if content is None:
                        logger.warning(f"[Groq] Response content is None (model={model_id})")
                        return None
                    logger.info(f"[Groq] Success with model={model_id}")
                    return content.strip()

                if resp.status_code == 429:
                    wait = 2 ** attempt   # 1s → 2s → 4s
                    logger.warning(f"[Groq] Rate limited (attempt {attempt+1}/{max_retries}) — retrying in {wait}s")
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code == 404:
                    logger.warning(f"[Groq] Model {model_id} not found (404) — trying fallback model")
                    break  # Move on to next model in models_to_try

                logger.warning(f"[Groq] {resp.status_code}: {resp.text[:150]}")
                return None

            except Exception as e:
                logger.warning(f"[Groq] Attempt {attempt+1} failed: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)

    logger.warning("[Groq] All models and retries exhausted")
    return None


# ── Agent 2: DeepSeek-R1 — direct API (preferred), HF router (fallback) ──────

async def _call_deepseek_direct(system: str, user: str,
                                temperature: float = DEFAULT_TEMPERATURE) -> Optional[str]:
    """Direct DeepSeek API — OpenAI-compatible, lower latency than the HF router."""
    if not settings.DEEPSEEK_API_KEY:
        logger.warning("[DeepSeek/Direct] DEEPSEEK_API_KEY not set — skipping direct API, trying HF router")
        return None

    logger.info(f"[DeepSeek/Direct] Attempting call (model={settings.DEEPSEEK_MODEL})")
    try:
        resp = await _http().post(
            DEEPSEEK_URL,
            headers={"Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}"},
            timeout=90.0,
            json={
                "model":       settings.DEEPSEEK_MODEL,
                "messages":    [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                "max_tokens":  settings.LLM_MAX_TOKENS,
                "temperature": temperature,
                # Scoring is structured JSON output, not a task that needs
                # chain-of-thought. In thinking mode, deepseek-flash can
                # burn the entire max_tokens budget on hidden reasoning
                # tokens and return empty content (finish_reason="length")
                # — confirmed via direct API testing. Non-thinking mode is
                # faster, cheaper, and reliably returns the final answer.
                "thinking":    {"type": "disabled"},
            },
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            if not content:
                finish_reason = resp.json()["choices"][0].get("finish_reason", "unknown")
                logger.warning(f"[DeepSeek/Direct] Empty content (finish_reason={finish_reason})")
                return None
            logger.info(f"[DeepSeek/Direct] Success ({len(content)} chars)")
            return content.strip()
        logger.warning(f"[DeepSeek/Direct] {resp.status_code}: {resp.text[:300]}")
    except Exception as e:
        logger.warning(f"[DeepSeek/Direct] Failed: {type(e).__name__}: {e}")
    return None


async def _call_deepseek_hf(system: str, user: str,
                            temperature: float = DEFAULT_TEMPERATURE) -> Optional[str]:
    """DeepSeek-R1-Distill-Llama-8B via HF router — fallback if direct API is unset/fails."""
    if not settings.HF_API_KEY:
        return None
    try:
        resp = await _http().post(
            HF_ROUTER_URL,
            headers={"Authorization": f"Bearer {settings.HF_API_KEY}"},
            timeout=90.0,
            json={
                "model":       settings.HF_REASONING_MODEL,
                "messages":    [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                "max_tokens":  settings.LLM_MAX_TOKENS,
                "temperature": temperature,
            },
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None:
                logger.warning("[DeepSeek/HF] Response content is None")
                return None
            return content.strip()
        logger.warning(f"[DeepSeek/HF] {resp.status_code}: {resp.text[:150]}")
    except Exception as e:
        logger.warning(f"[DeepSeek/HF] Failed: {e}")
    return None


async def _call_deepseek(system: str, user: str,
                         temperature: float = DEFAULT_TEMPERATURE) -> Optional[str]:
    """Try direct DeepSeek API first, fall back to the HF router."""
    result = await _call_deepseek_direct(system, user, temperature)
    if result:
        return result
    logger.info("[DeepSeek] Direct API unavailable → HF router fallback")
    return await _call_deepseek_hf(system, user, temperature)


# # ── Agent 4: Sentinel — local GRPO model on port 8001 ────────────────────────
# 
# async def _call_sentinel(abstract: str) -> Optional[str]:
#     """
#     Call local GRPO hype model on port 8001.
#     Returns JSON string {"hype_score": float, "reason": str} or None.
#     """
#     t_start = time.time()
#     logger.info(f"[Sentinel] Calling ({'warm' if sentinel_state.is_warm else 'cold'})...")
# 
#     try:
#         async with httpx.AsyncClient(timeout=120.0) as client:
#             resp = await client.post(
#                 "http://localhost:8001/predict",
#                 json={"abstract": abstract[:800]},
#             )
#             if resp.status_code != 200:
#                 err = f"HTTP {resp.status_code}"
#                 sentinel_state.record_failure(err)
#                 logger.warning(f"[Sentinel] {err}")
#                 return None
# 
#             data    = resp.json()
#             latency = time.time() - t_start
#             sentinel_state.record_success(latency)
#             logger.info(f"[Sentinel] Done in {latency:.1f}s (calls={sentinel_state.call_count})")
# 
#             return json.dumps({
#                 "hype_score": data.get("hype_score"),
#                 "reason":     data.get("reason", ""),
#             })
# 
#     except Exception as e:
#         err = str(e)[:100]
#         sentinel_state.record_failure(err)
#         logger.warning(f"[Sentinel] Failed after {time.time()-t_start:.1f}s: {err}")
#     return None
# 
# 
# async def ping_sentinel() -> bool:
#     result = await _call_sentinel("A new method for efficient deep learning inference.")
#     if result:
#         logger.info("[Sentinel] Keep-alive OK")
#         return True
#     logger.warning("[Sentinel] Keep-alive failed")
#     return False

# ── Agent 4: Sentinel — local model + HF Serverless Fallback ──────────────────

SYSTEM_HYPE_PROMPT = """You are an AI research hype detector.

Predict how much buzz this paper will generate in the ML community.

STRICT SCORING RULES (VERY IMPORTANT):

8-10 -> HIGH:
- clear real-world use (infra, efficiency, systems)
- code or easy implementation
- reduces cost / latency / memory significantly
- plug-and-play for existing stacks
- widely applicable (not niche)

6-7 -> MED-HIGH:
- useful idea but limited scope OR no code

4-5 -> MED:
- incremental improvement
- moderate usefulness
- unclear adoption

1-3 -> LOW:
- theory only
- niche domain
- no experiments or implementation

CRITICAL:
- DO NOT default to 4-5
- If strong practical impact -> MUST be 7+
- If theory/niche -> MUST be <=3
- If no experiments AND no code -> score MUST be <=3

GROUNDING RULE:
- Use specific phrases from abstract
- Avoid generic statements like "novel approach"

Respond ONLY in JSON:
{"hype_score": <float 1-10>, "reason": "<specific reason>"}"""

async def _call_sentinel(abstract: str) -> Optional[str]:
    """
    Call local GRPO hype model on port 8001.
    If offline or connection fails, falls back automatically to
    Hugging Face Serverless Inference API using settings.HF_API_KEY.
    """
    t_start = time.time()
    logger.info(f"[Sentinel] Calling ({'warm' if sentinel_state.is_warm else 'cold'})...")

    # Try local port first with a fast timeout (5 seconds for ping, 60 seconds query)
    local_online = False
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            h_resp = await client.get("http://localhost:8001/health")
            if h_resp.status_code == 200:
                local_online = True
    except Exception:
        pass

    if local_online:
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    "http://localhost:8001/predict",
                    json={"abstract": abstract[:800]},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    latency = time.time() - t_start
                    sentinel_state.record_success(latency)
                    logger.info(f"[Sentinel] Local Query: Done in {latency:.1f}s (calls={sentinel_state.call_count})")
                    return json.dumps({
                        "hype_score": data.get("hype_score"),
                        "reason":     data.get("reason", ""),
                    })
                else:
                    logger.warning(f"[Sentinel] Local query returned HTTP {resp.status_code}")
        except Exception as e:
            logger.warning(f"[Sentinel] Local query exception: {e}")

    # Fallback to Hugging Face Gradio Space API
    logger.info("[Sentinel] Local model server is offline. Falling back to Hugging Face Gradio Space API...")
    try:
        from gradio_client import Client
        
        # Query your custom Space directly
        client = Client("shau1905/paper2signal-inference", verbose=False)
        
        # client.predict handles the ZeroGPU cold start/lazy loading automatically!
        result = client.predict(
            abstract=abstract[:800],
            api_name="/predict_hype"
        )
        
        if isinstance(result, dict):
            # Gradio returned the parsed dictionary directly
            score = float(result.get("hype_score", 0.0))
            reason = str(result.get("reason", ""))
            if score > 0:
                latency = time.time() - t_start
                sentinel_state.record_success(latency)
                logger.info(f"[Sentinel] HF Gradio API: Done in {latency:.1f}s")
                return json.dumps({"hype_score": score, "reason": reason})

        elif isinstance(result, str):
            # Parse fallback if string returned
            from agents.pipeline import _parse_hype_response
            score, reason = _parse_hype_response(result)
            if score > 0:
                latency = time.time() - t_start
                sentinel_state.record_success(latency)
                logger.info(f"[Sentinel] HF Gradio API: Done in {latency:.1f}s")
                return json.dumps({"hype_score": score, "reason": reason})

        logger.warning("[Sentinel] HF Gradio API returned invalid response format.")
        sentinel_state.record_failure("invalid_response_format")

    except Exception as e:
        logger.warning(f"[Sentinel] HF Gradio API Exception occurred: {e}")
        sentinel_state.record_failure(f"hf_gradio_exception_{type(e).__name__}")

    return None


async def ping_sentinel() -> bool:
    # Try calling with a dummy query to ping
    result = await _call_sentinel("A new method for efficient deep learning inference.")
    if result:
        logger.info("[Sentinel] Keep-alive OK")
        return True
    logger.warning("[Sentinel] Keep-alive failed")
    return False


# ── OpenAI (pipeline fallback) ────────────────────────────────────────────────

async def _call_openai(system: str, user: str,
                       temperature: float = DEFAULT_TEMPERATURE) -> Optional[str]:
    if not settings.OPENAI_API_KEY:
        return None
    try:
        resp = await _http().post(
            OPENAI_URL,
            headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
            timeout=60.0,
            json=_openai_payload(
                settings.OPENAI_FALLBACK_MODEL,
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=settings.LLM_MAX_TOKENS,
                reasoning_effort="none",
                temperature=temperature,
            ),
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None:
                return None
            return content.strip()
        logger.warning(f"[OpenAI] {resp.status_code}: {resp.text[:100]}")
    except Exception as e:
        logger.warning(f"[OpenAI] Failed: {e}")
    return None


# ── Chat model (RAG): structured planning + streaming generation ─────────────
# The RAG layer talks to the chat model through these functions only:
#   chat_json()   — one non-streaming call that must return JSON matching a schema
#                   (query planning; reasoning_effort="none" keeps it fast)
#   chat_stream() — token stream for the user-facing answer, with Groq as a
#                   fallback if OpenAI fails before the first token

async def _json_call(provider: str, messages: list[dict], schema: dict, name: str,
                     max_tokens: int, timeout: float, reasoning_effort: str) -> Optional[dict]:
    if provider == "groq":
        if not settings.GROQ_API_KEY:
            return None
        url, key = GROQ_URL, settings.GROQ_API_KEY
        # gpt-oss is a reasoning model and its hidden reasoning tokens count
        # against max_tokens. At the default (medium) effort it spent 316–466
        # reasoning tokens on a plan, overflowed a 400-token budget, and Groq
        # rejected the truncated JSON (json_validate_failed). Low effort used
        # 78–103 reasoning tokens, succeeded 3/3, and halved latency (~0.7 s).
        payload = {"model": settings.GROQ_FAST_MODEL, "messages": messages,
                   "max_tokens": max(max_tokens, 1000), "temperature": 0,
                   "reasoning_effort": "low"}
    else:
        if not settings.OPENAI_API_KEY:
            return None
        url, key = OPENAI_URL, settings.OPENAI_API_KEY
        payload = _openai_payload(settings.OPENAI_CHAT_MODEL, messages, max_tokens, reasoning_effort, 0.0)
    payload["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }
    try:
        resp = await _http().post(url, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=timeout)
        if resp.status_code != 200:
            logger.warning(f"[ChatJSON/{provider}] {resp.status_code}: {resp.text[:200]}")
            return None
        content = resp.json()["choices"][0]["message"].get("content")
        return json.loads(content) if content else None
    except Exception as e:
        logger.warning(f"[ChatJSON/{provider}] Failed: {type(e).__name__}: {e}")
        return None


async def chat_json(messages: list[dict], schema: dict, name: str,
                    max_tokens: int = 600, timeout: float = 8.0,
                    reasoning_effort: str = "none") -> Optional[dict]:
    """
    Strict-JSON-schema call used for query planning. Provider order comes from
    RAG_PLANNER_PROVIDER (default "groq", then OpenAI as fallback).

    Measured on 4 planning prompts: Groq gpt-oss-120b 0.66–1.1 s vs gpt-6-luna
    1.7–3.8 s, both schema-valid. Groq missed one of two dependent ("sequential")
    questions that luna caught. Planning is on the critical path of every
    question and dependent questions are rare, so speed wins by default.
    """
    first = "groq" if settings.RAG_PLANNER_PROVIDER == "groq" else "openai"
    for provider in (first, "openai" if first == "groq" else "groq"):
        out = await _json_call(provider, messages, schema, name, max_tokens, timeout, reasoning_effort)
        if out is not None:
            out["_provider"] = provider
            return out
    return None


async def prewarm_connections():
    """Open TLS connections to the LLM APIs at startup (cheap model-list calls),
    so the first user question doesn't pay the handshake. Measured: first
    planner call 5.8 s cold vs ~1.5–2 s warm."""
    targets = []
    if settings.OPENAI_API_KEY:
        targets.append(("https://api.openai.com/v1/models", settings.OPENAI_API_KEY))
    if settings.GROQ_API_KEY:
        targets.append(("https://api.groq.com/openai/v1/models", settings.GROQ_API_KEY))
    for url, key in targets:
        try:
            await _http().get(url, headers={"Authorization": f"Bearer {key}"}, timeout=10.0)
        except Exception as e:
            logger.warning(f"[Prewarm] {url}: {e}")


async def _sse_tokens(url: str, key: str, payload: dict, provider: str,
                      result: dict) -> AsyncIterator[str]:
    """POST a streaming chat completion and yield content deltas.
    Writes finish_reason into result["finish_reason"]."""
    payload = {**payload, "stream": True}
    async with _http().stream(
        "POST", url, json=payload,
        headers={"Authorization": f"Bearer {key}"},
        timeout=httpx.Timeout(120.0, connect=10.0),
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", "replace")[:200]
            raise RuntimeError(f"{provider} HTTP {resp.status_code}: {body}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices", []):
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    yield delta
                if choice.get("finish_reason"):
                    result["finish_reason"] = choice["finish_reason"]


async def chat_stream(messages: list[dict], max_tokens: int,
                      reasoning_effort: str = "low",
                      prefer: str = "openai",
                      result: Optional[dict] = None) -> AsyncIterator[str]:
    """
    Stream the answer. `result` (if given) is filled with
    {"provider", "model", "finish_reason"} once streaming ends.

    Fallback rule: if the preferred provider fails BEFORE emitting any token,
    switch to the other one. After the first token we cannot switch without
    the user seeing two half-answers, so a mid-stream failure is raised.
    """
    result = result if result is not None else {}
    providers = []
    if settings.OPENAI_API_KEY:
        providers.append("openai")
    if settings.GROQ_API_KEY:
        providers.append("groq")
    if prefer == "groq":
        providers.sort(key=lambda p: p != "groq")
    if not providers:
        raise RuntimeError("No chat provider configured (OPENAI_API_KEY / GROQ_API_KEY)")

    last_error: Optional[Exception] = None
    for provider in providers:
        if provider == "openai":
            url, key, model = OPENAI_URL, settings.OPENAI_API_KEY, settings.OPENAI_CHAT_MODEL
            payload = _openai_payload(model, messages, max_tokens, reasoning_effort)
        else:
            url, key, model = GROQ_URL, settings.GROQ_API_KEY, settings.GROQ_FAST_MODEL
            payload = {"model": model, "messages": messages,
                       "max_tokens": max_tokens, "temperature": DEFAULT_TEMPERATURE}
        result.update({"provider": provider, "model": model, "finish_reason": None})
        emitted = False
        try:
            async for tok in _sse_tokens(url, key, payload, provider, result):
                emitted = True
                yield tok
            return
        except Exception as e:
            last_error = e
            if emitted:
                raise
            logger.warning(f"[ChatStream] {provider} failed before first token: {e} — trying next provider")
    raise RuntimeError(f"All chat providers failed: {last_error}")


async def chat_complete(messages: list[dict], max_tokens: int,
                        reasoning_effort: str = "low", prefer: str = "openai") -> tuple[str, dict]:
    """Non-streaming convenience wrapper around chat_stream()."""
    info: dict = {}
    parts = [tok async for tok in chat_stream(messages, max_tokens, reasoning_effort, prefer, info)]
    return "".join(parts), info


# ── Main router ───────────────────────────────────────────────────────────────

async def llm_call(
    system:      str,
    user:        str,
    model_type:  ModelType = ModelType.FAST,
    temperature: float = DEFAULT_TEMPERATURE,
) -> str:
    """
    Route LLM calls by model type. Never raises — always returns string.

    OPENAI    → OpenAI direct, falls back to Groq if fails
    FAST      → Groq with retry, falls back to OpenAI
    REASONING → DeepSeek via direct API / HF router, falls back to Groq
    HYPE      → Sentinel ONLY — never falls back (generic = useless)

    temperature applies to every provider that accepts it (the Classifier and
    Scorer pass 0.0 so the same paper gets the same score run to run).
    """

    # ── OPENAI: direct, Groq fallback ────────────────────────────────────────
    if model_type == ModelType.OPENAI:
        logger.info("[Router] Direct → OpenAI")
        result = await _call_openai(system, user, temperature)
        if result:
            return result
        logger.warning("[Router] OpenAI failed → Groq fallback")
        result = await _call_groq(system, user, temperature=temperature)
        return result or ""

    # ── HYPE: Sentinel only ───────────────────────────────────────────────────
    if model_type == ModelType.HYPE:
        abstract = user.split("Abstract:")[-1].strip() if "Abstract:" in user else user
        try:
            raw = await _call_sentinel(abstract)
            return raw or ""
        except Exception as e:
            logger.warning(f"[Sentinel] Failed: {e}")
            return ""

    # ── REASONING: DeepSeek → Groq fallback ──────────────────────────────────
    if model_type == ModelType.REASONING:
        logger.info("[Router] Agent 2 → DeepSeek")
        result = await _call_deepseek(system, user, temperature)
        if result:
            return result
        # DeepSeek failed — record fallback before switching to Groq
        from agents.eval import record_fallback
        record_fallback("scorer")
        logger.warning("[Router] DeepSeek failed → Groq fallback")

    # ── FAST + reasoning fallback: Groq (with retry) ─────────────────────────
    result = await _call_groq(system, user, temperature=temperature)
    if result:
        return result

    # ── Final fallback: OpenAI ────────────────────────────────────────────────
    logger.info("[Router] Groq failed → OpenAI fallback")
    result = await _call_openai(system, user, temperature)
    if result:
        return result

    logger.error("[Router] All models failed")
    return ""

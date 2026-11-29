from __future__ import annotations

import base64
import json
import logging
import operator
import os
import re
import threading
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated, Any, NotRequired
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import requests
from pydantic import BaseModel, Field, field_validator, model_validator

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage
from dotenv import load_dotenv

from bwa_utils import (
    resolve_safe_path,
    safe_image_filename,
    safe_slug as _safe_slug,
    strip_env_val as _strip_env_val,
)

# Load .env — override=False keeps real env vars ahead of file values.
# strip_whitespace is handled manually so quotes around values don't break keys.
load_dotenv(override=False)

logger = logging.getLogger("bwa")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(os.getenv("BWA_LOG_LEVEL", "INFO").upper())


# ============================================================
# Blog Writer: Router → (Research?) → Orchestrator → Workers → ReducerWithImages
# Providers: Groq (text) | Tavily (search) | Cloudflare FLUX (images)
# ============================================================


# -----------------------------
# 0) Exceptions, Token & Rate-Limit Controls (Free-tier Groq friendly)
# -----------------------------
class BlogWriterError(RuntimeError):
    """Base exception for all Blog Writing Agent failures."""


class ConfigurationError(BlogWriterError):
    """Raised when a required environment variable or configuration is missing/invalid."""


class ValidationError(BlogWriterError):
    """Raised when user inputs or intermediate payloads fail validation."""


class ProviderError(BlogWriterError):
    """Raised when an external provider (Groq, Tavily, Cloudflare) fails."""

    def __init__(self, provider: str, message: str) -> None:
        self.provider = provider
        super().__init__(f"[{provider}] {message}")


MAX_RESEARCH_QUERIES = 4
MAX_TAVILY_RESULTS_PER_QUERY = 4
MAX_UNIQUE_RAW_RESULTS = 10
MAX_RAW_SNIPPET_CHARS = 280
MAX_RAW_TITLE_CHARS = 120
MAX_EVIDENCE_ITEMS = 10
MAX_EVIDENCE_SNIPPET_CHARS = 200
MAX_WORKER_EVIDENCE_ITEMS = 4
MAX_PROMPT_CHARS = 16000  # ~4000 tokens hard ceiling per LLM call (well below 7000 TPM)

# Sliding-window TPM limiter (conservative 5800 TPM budget for free-tier 7000-8000 TPM limits)
_TPM_BUDGET = int(os.getenv("GROQ_TPM_BUDGET", "5800"))
_MAX_COMPLETION_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1800"))
_rate_lock = threading.Lock()
_token_history: deque[tuple[float, int]] = deque()
_node_token_stats: dict[str, dict[str, int]] = {}


def reset_token_stats() -> None:
    """Clear per-run node token statistics in a thread-safe manner."""
    with _rate_lock:
        _node_token_stats.clear()


def get_token_stats() -> dict[str, dict[str, int]]:
    """Return a shallow copy of per-node token stats from the latest run."""
    with _rate_lock:
        return {k: dict(v) for k, v in _node_token_stats.items()}


def _truncate(text: Optional[str], max_chars: int) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def _estimate_tokens(text: str) -> int:
    # Conservative ~3.5 chars/token estimate so we never underestimate token usage
    return max(1, (len(text) + 2) // 3)


def _messages_char_len(messages: List[BaseMessage]) -> int:
    return sum(len(str(getattr(m, "content", ""))) for m in messages)


def _enforce_input_limit(messages: List[BaseMessage], node_name: str, max_chars: int = MAX_PROMPT_CHARS) -> List[BaseMessage]:
    """
    Ensure total message characters stay below max_chars before calling Groq.
    Truncates the HumanMessage body cleanly if needed, or raises ValueError if
    system prompt alone exceeds the budget.
    """
    total_chars = _messages_char_len(messages)
    if total_chars <= max_chars:
        return messages

    sys_chars = sum(len(str(m.content)) for m in messages if isinstance(m, SystemMessage))
    if sys_chars >= max_chars:
        raise ValueError(
            f"[{node_name}] System prompt alone ({sys_chars} chars) exceeds MAX_PROMPT_CHARS ({max_chars})."
        )

    remaining = max_chars - sys_chars - 64
    trimmed: List[BaseMessage] = []
    for m in messages:
        if isinstance(m, HumanMessage) and len(str(m.content)) > remaining:
            trimmed.append(HumanMessage(content=_truncate(str(m.content), max(200, remaining))))
            remaining = 0
        else:
            trimmed.append(m)
            if isinstance(m, HumanMessage):
                remaining = max(0, remaining - len(str(m.content)))
    return trimmed


def _wait_for_tpm_budget(est_tokens: int) -> None:
    """
    Thread-safe sliding-window rate pacer so parallel workers or back-to-back nodes
    do not burst past Groq's free-tier TPM limit.
    """
    with _rate_lock:
        while True:
            now = time.monotonic()
            # Drop entries older than 62s
            while _token_history and now - _token_history[0][0] > 62.0:
                _token_history.popleft()

            used = sum(tok for _, tok in _token_history)
            if used + est_tokens <= _TPM_BUDGET or not _token_history:
                _token_history.append((now, est_tokens))
                return

            oldest_ts = _token_history[0][0]
            sleep_s = max(0.5, min(62.0 - (now - oldest_ts) + 0.25, 15.0))
            time.sleep(sleep_s)


def _extract_retry_after_seconds(err_text: str, attempt: int) -> float:
    m = re.search(r"try again in (\d+(?:\.\d+)?)\s*(ms|s)", err_text, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if m.group(2).lower() == "ms":
            val /= 1000.0
        return min(max(val + 0.5, 1.0), 65.0)
    return min(2.0 ** (attempt + 1), 30.0)


def _extract_usage_tokens(resp: Any) -> Optional[tuple[int, int, int]]:
    """Extract (input_tokens, output_tokens, total_tokens) from LangChain/Groq response if present."""
    um = getattr(resp, "usage_metadata", None)
    if isinstance(um, dict) and um.get("total_tokens"):
        return (
            int(um.get("input_tokens") or 0),
            int(um.get("output_tokens") or 0),
            int(um.get("total_tokens") or 0),
        )
    rm = getattr(resp, "response_metadata", None)
    if isinstance(rm, dict):
        tu = rm.get("token_usage")
        if isinstance(tu, dict) and tu.get("total_tokens"):
            return (
                int(tu.get("prompt_tokens") or 0),
                int(tu.get("completion_tokens") or 0),
                int(tu.get("total_tokens") or 0),
            )
    return None


def _invoke_groq(runnable: Any, messages: List[BaseMessage], node_name: str, expected_output_tokens: int = 600) -> Any:
    """
    Invoke a Groq LLM or structured-output runnable with:
    1) Hard input-size enforcement
    2) Sliding-window TPM pacing
    3) Clear handling & bounded retries on transient rate limits (429 / 413 TPM)
    """
    safe_messages = _enforce_input_limit(messages, node_name=node_name)
    total_chars = _messages_char_len(safe_messages)
    est_in_tokens = _estimate_tokens(
        "\n".join(str(getattr(m, "content", "")) for m in safe_messages)
    )
    est_total = est_in_tokens + min(expected_output_tokens, _MAX_COMPLETION_TOKENS)
    with _rate_lock:
        _node_token_stats[node_name] = {
            "input_chars": total_chars,
            "est_input_tokens": est_in_tokens,
        }
    logger.info("[%s] input_chars=%d, est_input_tokens~=%d", node_name, total_chars, est_in_tokens)

    max_attempts = 4
    last_exc: Optional[Exception] = None
    for attempt in range(max_attempts):
        _wait_for_tpm_budget(est_total)
        try:
            resp = runnable.invoke(safe_messages)
            usage = _extract_usage_tokens(resp)
            if usage:
                in_tok, out_tok, tot_tok = usage
                with _rate_lock:
                    _node_token_stats[node_name].update(
                        {
                            "actual_input_tokens": in_tok,
                            "actual_output_tokens": out_tok,
                            "actual_total_tokens": tot_tok,
                        }
                    )
                    if _token_history:
                        ts, _ = _token_history.pop()
                        _token_history.append((ts, tot_tok))
            return resp
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            is_rate_limit = (
                "429" in err_str
                or "rate_limit" in err_str.lower()
                or ("413" in err_str and "tokens per minute" in err_str.lower())
            )
            if is_rate_limit and attempt < max_attempts - 1:
                # If request itself exceeded hard TPM cap even after pacing, don't loop if impossible
                req_match = re.search(r"Requested[:\s]+(\d+)", err_str)
                lim_match = re.search(r"limit[:\s]+(\d+)", err_str, re.IGNORECASE)
                if req_match and lim_match and int(req_match.group(1)) > int(lim_match.group(1)):
                    raise ProviderError(
                        "groq",
                        f"[{node_name}] Request size ({req_match.group(1)} tokens) exceeds "
                        f"Groq model TPM limit ({lim_match.group(1)}). Reduce prompt/input size.",
                    ) from exc
                wait_s = _extract_retry_after_seconds(err_str, attempt)
                logger.warning(
                    "[%s] Groq rate limit hit; retrying in %.1fs (attempt %d/%d)",
                    node_name,
                    wait_s,
                    attempt + 1,
                    max_attempts,
                )
                time.sleep(wait_s)
                continue
            raise ProviderError("groq", f"[{node_name}] Groq call failed: {exc}") from exc

    raise ProviderError("groq", f"[{node_name}] Groq call failed after {max_attempts} attempts: {last_exc}")


def _invoke_structured(schema: type[BaseModel], messages: List[BaseMessage], node_name: str, expected_output_tokens: int = 600) -> Any:
    """
    Invoke Groq with structured output reliably across Groq model variants.
    Tries native json_schema first, then function_calling, then json_mode + Pydantic validation
    if Groq returns a 400 tool_use_failed / json_validate_failed error.
    """
    methods: List[dict[str, Any]] = [
        {"method": "json_schema"},
        {"method": "function_calling"},
        {"method": "json_mode"},
    ]
    active_llm = get_llm()
    last_exc: Optional[Exception] = None
    for idx, m_kwargs in enumerate(methods):
        try:
            structured = active_llm.with_structured_output(schema, **m_kwargs)
            return _invoke_groq(
                structured,
                messages,
                node_name=node_name,
                expected_output_tokens=expected_output_tokens,
            )
        except Exception as exc:
            last_exc = exc
            err_str = str(exc)
            is_schema_err = (
                "tool_use_failed" in err_str
                or "json_validate_failed" in err_str
                or "OutputParserException" in err_str
                or "validation error" in err_str.lower()
                or "400" in err_str
            )
            if is_schema_err and idx < len(methods) - 1:
                logger.warning(
                    "[%s] Structured output (%s) failed; trying fallback method...",
                    node_name,
                    m_kwargs["method"],
                )
                if methods[idx + 1]["method"] == "json_mode":
                    schema_hint = f"\n\nReturn ONLY a valid JSON object matching schema {schema.__name__} with keys: {list(schema.model_fields.keys())}."
                    messages = [
                        SystemMessage(content=str(messages[0].content) + schema_hint),
                        *messages[1:],
                    ]
                continue
            raise
    raise RuntimeError(f"[{node_name}] Structured output failed: {last_exc}")


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False

    @field_validator("target_words")
    @classmethod
    def _validate_target_words(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("target_words must be positive")
        return max(100, min(v, 800))


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _normalize_task_ids(self) -> "Plan":
        seen: set[int] = set()
        needs_renumber = any(t.id <= 0 or (t.id in seen or seen.add(t.id)) for t in self.tasks)
        if needs_renumber:
            for idx, t in enumerate(self.tasks, 1):
                t.id = idx
        return self


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(3)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# ---- Image planning schema ----
class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    generate_images: NotRequired[bool]
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]

    final: str


# -----------------------------
# 2) LLM — Groq
# -----------------------------
# Default to openai/gpt-oss-120b:
# - Supports native strict structured outputs in langchain_groq
# - Available on this Groq account (131k context)
# - Avoids environment-level llama-3.3-70b-versatile -> qwen/qwen3.8-27b remapping
_DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
_GROQ_MODEL = _strip_env_val(os.getenv("GROQ_MODEL")) or _DEFAULT_GROQ_MODEL
_GROQ_API_KEY = _strip_env_val(os.getenv("GROQ_API_KEY"))


def get_output_dir() -> Path:
    """Return directory for generated markdown files (defaults to cwd)."""
    raw = _strip_env_val(os.getenv("BWA_OUTPUT_DIR")) or "."
    out_dir = Path(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def get_images_dir() -> Path:
    """Return directory for generated images (defaults to 'images')."""
    raw = _strip_env_val(os.getenv("BWA_IMAGES_DIR")) or "images"
    img_dir = Path(raw)
    return img_dir


def validate_config() -> dict[str, Any]:
    """
    Inspect provider environment readiness without exposing secret values.
    """
    groq_key = _strip_env_val(os.getenv("GROQ_API_KEY"))
    tavily_key = _strip_env_val(os.getenv("TAVILY_API_KEY"))
    cf_account = _strip_env_val(os.getenv("CLOUDFLARE_ACCOUNT_ID"))
    cf_token = _strip_env_val(os.getenv("CLOUDFLARE_API_TOKEN"))
    model = _strip_env_val(os.getenv("GROQ_MODEL")) or _DEFAULT_GROQ_MODEL

    return {
        "groq_configured": bool(groq_key),
        "tavily_configured": bool(tavily_key),
        "cloudflare_configured": bool(cf_account and cf_token),
        "groq_model": model,
    }


def _build_llm(api_key: Optional[str] = None, model: Optional[str] = None) -> ChatGroq:
    resolved_key = _strip_env_val(api_key or os.getenv("GROQ_API_KEY"))
    if not resolved_key:
        raise ConfigurationError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment."
        )
    resolved_model = _strip_env_val(model or os.getenv("GROQ_MODEL")) or _DEFAULT_GROQ_MODEL
    if resolved_model == "llama-3.3-70b-versatile":
        logger.warning(
            "GROQ_MODEL is set to %s; note that some local environments remap this model.",
            resolved_model,
        )
    try:
        temp = float(_strip_env_val(os.getenv("GROQ_TEMPERATURE")) or "0")
    except ValueError:
        temp = 0.0
    temp = max(0.0, min(temp, 1.0))

    try:
        retries = int(_strip_env_val(os.getenv("GROQ_MAX_RETRIES")) or "2")
    except ValueError:
        retries = 2
    retries = max(0, min(retries, 5))

    return ChatGroq(
        model=resolved_model,
        api_key=resolved_key,
        temperature=temp,
        max_tokens=_MAX_COMPLETION_TOKENS,
        max_retries=retries,
    )


llm: Optional[ChatGroq] = _build_llm(_GROQ_API_KEY, _GROQ_MODEL) if _GROQ_API_KEY else None


def get_llm() -> ChatGroq:
    """Return the active ChatGroq instance, initializing lazily if needed."""
    global llm
    if llm is None:
        llm = _build_llm()
    return llm


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """Route a technical blog topic before planning.

Modes:
- closed_book (needs_research=false): evergreen concepts/algorithms/fundamentals.
- hybrid (needs_research=true): evergreen + recent tools/models/benchmarks.
- open_book (needs_research=true): recent news, weekly roundups, "latest", pricing, policy.

If needs_research=true:
- Output 2 to 4 concise, high-signal search queries (max 4).
- Set max_results_per_query to 3 or 4.
- For open_book, focus queries on recent updates near the as-of date.
"""


def validate_run_inputs(topic: str, as_of: Optional[str]) -> tuple[str, str]:
    """Validate and normalize topic and ISO as_of date before graph execution."""
    clean_topic = re.sub(r"\s+", " ", (topic or "")).strip()
    if not clean_topic:
        raise ValidationError("Topic must be a non-empty string.")
    if len(clean_topic) > 500:
        raise ValidationError("Topic is too long (maximum 500 characters).")

    clean_as_of = (as_of or "").strip() or date.today().isoformat()
    try:
        date.fromisoformat(clean_as_of)
    except ValueError as exc:
        raise ValidationError(
            f"Invalid as_of date {clean_as_of!r}. Expected ISO format YYYY-MM-DD."
        ) from exc

    return clean_topic, clean_as_of


def router_node(state: State) -> dict:
    reset_token_stats()
    clean_topic, clean_as_of = validate_run_inputs(state.get("topic", ""), state.get("as_of", ""))
    decision = _invoke_structured(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {clean_topic}\nAs-of date: {clean_as_of}"),
        ],
        node_name="router",
        expected_output_tokens=220,
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    capped_queries = [q.strip() for q in (decision.queries or []) if q.strip()][:MAX_RESEARCH_QUERIES]

    return {
        "topic": clean_topic,
        "as_of": clean_as_of,
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": capped_queries,
        "recency_days": recency_days,
    }


def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "orchestrator"


# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = MAX_TAVILY_RESULTS_PER_QUERY) -> List[dict]:
    """
    Run a Tavily search with bounded results and truncated snippet content.
    Raises RuntimeError on hard failures.
    """
    api_key = _strip_env_val(os.getenv("TAVILY_API_KEY"))
    if not api_key:
        raise ConfigurationError(
            "TAVILY_API_KEY is not set. Add it to your .env file or environment."
        )

    bounded_results = max(1, min(int(max_results), 5))
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            max_results=bounded_results,
            search_depth="basic",
            include_answer=False,
            timeout=30,
        )
        results = (response or {}).get("results") or []
        out: List[dict] = []
        for r in results:
            url = (r.get("url") or "").strip()
            if not url:
                continue
            out.append(
                {
                    "title": _truncate(r.get("title") or "", MAX_RAW_TITLE_CHARS),
                    "url": url,
                    "snippet": _truncate(
                        r.get("content") or r.get("snippet") or "",
                        MAX_RAW_SNIPPET_CHARS,
                    ),
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                    "score": float(r.get("score") or 0.0),
                }
            )
        return out
    except Exception as exc:
        raise ProviderError("tavily", f"Tavily search failed for query '{query}': {exc}") from exc


_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source"})


def _normalize_url(url: str) -> str:
    """Strip common tracking query parameters and trailing slashes for deduplication."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
        clean_qs = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
        ]
        path = parsed.path.rstrip("/") or "/"
        return urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                path,
                "",
                urlencode(clean_qs),
                "",
            )
        )
    except Exception:
        return raw


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


RESEARCH_SYSTEM = """Synthesize web search results into an EvidencePack object with top-level key `evidence` (an array of EvidenceItem objects).
Rules:
- Keep only relevant, authoritative items with a non-empty url.
- Deduplicate by url.
- Set published_at to ISO YYYY-MM-DD if clearly present, else null (never guess).
- Keep snippet <= 160 chars.
- Output at most 10 items inside `evidence`.
"""


def _format_raw_results_compact(raw_items: List[dict]) -> str:
    lines: List[str] = []
    for i, item in enumerate(raw_items, 1):
        lines.append(
            f"{i}. {item.get('title', '')} | {item.get('url', '')} | "
            f"date={item.get('published_at') or 'unknown'} | {item.get('snippet', '')}"
        )
    return "\n".join(lines)


def _rank_and_cap_raw_results(raw: List[dict], max_items: int = MAX_UNIQUE_RAW_RESULTS) -> List[dict]:
    """Deduplicate by normalized URL, keep highest score/recency first, and cap."""
    by_url: dict[str, dict] = {}
    for item in raw:
        norm = _normalize_url(item.get("url", ""))
        if not norm:
            continue
        item_copy = dict(item)
        item_copy["url"] = norm
        existing = by_url.get(norm)
        if existing is None or float(item_copy.get("score") or 0.0) > float(existing.get("score") or 0.0):
            by_url[norm] = item_copy

    ranked = sorted(
        by_url.values(),
        key=lambda r: (
            float(r.get("score") or 0.0),
            str(r.get("published_at") or "")[:10],
        ),
        reverse=True,
    )
    return ranked[:max_items]


def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:MAX_RESEARCH_QUERIES]
    mode = state.get("mode", "hybrid")

    if not _strip_env_val(os.getenv("TAVILY_API_KEY")):
        if mode == "hybrid":
            logger.warning("[research_node] TAVILY_API_KEY is not set; skipping research in hybrid mode.")
            return {"evidence": []}
        raise ConfigurationError("TAVILY_API_KEY is required for open_book research mode.")

    raw: List[dict] = []
    errors: List[str] = []

    for q in queries:
        try:
            raw.extend(_tavily_search(q, max_results=MAX_TAVILY_RESULTS_PER_QUERY))
        except BlogWriterError as exc:
            errors.append(str(exc))

    if errors and not raw:
        raise ProviderError("tavily", "All Tavily searches failed. First error: " + errors[0])
    if errors:
        logger.warning("[research_node] some searches failed: %s", errors)

    unique_raw = _rank_and_cap_raw_results(raw, max_items=MAX_UNIQUE_RAW_RESULTS)

    if not unique_raw:
        return {"evidence": []}

    compact_raw = _format_raw_results_compact(unique_raw)
    pack = _invoke_structured(
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"Search results:\n{compact_raw}"
                )
            ),
        ],
        node_name="research",
        expected_output_tokens=700,
    )

    dedup: dict[str, EvidenceItem] = {}
    for e in pack.evidence:
        if e.url:
            e.snippet = _truncate(e.snippet, MAX_EVIDENCE_SNIPPET_CHARS)
            dedup[e.url] = e
    evidence = list(dedup.values())[:MAX_EVIDENCE_ITEMS]

    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        filtered = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]
        # Keep undated/older evidence only if strict date filtering drops everything
        evidence = filtered if filtered else evidence[:5]

    return {"evidence": evidence}


# -----------------------------
# 5) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer creating a blog outline.

Requirements:
- 5–7 tasks, each with goal + 3–5 concise bullets + target_words (150–400).
- Grounding:
  - closed_book: evergreen, no evidence dependence.
  - hybrid: use evidence for recent examples; set requires_research=true and requires_citations=true on those tasks.
  - open_book: set blog_kind="news_roundup", no tutorials unless requested, never invent events missing from evidence.
Output must match Plan schema.
"""


def _format_evidence_compact(evidence: List[EvidenceItem], max_items: int = 8) -> str:
    if not evidence:
        return "(none)"
    lines: List[str] = []
    for e in evidence[:max_items]:
        snip = _truncate(e.snippet, 120)
        lines.append(f"- {e.title} | {e.url} | {e.published_at or 'unknown'} | {snip}")
    return "\n".join(lines)


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = _invoke_structured(
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode} | As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n"
                    f"Evidence:\n{_format_evidence_compact(evidence, max_items=8)}"
                )
            ),
        ],
        node_name="orchestrator",
        expected_output_tokens=900,
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


# -----------------------------
# 6) Fanout (Per-task scoped context — avoids repeating all evidence/plan to every worker)
# -----------------------------
_STOPWORDS = frozenset(
    {"the", "and", "for", "with", "that", "this", "from", "into", "your", "how", "what", "why", "are", "was", "use"}
)


def _select_relevant_evidence(
    task: Task, mode: str, evidence: List[EvidenceItem], max_items: int = MAX_WORKER_EVIDENCE_ITEMS
) -> List[dict]:
    """
    Send only task-relevant evidence to each worker so we do not duplicate the
    entire evidence pack across every worker call.
    """
    if not evidence:
        return []
    if mode == "closed_book" and not (task.requires_research or task.requires_citations):
        return []

    task_text = f"{task.title} {task.goal} {' '.join(task.bullets)} {' '.join(task.tags)}".lower()
    keywords = {w for w in re.findall(r"[a-z0-9]{3,}", task_text) if w not in _STOPWORDS}

    scored: List[tuple[int, EvidenceItem]] = []
    for item in evidence:
        item_text = f"{item.title} {item.snippet or ''}".lower()
        score = sum(1 for kw in keywords if kw in item_text)
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [item for _, item in scored[:max_items]]
    return [
        {
            "title": _truncate(e.title, 100),
            "url": e.url,
            "published_at": e.published_at,
            "snippet": _truncate(e.snippet, 120),
        }
        for e in selected
    ]


def fanout(state: State):
    assert state["plan"] is not None
    plan = state["plan"]
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    blog_meta = {
        "blog_title": plan.blog_title,
        "audience": plan.audience,
        "tone": plan.tone,
        "blog_kind": plan.blog_kind,
        "constraints": plan.constraints[:4],
    }

    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": mode,
                "as_of": state["as_of"],
                "blog_meta": blog_meta,
                "evidence": _select_relevant_evidence(task, mode, evidence),
            },
        )
        for task in plan.tasks
    ]


# -----------------------------
# 7) Worker
# -----------------------------
WORKER_SYSTEM = """Write ONE technical blog section in Markdown starting with "## <Section Title>".
Rules:
- Cover all bullets in order; stay within target_words ±15%.
- If blog_kind=="news_roundup", focus on events + implications (no scraping/how-to tutorials).
- If mode=="open_book" or requires_citations==true, cite ONLY provided Evidence URLs via [Source](URL). If unsupported, note "Not found in provided sources."
- If requires_code==true, include one minimal code snippet.
"""


def _clean_section_markdown(raw_md: str, expected_title: str) -> str:
    """
    Strip accidental outer ```markdown ... ``` fences and ensure the section
    begins with a level-2 heading (`## <expected_title>`).
    """
    text = (raw_md or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].lstrip().startswith("```") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()

    if not re.match(r"^#{1,3}\s+", text):
        text = f"## {expected_title}\n\n{text}" if text else f"## {expected_title}"
    elif text.startswith("# ") and not text.startswith("## "):
        text = "#" + text  # normalize H1 section title to H2
    return text


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    meta = payload.get("blog_meta") or {}
    if not meta and payload.get("plan"):
        p = payload["plan"]
        meta = {
            "blog_title": p.get("blog_title", ""),
            "audience": p.get("audience", ""),
            "tone": p.get("tone", ""),
            "blog_kind": p.get("blog_kind", "explainer"),
            "constraints": (p.get("constraints") or [])[:4],
        }

    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]
    bullets_text = "\n- " + "\n- ".join(task.bullets)

    if evidence:
        evidence_text = "\n".join(
            f"- {e.title} | {e.url} | {e.published_at or 'unknown'} | {e.snippet or ''}"
            for e in evidence
        )
    else:
        evidence_text = "(none required for this section)"

    resp = _invoke_groq(
        get_llm(),
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog: {meta.get('blog_title')} | Kind: {meta.get('blog_kind')} | "
                    f"Audience: {meta.get('audience')} | Tone: {meta.get('tone')}\n"
                    f"Constraints: {meta.get('constraints')}\n"
                    f"Mode: {payload.get('mode')} | As-of: {payload.get('as_of')}\n\n"
                    f"Section: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words} | requires_citations={task.requires_citations} | requires_code={task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence:\n{evidence_text}"
                )
            ),
        ],
        node_name=f"worker_{task.id}",
        expected_output_tokens=min(900, max(350, int(task.target_words * 2))),
    )

    raw_text = str(getattr(resp, "content", "") or "").strip()
    if not raw_text:
        raise ProviderError("groq", f"[worker_{task.id}] Received empty content for section {task.title!r}.")
    rm = getattr(resp, "response_metadata", None) or {}
    if isinstance(rm, dict) and rm.get("finish_reason") == "length":
        logger.warning("[worker_%s] Response hit max_tokens limit; section may be truncated.", task.id)

    section_md = _clean_section_markdown(raw_text, task.title)
    return {"sections": [(task.id, section_md)]}


# ============================================================
# 8) ReducerWithImages subgraph
#    merge_content → decide_images → generate_and_place_images
# ============================================================
def merge_content(state: State) -> dict:
    plan = state.get("plan")
    if plan is None:
        raise ValidationError("merge_content called without plan.")
    raw_sections = state.get("sections") or []
    ordered_sections = [md.strip() for _, md in sorted(raw_sections, key=lambda x: x[0]) if (md or "").strip()]
    if not ordered_sections:
        raise ValidationError("merge_content received no non-empty sections to assemble.")
    body = "\n\n".join(ordered_sections).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


DECIDE_IMAGES_SYSTEM = """Decide if up to 3 technical diagrams/visuals will improve this blog.

Input is a compact outline of the blog's headings and opening snippets.
Rules:
- Max 3 images total (`[[IMAGE_1]]`, `[[IMAGE_2]]`, `[[IMAGE_3]]`).
- Prefer technical diagrams/architecture flows with clear labels; avoid decorative images.
- In `md_with_placeholders`, list ONLY the chosen `## Heading` line(s) followed immediately by the placeholder line `[[IMAGE_k]]` on the next line.
- If no images are needed, set `md_with_placeholders=""` and `images=[]`.
Return strictly GlobalImagePlan.
"""


def _build_compact_outline(merged_md: str) -> str:
    """Extract title + each ## section heading + first 180 chars for lightweight image planning."""
    lines = merged_md.splitlines()
    out: List[str] = []
    snippet_chars = 0
    in_section = False

    for line in lines:
        if line.startswith("# ") or line.startswith("## "):
            out.append(line)
            snippet_chars = 0
            in_section = True
        elif in_section and line.strip() and snippet_chars < 180:
            take = _truncate(line.strip(), 180 - snippet_chars)
            out.append(take)
            snippet_chars += len(take)

    return _truncate("\n".join(out), 4500)


def _insert_placeholders_into_markdown(merged_md: str, image_plan: GlobalImagePlan) -> str:
    """
    Map placeholders from compact `image_plan.md_with_placeholders` back into the
    full `merged_md` right after the associated `## Section` heading (or at the
    end if no heading match is found), preserving 100% of the generated blog text.
    """
    images = (image_plan.images or [])[:3]
    if not images:
        return merged_md

    compact_lines = (image_plan.md_with_placeholders or "").splitlines()
    # Map placeholder -> preceding heading line from model output
    placeholder_to_heading: dict[str, str] = {}
    last_heading: Optional[str] = None
    for line in compact_lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            last_heading = stripped
        for spec in images:
            if spec.placeholder in stripped and spec.placeholder not in placeholder_to_heading:
                placeholder_to_heading[spec.placeholder] = last_heading or ""

    result_md = merged_md
    used_headings: set[str] = set()
    for spec in images:
        ph = spec.placeholder
        if ph in result_md:
            continue
        heading = placeholder_to_heading.get(ph, "")
        inserted = False
        if heading:
            clean_h = heading.lstrip("#").strip()
            pattern = re.compile(rf"(^#{{1,4}}\s+{re.escape(clean_h)}\s*$)", re.MULTILINE | re.IGNORECASE)
            if pattern.search(result_md):
                result_md = pattern.sub(rf"\1\n\n{ph}", result_md, count=1)
                used_headings.add(clean_h.lower())
                inserted = True
        if not inserted:
            # Fallback: pick the first ## heading not yet paired with an image
            for m in re.finditer(r"^##\s+(.+)$", result_md, re.MULTILINE):
                h_text = m.group(1).strip().lower()
                if h_text not in used_headings:
                    pos = m.end()
                    result_md = result_md[:pos] + f"\n\n{ph}" + result_md[pos:]
                    used_headings.add(h_text)
                    inserted = True
                    break
        if not inserted:
            result_md = result_md.rstrip() + f"\n\n{ph}\n"

    return result_md


def decide_images(state: State) -> dict:
    merged_md = state["merged_md"]
    if state.get("generate_images", True) is False:
        logger.info("[decide_images] Skipping image planning (generate_images=False).")
        return {"md_with_placeholders": merged_md, "image_specs": []}
    plan = state["plan"]
    assert plan is not None

    compact_outline = _build_compact_outline(merged_md)
    image_plan = _invoke_structured(
        GlobalImagePlan,
        [
            SystemMessage(content=DECIDE_IMAGES_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog kind: {plan.blog_kind} | Topic: {state['topic']}\n\n"
                    f"Outline:\n{compact_outline}"
                )
            ),
        ],
        node_name="decide_images",
        expected_output_tokens=600,
    )

    full_md_with_placeholders = _insert_placeholders_into_markdown(merged_md, image_plan)
    capped_images = (image_plan.images or [])[:3]

    return {
        "md_with_placeholders": full_md_with_placeholders,
        "image_specs": [img.model_dump() for img in capped_images],
    }


# -------------------------------------------------------
# Cloudflare Workers AI — FLUX.1 [schnell] image generation
# -------------------------------------------------------
_CF_API_BASE = "https://api.cloudflare.com/client/v4/accounts"
_CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
_CF_TIMEOUT = 90  # seconds


def _detect_image_extension(img_bytes: bytes) -> Optional[str]:
    """Return 'png', 'jpg', or 'webp' from magic bytes, or None if unrecognized."""
    if img_bytes[:4] == b"\x89PNG":
        return "png"
    if img_bytes[:2] == b"\xff\xd8":
        return "jpg"
    if img_bytes[8:12] == b"WEBP":
        return "webp"
    return None


_CF_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def _get_flux_steps() -> int:
    """Return validated FLUX diffusion steps in range [1, 8] (default 4)."""
    try:
        steps = int(_strip_env_val(os.getenv("CLOUDFLARE_FLUX_STEPS")) or "4")
    except ValueError:
        steps = 4
    return max(1, min(steps, 8))


def _sanitize_image_prompt(prompt: str) -> str:
    """Remove control chars, normalize whitespace, and enforce 2048-char API limit."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", (prompt or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValidationError("Image prompt must not be empty.")
    return cleaned[:2048]


def _cloudflare_generate_image_bytes(prompt: str) -> bytes:
    """
    Generate an image via Cloudflare Workers AI (FLUX.1 schnell).

    Returns raw PNG/JPEG/WebP bytes.
    Raises ConfigurationError/ProviderError with a descriptive message on failure.
    Does NOT log API credentials.
    """
    account_id = _strip_env_val(os.getenv("CLOUDFLARE_ACCOUNT_ID"))
    api_token = _strip_env_val(os.getenv("CLOUDFLARE_API_TOKEN"))

    if not account_id:
        raise ConfigurationError(
            "CLOUDFLARE_ACCOUNT_ID is not set. Add it to your .env file."
        )
    if not api_token:
        raise ConfigurationError(
            "CLOUDFLARE_API_TOKEN is not set. Add it to your .env file."
        )

    url = f"{_CF_API_BASE}/{account_id}/ai/run/{_CF_MODEL}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "prompt": _sanitize_image_prompt(prompt),
        "steps": _get_flux_steps(),
    }

    max_attempts = 3
    resp: Optional[requests.Response] = None
    for attempt in range(max_attempts):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=_CF_TIMEOUT)
        except requests.exceptions.Timeout as exc:
            if attempt < max_attempts - 1:
                wait_s = 1.5 * (attempt + 1)
                logger.warning("Cloudflare timeout; retrying in %.1fs (%d/%d)", wait_s, attempt + 1, max_attempts)
                time.sleep(wait_s)
                continue
            raise ProviderError(
                "cloudflare",
                f"Image generation timed out after {_CF_TIMEOUT}s. Check your network or try again.",
            ) from exc
        except requests.exceptions.RequestException as exc:
            if attempt < max_attempts - 1:
                wait_s = 1.5 * (attempt + 1)
                logger.warning("Cloudflare request error; retrying in %.1fs (%d/%d)", wait_s, attempt + 1, max_attempts)
                time.sleep(wait_s)
                continue
            raise ProviderError("cloudflare", f"Request error: {exc}") from exc

        if resp.status_code in _CF_RETRYABLE_STATUS and attempt < max_attempts - 1:
            wait_s = 1.5 * (attempt + 1)
            logger.warning(
                "Cloudflare transient HTTP %d; retrying in %.1fs (%d/%d)",
                resp.status_code,
                wait_s,
                attempt + 1,
                max_attempts,
            )
            time.sleep(wait_s)
            continue
        break

    assert resp is not None
    if not resp.ok:
        raise ProviderError(
            "cloudflare",
            f"API returned HTTP {resp.status_code}. Body (first 400 chars): {resp.text[:400]}",
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise ProviderError(
            "cloudflare",
            f"Returned non-JSON response (status {resp.status_code}). First 400 chars: {resp.text[:400]}",
        ) from exc

    if not data.get("success"):
        errors = data.get("errors") or []
        raise ProviderError("cloudflare", f"API reported failure. Errors: {errors}")

    result = data.get("result") or {}
    b64_image = result.get("image")

    if not b64_image:
        raise ProviderError(
            "cloudflare",
            f"Returned success=true but 'result.image' is missing or empty. Keys: {list(result.keys())}",
        )

    try:
        img_bytes = base64.b64decode(b64_image)
    except Exception as exc:
        raise ProviderError("cloudflare", f"Failed to base64-decode image: {exc}") from exc

    if _detect_image_extension(img_bytes) is None:
        raise ProviderError(
            "cloudflare",
            f"Data does not look like a valid image (first 16 bytes: {img_bytes[:16].hex()}).",
        )

    return img_bytes


# -------------------------------------------------------
# Metadata sidecar persistence for Past Blogs
# -------------------------------------------------------
def _save_blog_metadata(output_dir: Path, slug: str, state: State) -> None:
    """Save non-secret run metadata (plan, evidence, image_specs) next to the .md file."""
    try:
        plan_obj = state.get("plan")
        plan_data = plan_obj.model_dump() if hasattr(plan_obj, "model_dump") else plan_obj
        ev_list = [
            e.model_dump() if hasattr(e, "model_dump") else e
            for e in (state.get("evidence") or [])
        ]
        meta = {
            "topic": state.get("topic", ""),
            "mode": state.get("mode", ""),
            "as_of": state.get("as_of", ""),
            "plan": plan_data,
            "evidence": ev_list,
            "image_specs": state.get("image_specs") or [],
        }
        meta_path = resolve_safe_path(output_dir, f"{slug}.meta.json")
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to write metadata sidecar for %s: %s", slug, exc)


def load_blog_metadata(md_path: Path) -> Optional[dict]:
    """Load optional .meta.json sidecar corresponding to a saved .md blog file."""
    meta_path = md_path.with_suffix(".meta.json")
    if not meta_path.exists() or not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Could not parse metadata sidecar %s: %s", meta_path, exc)
        return None


# -------------------------------------------------------
# generate_and_place_images
# -------------------------------------------------------
def generate_and_place_images(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = (state.get("image_specs", []) or [])[:3]
    output_dir = get_output_dir()
    slug = _safe_slug(plan.blog_title)

    if not image_specs:
        filename = f"{slug}.md"
        resolve_safe_path(output_dir, filename).write_text(md, encoding="utf-8")
        _save_blog_metadata(output_dir, slug, state)
        return {"final": md}

    images_dir = get_images_dir()
    images_dir.mkdir(parents=True, exist_ok=True)

    for spec in image_specs:
        placeholder = spec["placeholder"]
        filename = safe_image_filename(spec.get("filename", ""))
        out_path = resolve_safe_path(images_dir, filename)
        stem = Path(filename).stem
        existing_match = next(
            (
                resolve_safe_path(images_dir, f"{stem}.{ext}")
                for ext in ("png", "jpg", "jpeg", "webp")
                if resolve_safe_path(images_dir, f"{stem}.{ext}").exists()
            ),
            None,
        )

        if out_path.exists():
            logger.info("[generate_and_place_images] Reusing existing image: %s", out_path)
        elif existing_match is not None:
            out_path = existing_match
            filename = existing_match.name
            spec["filename"] = filename
            logger.info("[generate_and_place_images] Reusing existing image: %s", out_path)
        else:
            try:
                img_bytes = _cloudflare_generate_image_bytes(spec["prompt"])
                real_ext = _detect_image_extension(img_bytes)
                if real_ext and Path(filename).suffix.lower() != f".{real_ext}":
                    filename = f"{stem}.{real_ext}"
                    spec["filename"] = filename
                    out_path = resolve_safe_path(images_dir, filename)
                out_path.write_bytes(img_bytes)
                logger.info("[generate_and_place_images] Saved %s (%d bytes)", out_path, len(img_bytes))
            except Exception as exc:
                prompt_block = (
                    f"> **[IMAGE GENERATION FAILED]** {spec.get('caption', '')}\n>\n"
                    f"> **Alt:** {spec.get('alt', '')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt', '')}\n>\n"
                    f"> **Error:** {exc}\n"
                )
                md = md.replace(placeholder, prompt_block)
                logger.error("[generate_and_place_images] ERROR for %s: %s", filename, exc)
                continue

        img_md = f"![{spec['alt']}](images/{filename})\n*{spec['caption']}*"
        md = md.replace(placeholder, img_md)

    filename = f"{slug}.md"
    resolve_safe_path(output_dir, filename).write_text(md, encoding="utf-8")
    _save_blog_metadata(output_dir, slug, state)
    return {"final": md}


# -------------------------------------------------------
# Build reducer subgraph
# -------------------------------------------------------
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -------------------------------------------------------
# 9) Build main graph
# -------------------------------------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()

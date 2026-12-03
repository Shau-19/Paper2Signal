"""
Paper2Signal — query planner (multi-hop decomposition)

One fast structured-output call (gpt-6-luna, reasoning_effort="none", strict
JSON schema) turns the user's message into a retrieval plan:

  intent         — drives evidence budget, reasoning effort and answer format
  strategy       — single     : one retrieval answers it
                   parallel   : independent parts (compare A vs B, "X and Y")
                                → one sub-question each, retrieved together
                   sequential : a later part needs an entity the first part
                                must find ("what does the top-scored RAG paper
                                build on?") → one bridge hop, see bridge()
  sub_questions  — 1–3 SELF-CONTAINED search queries. Follow-ups are resolved
                   against the conversation here ("how does it compare to
                   LoRA?" → "<method> vs LoRA parameter efficiency"), so
                   retrieval never sees an ambiguous pronoun.

Global chat additionally gets: a structured route (score/hype lists come from
SQL, not similarity search), a domain filter, and whether to hit live ArXiv
plus the key phrases to search it with.

If the planner is unavailable or slower than RAG_PLANNER_TIMEOUT_S, a
rule-based plan is used, so chat degrades to single-hop instead of failing.
Hops are capped at 2: each extra hop costs an LLM round trip, and questions
needing three dependent lookups are rare for a paper assistant.
"""

import logging
import re
from datetime import date
from typing import Optional

from agents.llm_router import chat_json
from config.settings import settings

logger = logging.getLogger(__name__)

MAX_SUB_QUESTIONS = 3

DEEP_INTENTS   = ["explain", "implement", "math", "formula", "results", "compare", "discuss", "short", "off_topic"]
GLOBAL_INTENTS = ["factual", "compare", "recommend", "practical", "learning", "latest", "off_topic"]
STRATEGIES     = ["single", "parallel", "sequential"]
STRUCTURED     = ["none", "hidden_gems", "top_scored", "overhyped", "recently_analyzed"]
DOMAINS        = ["", "RAG", "Fine-tuning", "Reasoning", "Vision", "Multimodal", "LLM", "Diffusion",
                  "NLP", "RL", "Agents", "Robotics", "Optimization", "Efficiency", "Training", "Alignment"]


def _str_array() -> dict:
    return {"type": "array", "items": {"type": "string"}}


DEEP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent", "strategy", "sub_questions"],
    "properties": {
        "intent":        {"type": "string", "enum": DEEP_INTENTS},
        "strategy":      {"type": "string", "enum": STRATEGIES},
        "sub_questions": _str_array(),
    },
}

GLOBAL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["intent", "strategy", "sub_questions", "structured", "domain",
                 "needs_live_arxiv", "arxiv_keywords"],
    "properties": {
        "intent":           {"type": "string", "enum": GLOBAL_INTENTS},
        "strategy":         {"type": "string", "enum": STRATEGIES},
        "sub_questions":    _str_array(),
        "structured":       {"type": "string", "enum": STRUCTURED},
        "domain":           {"type": "string", "enum": DOMAINS},
        "needs_live_arxiv": {"type": "boolean"},
        "arxiv_keywords":   _str_array(),
    },
}

BRIDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sub_questions"],
    "properties": {"sub_questions": _str_array()},
}

_STRATEGY_RULES = """strategy:
- "single": one search answers it.
- "parallel": independent parts, e.g. "compare A and B" or "what is X and how is it trained" → one sub-question per part.
- "sequential": ONLY when a later part depends on something the first part must find, e.g. "what dataset does the baseline in their main table use?" (find the baseline first). Put the parts in order.
sub_questions: 1-3 self-contained search queries, each at most 12 words, in technical terms. Resolve pronouns and follow-ups using the conversation. No filler words, do not answer the question."""

DEEP_PLANNER_SYSTEM = f"""You plan retrieval over the full text of ONE research paper for an ML engineer.

intent:
- implement: wants code or how to build/reproduce it
- math: derivation or proof; formula: a specific equation or loss
- results: numbers, benchmarks, ablations; compare: vs other methods
- explain: how/why something works; short: a one-line fact; discuss: anything else
- off_topic: unrelated to the paper or to ML (refuse)

{_STRATEGY_RULES}
For implement, use separate sub-questions for the architecture/components, the training objective or loss, and hyperparameters or implementation details.
Never put the paper's title in a sub-question: every search already runs inside this paper."""

GLOBAL_PLANNER_SYSTEM = f"""You plan retrieval for a research assistant over a catalogue of ArXiv ML papers.
Each analysed paper has a production-readiness score (0-10), an action label, and a predicted hype score (1-10). A hidden gem has score >= 7 and hype <= 4.

intent: factual | compare | recommend (what to read/use) | practical (production, deployment, stack) | learning (how to get into a topic) | latest (new/recent work) | off_topic (not about ML research: refuse).

{_STRATEGY_RULES}
Global sub-questions describe the research topic only; never put our score names (production-readiness, hype, hidden gem) in them.
structured: use a database list only when the user asks for papers ranked by our scores: hidden_gems, top_scored, overhyped (high hype, low production score), recently_analyzed. Otherwise "none".
domain: set only if the user restricts a structured list to a domain, else "".
needs_live_arxiv: true only if the user asks about new, latest, recent or this week's papers.
arxiv_keywords: 1-3 short key phrases to search ArXiv with, e.g. ["speculative decoding", "draft model"]."""

BRIDGE_SYSTEM = """You are the second hop of a multi-step search. Rewrite the remaining sub-questions so each is a self-contained search query, replacing references (e.g. "the baseline", "that method") with the specific names found in the evidence. Do not answer them. If the evidence does not contain the needed name, keep the sub-question as it is."""


# ── Heuristic fallbacks (used when the planner is unavailable) ────────────────

_FORMULA_P   = [r"\b(formula|equation|notation|loss function|objective)\b", r"\bwhat('s| is) the (formula|equation|math|loss)\b"]
_MATH_P      = [r"\b(proof|derivation|theorem|lemma|derive)\b", r"\bmath(ematical)?\b"]
_IMPLEMENT_P = [r"\b(implement|code|build|write|create|reproduce|script)\b", r"\bhow (do i|to|can i) (use|integrate|run|apply|set up)\b", r"\bshow.{0,20}(code|implementation)\b"]
_RESULTS_P   = [r"\b(results?|findings?|performance|benchmark|accuracy|evaluation|scores?)\b"]
_COMPARE_P   = [r"\bvs\.?\b", r"\bversus\b", r"\bdifference between\b", r"\bcompare\b"]
_EXPLAIN_P   = [r"\bwhat is\b", r"\bhow does\b", r"\bexplain\b", r"\bwhy does\b", r"\bintuition\b", r"\bsummar(ize|y)\b"]
_SHORT_P     = [r"\bwho (wrote|authored|created)\b", r"\bwhen was\b", r"\bhow many\b"]


def detect_intent(query: str) -> str:
    """Weighted rule-based intent: every matching pattern adds to its intent; highest wins."""
    q = query.lower()
    scores = {k: 0 for k in ("formula", "math", "implement", "results", "compare", "explain", "short")}
    for intent, pats, w in (("formula", _FORMULA_P, 3), ("math", _MATH_P, 3), ("implement", _IMPLEMENT_P, 3),
                            ("results", _RESULTS_P, 2), ("compare", _COMPARE_P, 2),
                            ("explain", _EXPLAIN_P, 1), ("short", _SHORT_P, 3)):
        scores[intent] += sum(w for p in pats if re.search(p, q))
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "discuss"


def _heuristic_global(query: str) -> dict:
    q = query.lower()
    structured = "none"
    if re.search(r"hidden gems?|underrated|under-the-radar", q):
        structured = "hidden_gems"
    elif re.search(r"over-?hyped|overrated", q):
        structured = "overhyped"
    elif re.search(r"\b(top|best|highest)[- ](scored|rated|ranked)\b|\bhighest score", q):
        structured = "top_scored"
    latest = bool(re.search(r"\b(latest|recent|newest|new papers?|this week|today|just (released|published))\b", q))
    intent = "latest" if latest else ("compare" if any(re.search(p, q) for p in _COMPARE_P) else "factual")
    words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", query)
             if w.lower() not in {"what", "which", "papers", "paper", "best", "latest", "recent", "about",
                                  "the", "and", "for", "are", "how", "new", "this", "week", "there", "any",
                                  "with", "that", "does", "show", "give", "find", "tell"}]
    return {"intent": intent, "strategy": "single", "sub_questions": [query], "structured": structured,
            "domain": "", "needs_live_arxiv": latest, "arxiv_keywords": [" ".join(words[:3])] if words else [],
            "planner": "heuristic"}


def _history_block(history: list[dict], turns: int = 2) -> str:
    lines = []
    for m in (history or [])[-turns * 2:]:
        role = "User" if m.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {str(m.get('content', ''))[:400]}")
    return "\n".join(lines)


def _clean(plan: dict, query: str) -> dict:
    subs = [s.strip() for s in plan.get("sub_questions", []) if s and s.strip()][:MAX_SUB_QUESTIONS]
    plan["sub_questions"] = subs or [query]
    if plan.get("strategy") == "single":
        plan["sub_questions"] = plan["sub_questions"][:1]
    if "arxiv_keywords" in plan:
        plan["arxiv_keywords"] = [k for k in plan["arxiv_keywords"] if k.strip()][:3]
    return plan


# ── Public API ────────────────────────────────────────────────────────────────

async def plan_deep(query: str, history: list[dict], paper_title: str) -> dict:
    convo = _history_block(history)
    user = (f"Paper: {paper_title}\n"
            + (f"Conversation so far:\n{convo}\n" if convo else "")
            + f"New message: {query}")
    plan = await chat_json(
        [{"role": "system", "content": DEEP_PLANNER_SYSTEM}, {"role": "user", "content": user}],
        DEEP_SCHEMA, "deep_plan", max_tokens=400, timeout=settings.RAG_PLANNER_TIMEOUT_S,
    )
    if not plan:
        return {"intent": detect_intent(query), "strategy": "single", "sub_questions": [query],
                "planner": "heuristic"}
    plan["planner"] = plan.pop("_provider", "llm")
    plan = _clean(plan, query)
    # Every deep-chat search already runs inside this paper, so a copied title
    # only adds noise to BM25 and the embedding. Prompts are suggestions;
    # strip it deterministically.
    plan["sub_questions"] = [strip_title(s, paper_title) for s in plan["sub_questions"]]
    return plan


def strip_title(text: str, title: str) -> str:
    """Remove a copied paper title (and a leading "in"/"of"/"the paper") from a
    sub-question. Matches the whole title on word boundaries only, and only for
    titles long enough to be unambiguous — a short title like "T" must never
    delete letters from ordinary words."""
    title = (title or "").strip()
    if len(title) < 12:
        return text
    pattern = re.compile(
        r"\s*\b(?:in|of|from|for)?\s*(?:the paper\s*)?[\"'“”]?" + r"\b" + re.escape(title) + r"\b[\"'“”]?",
        re.IGNORECASE,
    )
    return pattern.sub("", text).strip(" ,.;:-") or text


async def plan_global(query: str, history: list[dict]) -> dict:
    convo = _history_block(history)
    # Today's date: without it the planner wrote "2024" into "recent" sub-questions
    user = (f"Today: {date.today():%B %d, %Y}\n" + (f"Conversation so far:\n{convo}\n" if convo else "")
            + f"New message: {query}")
    plan = await chat_json(
        [{"role": "system", "content": GLOBAL_PLANNER_SYSTEM}, {"role": "user", "content": user}],
        GLOBAL_SCHEMA, "global_plan", max_tokens=400, timeout=settings.RAG_PLANNER_TIMEOUT_S,
    )
    if not plan:
        return _ground_global(_heuristic_global(query), query)
    plan["planner"] = plan.pop("_provider", "llm")
    return _ground_global(_clean(plan, query), query)


def _domain_named(domain: str, query: str) -> bool:
    """True if the question itself names the domain ("overhyped RAG papers")."""
    pattern = re.escape(domain.lower()).replace(r"\-", "[- ]?")
    return bool(re.search(rf"\b{pattern}s?\b", query.lower()))


# Words that only describe a score list, not a research topic
_ROUTE_WORDS = re.compile(
    r"^(?:hidden|gems?|sentinel|find|found|did|has|have|overhyped?|overrated|hyped?|hypes|scored?|scores|"
    r"highest|rated|ranked|ranking|analy[sz]ed|analysis|list|most|ml|ai|machine|learning|worth|reading|read|"
    r"catalog(?:ue)?|database|there|so|far|now|again|all|should|could|would|why|how|many)$"
)


def topic_words(query: str) -> list[str]:
    """Research-topic words left after removing constraint words, score-list
    words and domain names. Empty → the question is only about a score list."""
    from ml.paper_search import _META_WORDS
    domains = {d.lower() for d in DOMAINS if d}
    words = re.findall(r"[a-z0-9][a-z0-9\-]*", _META_WORDS.sub(" ", query.lower()))
    return [w for w in words if len(w) > 2 and not _ROUTE_WORDS.match(w)
            and w not in domains and w.rstrip("s") not in domains]


def _ground_global(plan: dict, query: str) -> dict:
    """Deterministic checks on the global plan. Each rule fixes a failure seen
    in real use; the LLM plan is a proposal, these are invariants.
    - A domain filter must come from the current question. With history, the
      planner carried the previous topic over ("LLM") and filtered a
      "what's overhyped?" list to zero papers.
    - A score list answers a question that is only about scores. If the
      question also has a research topic ("which papers reduce LLM inference
      cost are production-ready?") the planner sometimes picked "top_scored",
      which replaced topic search with the 8 best papers on any topic. Topic
      questions use retrieval, then order relevant papers by score.
    - Score lists come from our own analyses; ArXiv has no scores, so a live
      search there would only add latency.
    - "off_topic" contradicts a plan that picked a score list or a domain
      (seen with history: "overhyped papers in Vision" was refused)."""
    if plan.get("domain") and not _domain_named(plan["domain"], query):
        plan["domain"] = ""
    if plan.get("structured", "none") != "none" and topic_words(query):
        plan["structured"] = "none"
    if plan.get("structured", "none") != "none":
        plan["needs_live_arxiv"] = False
    if plan.get("intent") == "off_topic" and (plan.get("structured", "none") != "none" or plan.get("domain")):
        plan["intent"] = "recommend"
    return plan


async def bridge(original: str, remaining: list[str], evidence: str) -> list[str]:
    """Second hop of a sequential plan: make the remaining sub-questions concrete
    using what the first hop found. Falls back to the unchanged sub-questions."""
    if not remaining:
        return []
    user = (f"Original question: {original}\n\nEvidence from the first search:\n{evidence[:4000]}\n\n"
            "Remaining sub-questions:\n" + "\n".join(f"- {s}" for s in remaining))
    out = await chat_json(
        [{"role": "system", "content": BRIDGE_SYSTEM}, {"role": "user", "content": user}],
        BRIDGE_SCHEMA, "bridge", max_tokens=300, timeout=settings.RAG_PLANNER_TIMEOUT_S,
    )
    subs = [s.strip() for s in (out or {}).get("sub_questions", []) if s and s.strip()]
    return subs[:len(remaining)] or remaining

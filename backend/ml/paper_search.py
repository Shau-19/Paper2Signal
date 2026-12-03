"""
Paper2Signal — catalogue search for global chat

Three sources, each used for what it is good at:

  1. search_local()   — hybrid retrieval over every ingested paper
                        (title + abstract): dense (ChromaDB HNSW) + Okapi BM25,
                        fused with RRF, reranked by the cross-encoder.
  2. structured()     — questions about scores ("hidden gems", "overhyped",
                        "top papers in RAG") are database filters, not
                        similarity search. A fixed, whitelisted set of SQL
                        queries; the planner picks one by name (no text-to-SQL).
  3. search_arxiv()   — live ArXiv API, only when the question is about recent
                        work or the local catalogue has nothing relevant.
                        Async with a hard timeout, so a slow ArXiv never
                        stalls the answer.

SQLite is the source of truth for scores; ChromaDB only holds vectors.
attach_scores() joins the two at query time, so an analysis that finished a
second ago is already visible to chat.
"""

import asyncio
import logging
import re
import threading
import time
import xml.etree.ElementTree as ET
from typing import Optional

import httpx
from sqlalchemy import select

from agents.verdicts import (GEM_MAX_HYPE, GEM_MIN_SCORE, OVERHYPED_MAX_SCORE, OVERHYPED_MIN_HYPE,
                             is_hidden_gem)
from config.settings import settings
from ml.search_models import BM25, embed, rerank_scores, rrf

logger = logging.getLogger(__name__)

MAX_RERANK_PAIRS = 16   # cross-encoder pairs per search call (all queries together)

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_CATS = "(cat:cs.LG OR cat:cs.CL OR cat:cs.AI OR cat:cs.CV OR cat:cs.IR OR cat:stat.ML)"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}


# ── 1. Local hybrid search ────────────────────────────────────────────────────

_bm25_lock = threading.Lock()
_bm25_cache: dict = {"count": -1}


def _catalogue_bm25(collection):
    """BM25 over all paper documents; rebuilt only when the paper count changes."""
    count = collection.count()
    if _bm25_cache["count"] != count:
        with _bm25_lock:
            if _bm25_cache["count"] != count:
                res = collection.get(include=["documents", "metadatas"], limit=max(count, 1))
                _bm25_cache.update({
                    "count": count,
                    "ids":   res["ids"],
                    "docs":  {i: d for i, d in zip(res["ids"], res["documents"])},
                    "metas": {i: m for i, m in zip(res["ids"], res["metadatas"])},
                    "bm25":  BM25(res["documents"]),
                })
                logger.info(f"[PaperSearch] BM25 built over {count} papers")
    return _bm25_cache


def _paper_text(doc: str) -> str:
    """Stored docs are 'Title. Title. Abstract' (title doubled for embedding);
    the reranker should read it once."""
    parts = doc.split(". ", 2)
    if len(parts) == 3 and parts[0] == parts[1]:
        return f"{parts[0]}. {parts[2]}"
    return doc


# Words that state a constraint on the answer (recency, readiness, "papers")
# rather than its topic. Recency and readiness are applied as ordering and
# score fields; matched as text they only dilute the query. Measured: the
# cross-encoder scores the best paper 0.06 for "recent papers reducing LLM
# inference cost" but 0.85 for "LLM inference cost".
_META_WORDS = re.compile(
    r"\b(?:which|what(?:'s|s)?|are|is|do|does|should|i|me|us|them|they|of|the|a|an|and|or|to|for|in|on|about|"
    r"find|show|list|give|tell|any|some|"
    r"recent|recently|latest|newest|new|current|today|this|week|month|year|(?:19|20)\d{2}|"
    r"papers?|works?|research|articles?|stud(?:y|ies)|techniques?|approaches?|"
    r"production[- ]ready|production|ready|readiness|best|top|good|worth|recommended)\b",
    re.IGNORECASE,
)


def topic_query(text: str) -> str:
    """The topic part of a question, for retrieval and reranking."""
    words = _META_WORDS.sub(" ", text.replace("?", " ").replace(",", " ")).split()
    return " ".join(words) or text


def search_local(queries: list[str], n: int = 6) -> list[list[dict]]:
    """
    Hybrid search over the catalogue for several queries at once.
    Returns one ranked list per query: {"id", "title", "abstract", "relevance", "source"}.
    Queries are reduced to their topic words first (see topic_query).
    Sync — run in a worker thread.
    """
    from ml.embeddings import get_chroma_collection
    collection = get_chroma_collection()
    cat = _catalogue_bm25(collection)
    if not cat["ids"]:
        return [[] for _ in queries]
    queries = [topic_query(q) for q in queries]

    fetch = min(max(n * 3, 15), len(cat["ids"]))
    dense = collection.query(query_embeddings=embed(queries), n_results=fetch, include=["distances"])
    # Same fixed cross-encoder budget as deep chat (cost is linear in pairs)
    rerank_k = max(6, min(n * 2, MAX_RERANK_PAIRS // len(queries)))

    pools = []
    for qi, q in enumerate(queries):
        dense_ids = [pid for pid, d in zip(dense["ids"][qi], dense["distances"][qi]) if d < 0.9]  # cosine sim > 0.1
        bm25_ids  = [cat["ids"][i] for i, _ in cat["bm25"].top_k(q, fetch)]
        fused     = rrf([dense_ids, bm25_ids])
        half      = rerank_k // 2   # each retriever's top half is guaranteed a rerank slot
        pool      = list(dict.fromkeys(dense_ids[:half] + bm25_ids[:half]
                                       + sorted(fused, key=fused.get, reverse=True)))[:rerank_k]
        pools.append((q, pool, set(bm25_ids) - set(dense_ids)))

    pairs, owners = [], []
    for qi, (q, cands, _) in enumerate(pools):
        for pid in cands:
            pairs.append((q, _paper_text(cat["docs"][pid])[:700]))
            owners.append((qi, pid))
    ce = rerank_scores(pairs)

    out: list[list[dict]] = [[] for _ in queries]
    for k, (qi, pid) in enumerate(owners):
        meta = cat["metas"][pid]
        text = _paper_text(cat["docs"][pid])
        out[qi].append({
            "id":        pid,
            "title":     meta.get("title", "Unknown"),
            "abstract":  text[len(meta.get("title", "")) + 2:] if text.startswith(meta.get("title", "")) else text,
            "relevance": ce[k] if ce is not None else 1.0 / (1 + pools[qi][1].index(pid)),
            "source":    "bm25" if pid in pools[qi][2] else "local",
            "published_at": meta.get("published_at", ""),
            "arxiv_url": meta.get("arxiv_url", "") or f"https://arxiv.org/abs/{pid}",
        })
    for lst in out:
        lst.sort(key=lambda p: p["relevance"], reverse=True)
        del lst[n:]
    return out


# ── 2. Structured questions (whitelisted SQL) ─────────────────────────────────

STRUCTURED_ROUTES = ("hidden_gems", "top_scored", "overhyped", "recently_analyzed")


async def structured(route: str, domain: str = "", limit: int = 8) -> list[dict]:
    from ingestion.models import Paper, get_db
    if route not in STRUCTURED_ROUTES:
        return []
    q = select(Paper).where(Paper.is_analyzed == True)  # noqa: E712
    if domain:
        q = q.where(Paper.domain == domain)
    if route == "hidden_gems":
        q = q.where(Paper.overall_score >= GEM_MIN_SCORE, Paper.hype_score <= GEM_MAX_HYPE).order_by(
            Paper.overall_score.desc())
    elif route == "top_scored":
        q = q.where(Paper.overall_score.isnot(None)).order_by(Paper.overall_score.desc())
    elif route == "overhyped":
        q = q.where(Paper.hype_score >= OVERHYPED_MIN_HYPE, Paper.overall_score <= OVERHYPED_MAX_SCORE).order_by(
            (Paper.hype_score - Paper.overall_score).desc())
    elif route == "recently_analyzed":
        q = q.order_by(Paper.ingested_at.desc())
    async with get_db() as db:
        rows = (await db.execute(q.limit(limit))).scalars().all()
    return [{
        "id": p.id, "title": p.title, "abstract": p.abstract or "",
        "relevance": 1.0, "source": f"db:{route}",
        "published_at": p.published_at.isoformat() if p.published_at else "",
        "arxiv_url": p.arxiv_url or f"https://arxiv.org/abs/{p.id}",
    } for p in rows]


async def attach_scores(papers: list[dict]) -> list[dict]:
    """Join current analysis fields from SQLite (the source of truth) onto results."""
    from ingestion.models import Paper, get_db
    ids = [p["id"] for p in papers if p.get("source") != "arxiv_live"]
    rows = {}
    if ids:
        async with get_db() as db:
            for r in (await db.execute(select(Paper).where(Paper.id.in_(ids)))).scalars().all():
                rows[r.id] = r
    for p in papers:
        r = rows.get(p["id"])
        p.update({
            "analyzed":      bool(r and r.is_analyzed),
            "overall_score": r.overall_score if r else None,
            "action":        (r.action if r and r.is_analyzed else "not analyzed"),
            "hype_score":    r.hype_score if r else None,
            "summary":       (r.summary or "") if r else "",
            "stack_fit":     (r.stack_fit or "") if r else "",
            "domain":        (r.domain or "") if r else "",
            "github_url":    (r.github_url or "") if r else "",
        })
        p["hidden_gem"] = is_hidden_gem(p["overall_score"], p["hype_score"])
    return papers


# ── 3. Live ArXiv ─────────────────────────────────────────────────────────────

def arxiv_query(keywords: list[str], op: str = "AND") -> str:
    """Planner keywords → ArXiv search syntax: key phrases joined with AND
    (precise) or OR (fallback), restricted to ML categories."""
    phrases = [re.sub(r'["()]', "", k).strip() for k in keywords if k and k.strip()][:3]
    if not phrases:
        return ""
    terms = f" {op} ".join(f'all:"{p}"' if " " in p else f"all:{p}" for p in phrases)
    return f"({terms}) AND {ARXIV_CATS}"


# ArXiv API terms: at most one request every 3 seconds. A refusal (403/429/503)
# pauses live search for a while instead of retrying, and instead of making
# every question wait for another refusal (measured: 3 s per question while blocked).
ARXIV_MIN_INTERVAL_S = 3.0
ARXIV_COOLDOWN_S     = 600
_arxiv = {"last": 0.0, "paused_until": 0.0, "lock": None}


def arxiv_available() -> bool:
    return time.monotonic() >= _arxiv["paused_until"]


async def _arxiv_fetch(query: str, recent: bool, n: int, timeout: float) -> Optional[ET.Element]:
    if not arxiv_available():
        return None
    if _arxiv["lock"] is None:
        _arxiv["lock"] = asyncio.Lock()
    params = {"search_query": query, "max_results": n,
              "sortBy": "submittedDate" if recent else "relevance", "sortOrder": "descending"}
    t_start = time.monotonic()
    async with _arxiv["lock"]:   # one request at a time, spaced per the API terms
        wait = _arxiv["last"] + ARXIV_MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            if (time.monotonic() - t_start) + wait > timeout - 1.0:
                return None           # not enough time left for a polite request
            await asyncio.sleep(wait)
        _arxiv["last"] = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(ARXIV_API, params=params,
                                        headers={"User-Agent": "Paper2Signal/4.0 (research assistant)"})
        except Exception as e:
            logger.warning(f"[ArXiv] live search failed: {type(e).__name__}: {e}")
            return None
    if resp.status_code in (403, 429, 503):
        _arxiv["paused_until"] = time.monotonic() + ARXIV_COOLDOWN_S
        logger.warning(f"[ArXiv] HTTP {resp.status_code}: live search paused for {ARXIV_COOLDOWN_S // 60} min")
        return None
    if resp.status_code != 200:
        logger.warning(f"[ArXiv] HTTP {resp.status_code}")
        return None
    try:
        return ET.fromstring(resp.text)
    except ET.ParseError as e:
        logger.warning(f"[ArXiv] bad response: {e}")
        return None


async def search_arxiv(keywords: list[str], recent: bool, n: int = 6) -> list[dict]:
    """
    Live ArXiv search. All key phrases must match first (precise); if that
    returns nothing and time remains, retry with any phrase matching (broad).
    Returns [] on timeout / error — never blocks the answer.
    """
    query = arxiv_query(keywords, "AND")
    if not query:
        return []
    t0 = time.perf_counter()
    root = await _arxiv_fetch(query, recent, n, settings.RAG_ARXIV_TIMEOUT_S)
    if (root is not None and not root.findall("a:entry", _ATOM) and len(keywords) > 1):
        remaining = settings.RAG_ARXIV_TIMEOUT_S - (time.perf_counter() - t0)
        if remaining > 1.5:
            query = arxiv_query(keywords, "OR")
            root = await _arxiv_fetch(query, recent, n, remaining)
    if root is None:
        return []

    papers = []
    for entry in root.findall("a:entry", _ATOM):
        raw_id = (entry.findtext("a:id", "", _ATOM) or "").rsplit("/abs/", 1)[-1]
        pid = re.sub(r"v\d+$", "", raw_id)
        if not pid:
            continue
        papers.append({
            "id":           pid,
            "title":        " ".join((entry.findtext("a:title", "", _ATOM) or "").split()),
            "abstract":     " ".join((entry.findtext("a:summary", "", _ATOM) or "").split()),
            "relevance":    0.0,
            "source":       "arxiv_live",
            "published_at": entry.findtext("a:published", "", _ATOM) or "",
            "arxiv_url":    f"https://arxiv.org/abs/{pid}",
        })
    logger.info(f"[ArXiv] {len(papers)} live results for {query[:80]}")
    return papers


def rerank_papers(query: str, papers: list[dict]) -> list[dict]:
    """Score papers from any source against the question with the same cross-encoder,
    so live ArXiv results and local results are directly comparable."""
    query = topic_query(query)
    scores = rerank_scores([(query, f"{p['title']}. {p['abstract'][:800]}") for p in papers])
    if scores is not None:
        for p, s in zip(papers, scores):
            p["relevance"] = s
    return papers

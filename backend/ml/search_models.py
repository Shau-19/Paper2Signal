"""
Paper2Signal — shared search models and BM25

One process-wide copy of each model, used by ingestion, global chat and deep chat:

  * bi-encoder  (all-MiniLM-L6-v2)       → dense retrieval (ChromaDB HNSW index)
  * cross-encoder (ms-marco-MiniLM-L-6-v2) → reranking a small candidate pool
  * Okapi BM25                            → exact-term retrieval (names, acronyms,
                                             hyperparameters) that embeddings blur

Previously embeddings.py, rag.py and pdf_indexer.py each loaded their own copy
of MiniLM (3x memory, 3x cold start). The embedding vectors are identical to the
old ones (same model; MiniLM's pipeline ends in a Normalize layer), so existing
ChromaDB indexes stay valid.
"""

import logging
import math
import os
import re
import threading
from collections import defaultdict
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# Reranker: MiniLM-L-4 rather than L-6. Measured on this project's real candidate
# pools (8 deep-chat questions, 24 candidates each, laptop CPU): L-4 is ~1.5x
# faster per pair (62 vs 93 ms) and agrees with L-6 on 91% of the top-8.
# L-2 was 3x faster but agreement fell to 81%. Configurable via RERANK_MODEL.
CROSS_ENCODER_MODEL = settings.RERANK_MODEL

_encoder = None
_cross_encoder = None
_lock = threading.Lock()


def get_encoder():
    """Shared SentenceTransformer bi-encoder (lazy, thread-safe)."""
    global _encoder
    if _encoder is None:
        with _lock:
            if _encoder is None:
                os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
                from sentence_transformers import SentenceTransformer
                logger.info(f"[Models] Loading bi-encoder {settings.EMBEDDING_MODEL}")
                _encoder = SentenceTransformer(settings.EMBEDDING_MODEL, device="cpu")
    return _encoder


def get_cross_encoder():
    """Shared cross-encoder reranker, or None if it cannot be loaded."""
    global _cross_encoder
    if _cross_encoder is None:
        with _lock:
            if _cross_encoder is None:
                try:
                    from sentence_transformers import CrossEncoder
                    logger.info(f"[Models] Loading cross-encoder {CROSS_ENCODER_MODEL}")
                    _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512, device="cpu")
                except Exception as e:
                    logger.warning(f"[Models] Cross-encoder unavailable: {e}")
                    _cross_encoder = "unavailable"
    return None if _cross_encoder == "unavailable" else _cross_encoder


def embed(texts: list[str]) -> list[list[float]]:
    """Batch-embed texts with the shared bi-encoder."""
    return get_encoder().encode(list(texts), show_progress_bar=False).tolist()


def rerank_scores(pairs: list[tuple[str, str]]) -> Optional[list[float]]:
    """
    Cross-encoder relevance for (query, passage) pairs, mapped to [0, 1].
    One batched forward pass for every pair, so reranking several
    sub-queries costs one call, not one per sub-query.
    Returns None when the cross-encoder is unavailable.
    """
    if not pairs:
        return []
    ce = get_cross_encoder()
    if ce is None:
        return None
    raw = [float(s) for s in ce.predict([list(p) for p in pairs], show_progress_bar=False)]
    # Depending on the sentence-transformers version, predict() returns raw
    # logits or sigmoid probabilities. Normalise to probabilities so a single
    # threshold (0.5 = "the model thinks this is relevant") means the same thing.
    if any(s < 0.0 or s > 1.0 for s in raw):
        raw = [1.0 / (1.0 + math.exp(-s)) for s in raw]
    return raw


def warmup():
    """Load both models and run one tiny inference so the first user request isn't slow."""
    try:
        embed(["warmup"])
        rerank_scores([("warmup", "warmup")])
        logger.info("[Models] Warm")
    except Exception as e:
        logger.warning(f"[Models] Warmup failed: {e}")


# ── Shared ChromaDB client ────────────────────────────────────────────────────

_chroma_client = None


def chroma_client():
    """One PersistentClient for the process. Chroma requires identical settings
    for every client on the same path, so all modules share this one.
    Anonymized telemetry is off: the app shouldn't phone home, and chromadb
    0.5.x's telemetry call crashes against newer posthog releases (log noise
    'capture() takes 1 positional argument but 3 were given')."""
    global _chroma_client
    if _chroma_client is None:
        with _lock:
            if _chroma_client is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
                _chroma_client = chromadb.PersistentClient(
                    path=settings.CHROMA_PATH,
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
    return _chroma_client


# ── ChromaDB embedding function backed by the shared encoder ─────────────────

def chroma_embedding_function():
    """ChromaDB EmbeddingFunction that reuses the shared bi-encoder."""
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

    class _SharedEF(EmbeddingFunction[Documents]):
        def __call__(self, input: Documents) -> Embeddings:
            return embed(list(input))

    return _SharedEF()


# ── Okapi BM25 ────────────────────────────────────────────────────────────────

def _combining_marks() -> str:
    """Regex class ranges for every combining mark (Unicode category M) in the
    Basic Multilingual Plane, which covers Devanagari, Bengali, Tamil, Arabic and
    every other script in common use. Built once at import (~15 ms)."""
    import unicodedata
    ranges, start = [], None
    for cp in range(0x10001):
        is_mark = cp <= 0xFFFF and unicodedata.category(chr(cp))[0] == "M"
        if is_mark and start is None:
            start = cp
        elif not is_mark and start is not None:
            ranges.append(f"{chr(start)}-{chr(cp - 1)}")
            start = None
    return "".join(ranges)


# A token is a run of letters, digits, combining marks, "_" or "-" (2+ chars).
# The old pattern [a-zA-Z0-9_-] gave zero tokens for Hindi or Urdu text and cut
# "Schrödinger" in two. Plain \w is not enough either: Indic vowel signs and
# viramas are combining marks, not letters, so \w split "मॉडल" into fragments.
_TOKEN_RE = re.compile(r"[\w\-" + _combining_marks() + r"]{2,}")
_STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been
being this that these those it its we our you your they their he she his her them
what which who whom how why when where does do did can could should would will
about into than then there here not no yes all any some such only also more most
""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """
    Okapi BM25 (k1=1.5, b=0.75) with an inverted index, so scoring a query
    touches only the documents that contain its terms.
    """

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(corpus)
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # term -> [(doc, tf)]

        for i, doc in enumerate(corpus):
            toks = tokenize(doc)
            self.doc_len.append(len(toks))
            tf: dict[str, int] = defaultdict(int)
            for t in toks:
                tf[t] += 1
            for t, c in tf.items():
                self.postings[t].append((i, c))

        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.idf = {
            t: math.log((self.N - len(p) + 0.5) / (len(p) + 0.5) + 1.0)
            for t, p in self.postings.items()
        }

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in self.postings[t]:
                norm = 1 - self.b + self.b * self.doc_len[i] / (self.avgdl or 1.0)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


def rrf(rankings: list[list[str]], k: int = 60, weights: Optional[list[float]] = None) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(d) = Σ w_i / (k + rank_i(d)). Rank-based, so
    dense distances and BM25 scores never need to be on the same scale."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = defaultdict(float)
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] += w / (k + rank + 1)
    return scores

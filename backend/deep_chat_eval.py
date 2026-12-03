"""
Paper2Signal — Deep Paper Chat Eval (the real RAG engine)

Global chat (/chat) is a lightweight discovery/recommendation layer —
title+abstract search, "suggest me papers on X." Deep paper chat
(/papers/{id}/chat/deep) is the actual product: once a user picks a
paper, they read it inside the platform and interrogate it directly,
backed by the full hybrid retrieval stack — BM25 + dense + Reciprocal
Rank Fusion + cross-encoder reranking + intent-aware query decomposition
+ section-ordered context assembly. This is the engine worth evaluating.

Tests every intent category deep_paper_chat() routes on, since each one
exercises different retrieval behavior:
  - formula/math   → precision-tight chunk counts (6/15), LaTeX-heavy
  - implement      → largest window (20 chunks), multi-query decomposition
  - results        → exact-number retrieval
  - compare        → cross-section synthesis
  - explain/discuss → synthesis across sections (keyword grounding note)

For each query, reports:
  - mode: "deep" (used real PDF chunks) vs "abstract" (fell back — bad)
  - n_sources: how many distinct citations came back
  - latency
  - a grounding proxy: do cited page/section markers actually appear
    inline in the answer text ([[page:N]] / [[section:Name]])

Run: python deep_chat_eval.py <paper_id>
Requires: that paper already PDF-indexed (POST /papers/{id}/index first),
backend server on :8000.
"""

import asyncio
import logging
import re
import sys
import time

import httpx
import numpy as np

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(message)s")

BASE = "http://localhost:8000"


def section(title):
    print(f"\n{'═'*70}")
    print(f"  {title}")
    print(f"{'═'*70}")


def ok(msg):   print(f"  OK   {msg}")
def warn(msg): print(f"  WARN {msg}")
def fail(msg): print(f"  FAIL {msg}")
def info(msg): print(f"  INFO {msg}")


# One query per intent category deep_paper_chat() actually routes on
# (see agents/rag.py detect_intent / n_chunks table)
INTENT_QUERIES = [
    ("explain",   "What problem does this paper address and why does it matter?"),
    ("results",   "What are the main experimental results reported in this paper?"),
    ("compare",   "How does this approach compare to prior audio-visual models?"),
    ("implement", "How would I implement the core architecture described in this paper?"),
    ("math",      "What is the mathematical formulation of the model described?"),
    ("short",     "Who are the authors of this paper?"),
    ("discuss",   "What are the broader implications of this work for the field?"),
]

CITATION_RE = re.compile(r'\[\[(page|section):([^\]]+)\]\]')


async def eval_deep_chat(paper_id: str):
    section(f"Deep Paper Chat Eval — paper {paper_id}")
    print("  Testing the full hybrid retrieval stack (BM25 + dense + RRF +")
    print("  cross-encoder rerank + intent-aware decomposition) across every")
    print("  intent category the router dispatches on.\n")

    async with httpx.AsyncClient(timeout=5.0) as client:
        h = (await client.get(f"{BASE}/health")).json()
        info(f"Backend: {h['papers_count']} papers, "
             f"{h['deep_indexed_count']} PDF-indexed")

    results = []
    async with httpx.AsyncClient(timeout=90.0) as client:
        for expected_intent, query in INTENT_QUERIES:
            t0 = time.time()
            try:
                r = await client.post(
                    f"{BASE}/papers/{paper_id}/chat/deep",
                    json={"message": query},
                )
                elapsed = time.time() - t0
                data = r.json()
            except Exception as e:
                elapsed = time.time() - t0
                fail(f"'{query[:40]}' — request failed after {elapsed:.1f}s: {e}")
                results.append({
                    "query": query, "expected_intent": expected_intent,
                    "detected_intent": None, "mode": "error",
                    "n_sources": 0, "elapsed": elapsed, "inline_citations": 0,
                })
                continue

            mode            = data.get("mode", "unknown")
            detected_intent = data.get("intent", "unknown")
            n_sources       = data.get("n_sources", 0)
            answer          = data.get("answer", "")
            inline_cites    = len(CITATION_RE.findall(answer))

            intent_match = "✓" if detected_intent == expected_intent else "≠"
            mode_status  = "OK  " if mode == "deep" else "WARN"

            print(f"  {mode_status} [{elapsed:5.1f}s] intent={detected_intent:<10} "
                  f"(expect {expected_intent}{intent_match}) mode={mode:<8} "
                  f"sources={n_sources:<3} inline_cites={inline_cites}")
            print(f"         '{query[:60]}'")

            results.append({
                "query": query, "expected_intent": expected_intent,
                "detected_intent": detected_intent, "mode": mode,
                "n_sources": n_sources, "elapsed": elapsed,
                "inline_citations": inline_cites,
            })

    # ── Summary ────────────────────────────────────────────────────────
    section("SUMMARY")

    n = len(results)
    deep_mode_count   = sum(1 for r in results if r["mode"] == "deep")
    intent_match_count = sum(1 for r in results if r["detected_intent"] == r["expected_intent"])
    avg_latency       = np.mean([r["elapsed"] for r in results])
    avg_sources       = np.mean([r["n_sources"] for r in results])
    zero_source_count = sum(1 for r in results if r["n_sources"] == 0)

    print(f"\n  Queries tested:              {n}")
    print(f"  Used real PDF chunks (deep): {deep_mode_count}/{n} "
          f"({'PASS' if deep_mode_count == n else 'WARN — some fell back to abstract'})")
    print(f"  Intent routing accuracy:     {intent_match_count}/{n}")
    print(f"  Avg latency:                 {avg_latency:.1f}s")
    print(f"  Avg citations per answer:    {avg_sources:.1f}")
    print(f"  Queries with zero citations: {zero_source_count}/{n} "
          f"({'PASS' if zero_source_count == 0 else 'FAIL — ungrounded answer(s)'})")

    if deep_mode_count < n:
        warn(f"{n - deep_mode_count} quer(y/ies) fell back to abstract-only mode — "
             f"PDF retrieval may have failed or returned nothing for that query.")
    if zero_source_count > 0:
        fail(f"{zero_source_count} answer(s) had zero citations — likely ungrounded, "
             f"not using retrieved context.")
    if deep_mode_count == n and zero_source_count == 0:
        ok(f"All {n} queries used real PDF retrieval and returned citations — "
           f"the hybrid retrieval stack is functioning end-to-end across every "
           f"intent category.")

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python deep_chat_eval.py <paper_id>")
        sys.exit(1)
    asyncio.run(eval_deep_chat(sys.argv[1]))

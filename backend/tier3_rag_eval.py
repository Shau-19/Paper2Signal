"""
Paper2Signal — Tier 3 RAG Eval, standalone (no Tier 1/2 re-run needed)

Same logic as eval_suite.py's Tier 3, extracted so you can re-run just the
RAG precision/faithfulness checks without waiting through the ~40min
Tier 2 live-scoring batch again.

Run: python tier3_rag_eval.py
Requires: backend server on :8000 (main.py). Sentinel not needed for this tier.
"""

import asyncio
import logging
import sys

import httpx
import numpy as np

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(message)s")

BASE = "http://localhost:8000"


def section(title):
    print(f"\n{'═'*64}")
    print(f"  {title}")
    print(f"{'═'*64}")


def ok(msg):   print(f"  OK   {msg}")
def warn(msg): print(f"  WARN {msg}")
def info(msg): print(f"  INFO {msg}")


RAG_EVAL_SET = [
    {
        "query": "How to reduce LLM inference memory?",
        "relevance_keywords": ["memory", "quantiz", "efficient", "compress", "attention"],
    },
    {
        "query": "Autonomous driving perception methods",
        "relevance_keywords": ["driving", "perception", "detection", "sensor", "vehicle"],
    },
    {
        "query": "Knowledge distillation techniques",
        "relevance_keywords": ["distill", "student", "teacher", "compress", "knowledge"],
    },
    {
        "query": "Diffusion model image generation",
        "relevance_keywords": ["diffusion", "image", "generation", "noise", "denois"],
    },
    {
        "query": "Reinforcement learning from human feedback",
        "relevance_keywords": ["rlhf", "reward", "human", "feedback", "alignment", "preference"],
    },
]


async def eval_rag_precision_recall():
    section("TIER 3a: RAG — Context Precision (GPT-4o-mini default routing)")
    print("  A retriever can score well on precision while failing recall, or vice")
    print("  versa — reporting one blended number hides which failure mode you have.\n")

    precisions = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        for item in RAG_EVAL_SET:
            r = await client.get(f"{BASE}/search", params={"q": item["query"], "limit": 5})
            results = r.json()
            if not results:
                warn(f"No results for: '{item['query']}'")
                continue

            relevant = 0
            for res in results[:5]:
                text = (res["metadata"].get("title", "") + " " +
                        res["metadata"].get("summary", "")).lower()
                if any(k in text for k in item["relevance_keywords"]):
                    relevant += 1

            precision = relevant / min(5, len(results))
            precisions.append(precision)
            status = "OK  " if precision >= 0.4 else "WARN"
            print(f"  {status} Context Precision@5={precision:.2f} | '{item['query'][:45]}'")

    mean_precision = float(np.mean(precisions)) if precisions else 0.0

    print(f"\n  {'─'*50}")
    print(f"  Mean Context Precision@5: {mean_precision:.2f}")
    print(f"  (Context Recall requires a labeled 'correct source' per query —")
    print(f"   not computed here; would need a curated query→paper_id eval set.)")

    return {"mean_context_precision_at_5": mean_precision, "n_queries": len(precisions)}


async def eval_rag_faithfulness():
    section("TIER 3b: RAG — Faithfulness (answer grounded in retrieved context)")
    print("  Does the generated answer only state what the context actually supports?\n")

    test_queries = [
        "What papers reduce transformer memory usage?",
        "What is knowledge distillation?",
    ]

    faithfulness_scores = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        for q in test_queries:
            t0 = __import__("time").time()
            info(f"Sending: '{q[:50]}' ...")
            r = await client.post(f"{BASE}/chat", json={"message": q})
            elapsed = __import__("time").time() - t0
            info(f"  responded in {elapsed:.1f}s")
            data = r.json()
            answer = data.get("answer", "")
            citations = data.get("citations", [])
            model_used = data.get("model", "unknown")

            grounded = 0
            for c in citations[:3]:
                title_words = set(c.get("title", "").lower().split()[:4])
                if any(w in answer.lower() for w in title_words if len(w) > 4):
                    grounded += 1
            score = grounded / max(len(citations[:3]), 1)
            faithfulness_scores.append(score)
            print(f"  Query: '{q[:50]}' | model={model_used} | cited={len(citations)} | "
                  f"title-overlap proxy={score:.2f}")

    mean_faith = float(np.mean(faithfulness_scores)) if faithfulness_scores else 0.0
    print(f"\n  Mean faithfulness proxy: {mean_faith:.2f}")
    warn("This is a keyword-overlap PROXY for faithfulness, not a full LLM-judge "
         "score.")

    return {"mean_faithfulness_proxy": mean_faith}


async def main():
    print("\n" + "=" * 64)
    print("  Paper2Signal — Tier 3 RAG Eval (standalone)")
    print("=" * 64)

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            h = (await client.get(f"{BASE}/health")).json()
            info(f"Backend: {h['papers_count']} papers, {h['analyzed_count']} analyzed")
    except Exception:
        print("\n  Backend not running. Start with: python main.py")
        sys.exit(1)

    tier3a = await eval_rag_precision_recall()
    tier3b = await eval_rag_faithfulness()

    section("TIER 3 SUMMARY")
    print(f"\n  - RAG Context Precision@5: {tier3a['mean_context_precision_at_5']:.2f} "
          f"across {tier3a['n_queries']} queries")
    print(f"  - RAG faithfulness (proxy): {tier3b['mean_faithfulness_proxy']:.2f}")


if __name__ == "__main__":
    asyncio.run(main())

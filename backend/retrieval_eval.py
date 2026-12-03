"""
Paper2Signal — retrieval eval on hand-labelled relevance (catalogue search)

Compares the two catalogue retrievers on the same questions and the same
human labels:
  dense  : GET /search — MiniLM bi-encoder over ChromaDB (the old path, and
           what the earlier keyword-judged Precision@5 measured)
  hybrid : ml.paper_search.search_local — topic query, dense + BM25, RRF pool,
           cross-encoder rerank (the retrieval layer used by the chat)
The chat planner is not involved: one question in, one ranked list out.

Method (pooled relevance judgement, as in TREC):
  1. `pool`  runs every question through both retrievers, keeps each top 5,
             and writes the union to eval_data/retrieval_labels.csv in a
             shuffled order with no system names, so labelling is blind.
  2. A person fills the `relevant` column: 1 if the paper belongs in the
     top 5 for that question, 0 if not.
  3. `score` reports P@5, MRR@5 and nDCG@5 per system, and per-question
             wins and losses.

Run (from backend/):
  python retrieval_eval.py pool
  python retrieval_eval.py score
Set CHROMA_PATH to evaluate against a copy of the index.
"""

import asyncio
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, ".")

K = 5
DATA = Path(__file__).parent / "eval_data"
LABELS = DATA / "retrieval_labels.csv"
RUNS = DATA / "retrieval_runs.json"

# Three kinds of question, because each retriever fails differently:
# paraphrases (dense should be fine), exact names (dense blurs them),
# and chat-style questions with constraint words ("recent", "best").
QUERIES = [
    # topic, paraphrased: few words shared with the titles
    ("t01", "topic", "reducing KV cache memory during LLM inference"),
    ("t02", "topic", "making attention faster on GPUs"),
    ("t03", "topic", "compressing language model weights to a few bits"),
    ("t04", "topic", "fine-tuning large models by training only a few parameters"),
    ("t05", "topic", "aligning language models with human preferences"),
    ("t06", "topic", "detecting hallucinations in vision-language models"),
    ("t07", "topic", "long-term memory for personalised AI agents"),
    ("t08", "topic", "speeding up token generation in language models"),
    # exact names and acronyms
    ("e01", "exact", "QLoRA"),
    ("e02", "exact", "FlashAttention IO-awareness"),
    ("e03", "exact", "GPTQ post-training quantization"),
    ("e04", "exact", "Mamba selective state spaces"),
    ("e05", "exact", "ReAct reasoning and acting"),
    ("e06", "exact", "KTO prospect theory"),
    # chat-style questions with constraint words
    ("q01", "question", "Which recent papers reduce LLM inference cost?"),
    ("q02", "question", "What are the best papers on multi-agent LLM frameworks?"),
    ("q03", "question", "Any production-ready work on document parsing and OCR?"),
    ("q04", "question", "Show me new research on time-series forecasting"),
    ("q05", "question", "What should I read on retrieval-augmented generation?"),
    ("q06", "question", "latest papers on video generation with diffusion models"),
]


def run_dense(q: str) -> list[str]:
    from ml.embeddings import search_similar
    return [r["id"] for r in asyncio.run(search_similar(q, n_results=K))]


def run_hybrid(q: str) -> list[str]:
    from ml.paper_search import search_local
    return [p["id"] for p in search_local([q], n=K)[0]]


def pool():
    from ml.embeddings import get_chroma_collection
    col = get_chroma_collection()
    got = col.get(include=["metadatas", "documents"])
    meta = {i: (m.get("title", ""), d) for i, m, d in zip(got["ids"], got["metadatas"], got["documents"])}

    runs = {}
    for qid, kind, q in QUERIES:
        runs[qid] = {"query": q, "kind": kind, "dense": run_dense(q), "hybrid": run_hybrid(q)}
        print(f"{qid}  dense={runs[qid]['dense']}  hybrid={runs[qid]['hybrid']}")

    # Keep labels already filled in, so re-pooling never loses work
    old = {}
    if LABELS.exists():
        with LABELS.open(encoding="utf-8-sig") as f:
            old = {(r["qid"], r["paper_id"]): r["relevant"] for r in csv.DictReader(f)}

    DATA.mkdir(exist_ok=True)
    RUNS.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    rows = 0
    with LABELS.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["qid", "query", "paper_id", "title", "abstract_start", "relevant"])
        for qid, r in runs.items():
            ids = list(dict.fromkeys(r["dense"] + r["hybrid"]))
            random.Random(qid).shuffle(ids)          # blind: order says nothing about the system
            for pid in ids:
                title, doc = meta.get(pid, ("", ""))
                abstract = doc.split(". ", 2)[-1][:300]
                w.writerow([qid, r["query"], pid, title, abstract, old.get((qid, pid), "")])
                rows += 1
    print(f"\nWrote {rows} rows to {LABELS}. Fill `relevant` with 1 or 0, then run: python retrieval_eval.py score")


def _metrics(ranked: list[str], rel: dict[str, int]) -> tuple[float, float, float]:
    gains = [rel.get(pid, 0) for pid in ranked[:K]]
    p = sum(gains) / K
    mrr = next((1 / (i + 1) for i, g in enumerate(gains) if g), 0.0)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    n_rel = sum(rel.values())   # relevant papers known for this question (pooled)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(n_rel, K)))
    return p, mrr, (dcg / idcg if idcg else 0.0)


def score():
    runs = json.loads(RUNS.read_text(encoding="utf-8"))
    rel: dict[str, dict[str, int]] = {}
    missing = 0
    with LABELS.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = r["relevant"].strip()
            if v not in ("0", "1"):
                missing += 1
                continue
            rel.setdefault(r["qid"], {})[r["paper_id"]] = int(v)
    if missing:
        print(f"{missing} rows have no label yet; they count as not relevant.\n")

    per = {}
    for qid, r in runs.items():
        per[qid] = {s: _metrics(r[s], rel.get(qid, {})) for s in ("dense", "hybrid")}

    def mean(sys_, i, kind=None):
        vals = [per[q][sys_][i] for q in per if kind is None or runs[q]["kind"] == kind]
        return sum(vals) / len(vals) if vals else 0.0

    print(f"{'':10}{'P@5':>16}{'MRR@5':>16}{'nDCG@5':>16}     (dense → hybrid)")
    for kind in ("topic", "exact", "question", None):
        name = kind or "ALL"
        n = sum(1 for q in runs if kind is None or runs[q]["kind"] == kind)
        cells = "".join(f"{mean('dense', i, kind):>8.2f} → {mean('hybrid', i, kind):.2f}" for i in range(3))
        print(f"{name + f' ({n})':10}{cells}")

    wins = sum(1 for q in per if per[q]["hybrid"][0] > per[q]["dense"][0])
    losses = [q for q in per if per[q]["hybrid"][0] < per[q]["dense"][0]]
    print(f"\nP@5 per question: hybrid better on {wins}, worse on {len(losses)}, tied on {len(per) - wins - len(losses)}")
    for q in losses:
        print(f"  worse: {q} '{runs[q]['query']}'  {per[q]['dense'][0]:.2f} → {per[q]['hybrid'][0]:.2f}")


if __name__ == "__main__":
    {"pool": pool, "score": score}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()

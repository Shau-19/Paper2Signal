"""
Paper2Signal — Chunk Quality Inspection

Directly inspects real chunks stored in ChromaDB for an indexed paper, to
verify the chunking design actually works as documented, not just as
designed on paper:

  1. Context leakage check — does raw_text (sent to the LLM) contain
     labeled artifacts like "[Section | Page N | MATH]"? It shouldn't;
     that's the entire point of the clean/labeled split.
  2. Chunk length distribution — are chunks a sane size, or mostly
     tiny fragments / huge walls of text?
  3. Boundary quality — a cheap heuristic: does the chunk start/end
     mid-sentence (lowercase start, no terminal punctuation)? Some of
     this is expected at hard page/section boundaries, but a high rate
     signals the chunker is cutting carelessly.
  4. Overlap check — raw_text_ctx should be >= raw_text in length
     (it includes a prefix for continuity); verify that holds.
  5. Section/page metadata sanity — no missing page/section on chunks.

Run: python chunk_quality_check.py <paper_id>
Requires: that paper already PDF-indexed (POST /papers/{id}/index first).
"""

import sys
import re
import numpy as np

sys.path.insert(0, ".")

from config.settings import settings
from ml.pdf_indexer import get_pdf_collection


def section(title):
    print(f"\n{'═'*64}")
    print(f"  {title}")
    print(f"{'═'*64}")


def ok(msg):   print(f"  OK   {msg}")
def warn(msg): print(f"  WARN {msg}")
def fail(msg): print(f"  FAIL {msg}")
def info(msg): print(f"  INFO {msg}")


LABEL_ARTIFACT_RE = re.compile(r'\[(Section|Page|MATH|Figure|Table)[\s\|:]', re.IGNORECASE)


def check_chunk_quality(paper_id: str):
    section(f"Chunk Quality Inspection — {paper_id}")

    collection = get_pdf_collection()
    result = collection.get(
        where={"paper_id": paper_id},
        limit=10000,
        include=["documents", "metadatas"],
    )

    ids   = result.get("ids", [])
    docs  = result.get("documents", [])        # labeled text (used for embedding)
    metas = result.get("metadatas", [])

    n = len(ids)
    if n == 0:
        fail(f"No chunks found for paper_id={paper_id}. Index it first: "
             f"POST /papers/{paper_id}/index")
        return

    info(f"Total chunks: {n}")

    # ── 1. Context leakage check ─────────────────────────────────────
    section("1. Context Leakage Check")
    print("  The 'raw_text' field (sent to the LLM as context) should contain")
    print("  ZERO labeled artifacts — those belong only in 'documents' (embedding text).\n")

    leaked = 0
    leaked_examples = []
    for meta in metas:
        raw_text = meta.get("raw_text", "")
        if LABEL_ARTIFACT_RE.search(raw_text):
            leaked += 1
            if len(leaked_examples) < 3:
                leaked_examples.append(raw_text[:120])

    if leaked == 0:
        ok(f"No leaked artifacts in raw_text across {n} chunks — "
           f"labeled/clean split is working correctly.")
    else:
        fail(f"{leaked}/{n} chunks have leaked artifacts in raw_text "
             f"(the text sent to the LLM). Examples:")
        for ex in leaked_examples:
            print(f"      '{ex}...'")

    # Sanity: confirm the embedding text (documents) DOES have labels —
    # if it doesn't, the labeled/clean split might not be applied at all.
    labeled_count = sum(1 for d in docs if LABEL_ARTIFACT_RE.search(d or ""))
    if labeled_count > 0:
        ok(f"{labeled_count}/{n} embedding-text chunks DO contain structural "
           f"labels (expected — that's what boosts retrieval).")
    else:
        warn(f"0/{n} embedding-text chunks contain structural labels — "
             f"the labeled/clean split may not be applied as designed.")

    # ── 2. Chunk length distribution ─────────────────────────────────
    section("2. Chunk Length Distribution (raw_text, chars)")

    lengths = [len(m.get("raw_text", "")) for m in metas]
    info(f"Mean:   {np.mean(lengths):.0f} chars")
    info(f"Median: {np.median(lengths):.0f} chars")
    info(f"Min:    {min(lengths)} chars")
    info(f"Max:    {max(lengths)} chars")
    info(f"StdDev: {np.std(lengths):.0f} chars")

    tiny  = sum(1 for l in lengths if l < 50)
    huge  = sum(1 for l in lengths if l > 1000)
    print(f"  Tiny fragments (<50 chars):  {tiny} ({tiny/n*100:.1f}%)")
    print(f"  Oversized (>1000 chars):     {huge} ({huge/n*100:.1f}%)")

    if tiny / n > 0.15:
        warn(f"{tiny/n*100:.0f}% of chunks are tiny fragments (<50 chars) — "
             f"may indicate noise filtering isn't catching enough, or "
             f"over-aggressive splitting.")
    else:
        ok(f"Tiny-fragment rate is low ({tiny/n*100:.1f}%).")

    # ── 3. Boundary quality (cheap heuristic) ────────────────────────
    section("3. Boundary Quality (heuristic)")
    print("  Flags chunks that start mid-sentence (lowercase, no capital/number)")
    print("  or end without terminal punctuation. Some are EXPECTED at hard")
    print("  page/section cuts — this is a signal, not a hard pass/fail.\n")

    mid_sentence_start = 0
    no_terminal_end = 0
    for m in metas:
        text = m.get("raw_text", "").strip()
        if not text:
            continue
        if text[0].islower():
            mid_sentence_start += 1
        if text[-1] not in ".!?:\"')]}":
            no_terminal_end += 1

    print(f"  Starts mid-sentence (lowercase first char): {mid_sentence_start} "
          f"({mid_sentence_start/n*100:.1f}%)")
    print(f"  Ends without terminal punctuation:          {no_terminal_end} "
          f"({no_terminal_end/n*100:.1f}%)")

    if mid_sentence_start / n > 0.3:
        warn(f"{mid_sentence_start/n*100:.0f}% of chunks start mid-sentence — "
             f"higher than expected even accounting for hard section boundaries.")
    else:
        ok(f"Mid-sentence start rate ({mid_sentence_start/n*100:.1f}%) is within "
           f"a reasonable range for section/page-boundary chunking.")

    # ── 4. Overlap check ──────────────────────────────────────────────
    section("4. Overlap Context Check")
    print("  raw_text_ctx (with overlap prefix) should be >= raw_text in length.\n")

    overlap_ok = 0
    overlap_bad = 0
    for m in metas:
        raw = m.get("raw_text", "")
        ctx = m.get("raw_text_ctx", "")
        if len(ctx) >= len(raw):
            overlap_ok += 1
        else:
            overlap_bad += 1

    if overlap_bad == 0:
        ok(f"All {n} chunks have raw_text_ctx >= raw_text length — overlap is applied.")
    else:
        warn(f"{overlap_bad}/{n} chunks have raw_text_ctx SHORTER than raw_text — "
             f"unexpected, overlap prefix may not be applied for these.")

    # ── 5. Metadata sanity ────────────────────────────────────────────
    section("5. Metadata Sanity")

    missing_section = sum(1 for m in metas if not m.get("section"))
    missing_page    = sum(1 for m in metas if m.get("page") is None)
    with_math       = sum(1 for m in metas if m.get("has_math"))
    with_caption    = sum(1 for m in metas if m.get("is_caption"))

    info(f"Chunks missing section label: {missing_section}")
    info(f"Chunks missing page number:   {missing_page}")
    info(f"Chunks flagged has_math:      {with_math}")
    info(f"Chunks flagged is_caption:    {with_caption}")

    if missing_section > 0 or missing_page > 0:
        warn("Some chunks are missing section/page metadata — citations "
             "for those chunks will be incomplete.")
    else:
        ok("All chunks have section + page metadata — citations will be complete.")

    # ── Summary ────────────────────────────────────────────────────────
    section("SUMMARY")
    print(f"\n  Paper: {paper_id} | {n} chunks inspected")
    print(f"  Context leakage:      {'PASS' if leaked == 0 else f'FAIL ({leaked} leaked)'}")
    print(f"  Chunk size sanity:    {'PASS' if tiny/n <= 0.15 else 'WARN'}")
    print(f"  Boundary quality:     {'PASS' if mid_sentence_start/n <= 0.3 else 'WARN'}")
    print(f"  Overlap applied:      {'PASS' if overlap_bad == 0 else 'WARN'}")
    print(f"  Metadata complete:    {'PASS' if missing_section == 0 and missing_page == 0 else 'WARN'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python chunk_quality_check.py <paper_id>")
        sys.exit(1)
    check_chunk_quality(sys.argv[1])

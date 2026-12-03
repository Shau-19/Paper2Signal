"""
Paper2Signal — PDF Indexer (per-paper index for deep chat)

Index build (once per paper, when the user clicks "Index PDF"):
  • PyMuPDF text blocks → paragraph chunks, tables, figure captions
  • noise filter, section-header detection, references dropped
  • 50-word overlap prefix kept in a separate field (raw_text_ctx)
  • labelled text "[Section | Page N | MATH]" is what gets EMBEDDED (structure
    helps retrieval); clean text is what the LLM SEES (no label leakage)
  • one "section overview" chunk per section (first ~500 words of it)

Retrieval (retrieve_chunks_multi, per question):
  • dense search (ChromaDB HNSW, MiniLM) + Okapi BM25 over EVERY chunk of the
    paper — BM25 can add chunks dense search missed, not just reorder them
  • Reciprocal Rank Fusion with small, explainable nudges (named entity,
    numbered list, figure caption, intent-relevant section)
  • one batched cross-encoder pass to rerank every sub-query's candidates
  • chain_neighbours(): previous/next paragraph in READING order for
    implement / math answers, so derivations aren't cut mid-way
"""

import re
import asyncio
import logging
import os
import time
import urllib.request
import urllib.error
from collections import defaultdict
from typing import Optional

import chromadb
from config.settings import settings
from ml.search_models import BM25, chroma_client, chroma_embedding_function, embed, rerank_scores, rrf

logger = logging.getLogger(__name__)

PDF_COLLECTION = "p2s_pdf_v3"  # bump version = clean slate

MAX_RERANK_PAIRS = 16   # cross-encoder pairs per retrieval call (all queries together)
TABLE_TIME_BUDGET_S = 30.0   # structured table extraction is best-effort within this budget
_TABLE_MENTION_RE = re.compile(r"\bTable\s+\d+", re.IGNORECASE)

_collection = None


# ── Collection ────────────────────────────────────────────────────────────────

def get_pdf_collection():
    global _collection
    if _collection is None:
        client      = chroma_client()
        _collection = client.get_or_create_collection(
            name=PDF_COLLECTION,
            embedding_function=chroma_embedding_function(),
        )
        logger.info(f"[PDFIndex] Collection ready ({_collection.count()} chunks)")
    return _collection

# ── PDF Fetch ─────────────────────────────────────────────────────────────────

def _fetch_pdf(arxiv_id: str) -> bytes:
    url = f"https://arxiv.org/pdf/{arxiv_id.split('v')[0]}"
    logger.info(f"[PDFIndex] Fetching: {url}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "Paper2Signal/3.0",
        "Accept":     "application/pdf",
    })
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
            logger.info(f"[PDFIndex] Got {len(data)//1024} KB")
            return data
    except urllib.error.HTTPError as e:
        raise ValueError(f"PDF fetch failed {arxiv_id}: HTTP {e.code}")
    except Exception as e:
        raise ValueError(f"PDF fetch failed: {e}")


# ── Section / Math / Figure Detection ────────────────────────────────────────

# Section headings. A heading is a SHORT standalone block (PyMuPDF gives each
# heading its own block) that is either a known section name, optionally
# numbered, or a numbered title ("3.2 Cross-modal Fusion", "A Proofs").
# The old rule accepted any capitalised short line, so figure text like
# "Video Clip" became a section, and the whole block was then dropped.
_KNOWN_SECTION_RE = re.compile(
    r'^(?:\d{1,2}\.?\s+)?'
    r'(Abstract|Introduction|Related Work|Background|Preliminaries|Notation|'
    r'Methodology|Methods?|Approach|Model|Architecture|Framework|'
    r'Experiments?|Experimental Setup|Results?|Evaluation|Analysis|Ablation Stud(?:y|ies)|'
    r'Discussion|Conclusions?|Limitations?|Future Work|Broader Impact|'
    r'Acknowledge?ments?|References|Bibliography|Appendix(?:\s+[A-Z])?)\.?$',
    re.IGNORECASE,
)
_NUMBERED_SECTION_RE = re.compile(
    r'^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[A-H](?:\.\d{1,2}){0,2}\.?)\s+'
    r'[A-Z][A-Za-z0-9\s\-&:,/()\'’]{2,80}$'
)
_REFERENCES_RE = re.compile(r'^(?:\d{1,2}\.?\s+)?(references|bibliography)\b', re.IGNORECASE)

# Bibliography entries: "[655] Pinci Yang, Xin Wang, ... 2023." Indexed as
# content they rank highly for any query sharing a paper title's words.
_REF_ENTRY_RE = re.compile(r'^\s*\[\d{1,4}\]\s+[A-Z]')

_MATH_RE = re.compile(
    r'(\$.*?\$|\\[a-zA-Z]+\{|\\frac|\\sum|\\int|'
    r'[∑∫≈→←⊕‖]|\d+\.\d+e[-+]\d+|Equation\s+\d+)'
)

_LIST_RE    = re.compile(r'^\s*[1-9][.)]\s+|^\s*[-•]\s+', re.MULTILINE)
_FIGURE_RE  = re.compile(r'^(Fig\.?|Figure|Table)\s*\d+', re.IGNORECASE)
_NOISE_RE   = re.compile(
    r'^[\d\s\.]+$'                    # page numbers / section numbers only
    r'|^[A-Z\s]{2,6}$'               # short all-caps headers
    r'|^\s*\d+\s*$'                  # standalone numbers
    r'|^https?://\S+$'               # bare URLs
)


_TOC_ENTRY_RE = re.compile(r'\s\d{1,3}$')       # "10 Conclusion 56": title + page number
_UNNUMBERED_OK_RE = re.compile(
    r'^(Abstract|References|Bibliography|Acknowledge?ments?|Appendix(?:\s+[A-Z])?)\.?$',
    re.IGNORECASE,
)


_LETTER_HEADING_RE = re.compile(r'^[A-H](?:\.\d{1,2}){0,2}\.?\s')   # "A Proofs", "B.2 Setup"


def _top_number(heading: str) -> int | None:
    m = re.match(r'^(\d{1,2})\b', heading)
    return int(m.group(1)) if m else None


def _section_heading(block: str, numbered_doc: bool = False,
                     after_refs: bool = False, min_top: int = 0) -> str | None:
    """Return the heading text if this block is a section heading, else None.
    Handles headings split over two lines ("9" / "Open Challenges ...").

    numbered_doc: the paper has already shown a numbered heading. Such papers
    number every body section, so an unnumbered "Methodology" or "Results" is a
    table column header or figure label; only front/back matter
    (Abstract, References, Appendix ...) is legitimately unnumbered there.
    after_refs: lettered appendix headings ("A Proofs") follow the bibliography;
    before it, "A ELLSA" is figure text.
    min_top: the current top-level section number. Sections only advance, so
    "4. Physical causal" inside section 9 is a numbered list item."""
    lines = [l.strip() for l in block.strip().split("\n") if l.strip()]
    if not lines or len(lines) > 2:
        return None
    text = " ".join(lines)
    if len(text) > 100:
        return None
    if text.endswith((".", ",", ";", ":")) and not _KNOWN_SECTION_RE.match(text):
        return None   # a sentence fragment, not a title
    if _TOC_ENTRY_RE.search(text):
        return None   # table-of-contents line; the real heading comes later
    if _LETTER_HEADING_RE.match(text) and not after_refs and not _KNOWN_SECTION_RE.match(text):
        return None
    top = _top_number(text)
    if top is not None and top < min_top:
        return None
    if numbered_doc and not text[0].isdigit() and not _NUMBERED_SECTION_RE.match(text):
        return text if _UNNUMBERED_OK_RE.match(text) else None
    if _KNOWN_SECTION_RE.match(text) or _NUMBERED_SECTION_RE.match(text):
        return text
    return None


def _is_reference_entry(text: str) -> bool:
    """'[n] Author, Author, ... Title. Venue, 2023.' — a bracketed number then a
    capitalised name, plus a year or a comma-separated author list. Long author
    lists push the year past any fixed prefix, so the whole entry is checked."""
    return (bool(_REF_ENTRY_RE.match(text))
            and (bool(re.search(r'\b(?:19|20)\d{2}\b', text)) or text.count(",") >= 4))


def _is_noise(text: str) -> bool:
    """Filter out header/footer noise, page numbers, short artifacts."""
    stripped = text.strip()
    if len(stripped) < 20:
        return True
    if _NOISE_RE.match(stripped):
        return True
    # Ratio of alpha chars < 30% → likely noise (equations/numbers block)
    alpha = sum(c.isalpha() for c in stripped)
    if alpha / max(len(stripped), 1) < 0.25 and not _MATH_RE.search(stripped):
        return True
    return False


def _has_math(text: str) -> bool:
    return bool(_MATH_RE.search(text))


def _has_numbered_list(text: str) -> bool:
    return bool(_LIST_RE.search(text))


def _is_figure_caption(text: str) -> bool:
    return bool(_FIGURE_RE.match(text.strip()))


# ── Tables: header + caption reassembly ───────────────────────────────────────
# Papers draw tables with horizontal rules only (booktabs), and find_tables()
# then separates the header from the data: PyMuPDF 1.27 returns the header as
# its own one-row table, PyMuPDF 2.2 leaves it out (it survives only as a text
# block). Either way the data rows lost their column names and their caption,
# so "the strongest baseline in their AVQA table" could not be found (Table 7,
# p.27: rows like "VideoLLaMA2-AV | 7B | 79.2" with no "MUSIC-AVQA" header).

_TABLE_CAPTION_RE = re.compile(r'^Table\s*\d+', re.IGNORECASE)


def _table_caption(bbox, blocks) -> str:
    """The 'Table N ...' caption nearest above the table (papers put table
    captions above), else one starting within 60pt below it."""
    caps = [b for b in blocks if _TABLE_CAPTION_RE.match(b[4].strip())]
    above = [b for b in caps if b[3] <= bbox[1] + 2]
    below = [b for b in caps if 0 <= b[1] - bbox[3] <= 60]
    pick = max(above, key=lambda b: b[3]) if above else (min(below, key=lambda b: b[1]) if below else None)
    return " ".join(pick[4].split())[:400] if pick else ""


def _header_block(bbox, ncols: int, blocks) -> Optional[list[str]]:
    """A text block just above the table with exactly one line per column is
    its header row (how PyMuPDF 2.2 leaves booktabs headers)."""
    for b in blocks:
        lines = [l.strip() for l in b[4].strip().split("\n") if l.strip()]
        if (0 <= bbox[1] - b[3] <= 30 and len(lines) == ncols
                and not _TABLE_CAPTION_RE.match(lines[0]) and b[0] < bbox[2] and b[2] > bbox[0]):
            return lines
    return None


def _assemble_tables(tables, blocks) -> list[tuple[list[list], str]]:
    """find_tables() output → [(rows with header first, caption)]."""
    items = []
    for t in sorted(tables, key=lambda t: t.bbox[1]):
        rows = [r for r in (t.extract() or []) if any(c for c in r)]
        if rows:
            items.append([rows, list(t.bbox), False])          # rows, bbox, has_header
    merged = []
    i = 0
    while i < len(items):
        rows, bbox, _ = items[i]
        nxt = items[i + 1] if i + 1 < len(items) else None
        # A header-only table (1 row, or 2 for a two-level header like "S4 / J F")
        # directly above another table, with no caption between them, is its header.
        if (len(rows) <= 2 and nxt and 0 <= nxt[1][1] - bbox[3] <= 40
                and not any(_TABLE_CAPTION_RE.match(b[4].strip()) and bbox[3] <= b[1] < nxt[1][1] for b in blocks)):
            merged.append([rows + nxt[0], [bbox[0], bbox[1], nxt[1][2], nxt[1][3]], True])
            i += 2
            continue
        merged.append(items[i])
        i += 1
    out = []
    for rows, bbox, has_header in merged:
        if not has_header:
            header = _header_block(bbox, len(rows[0]), blocks)
            if header:
                rows = [header] + rows
        out.append((rows, _table_caption(bbox, blocks)))
    return out


# ── Extraction with overlap + figure captions ─────────────────────────────────

def _extract_paragraphs(pdf_bytes: bytes, paper_id: str) -> tuple[list[dict], int]:
    """
    Extract paragraph chunks with:
    - Noise filtering (headers, page numbers, artifacts)
    - 50-word overlap between consecutive paragraphs for continuity
    - Figure/table caption extraction as dedicated chunks
    - Clean raw_text (no labels) stored separately for LLM context
    """
    try:
        import fitz
    except ImportError:
        raise ImportError("pip install pymupdf --break-system-packages")

    # Fix meta tensor issue that caused build failures
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    doc             = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks          = []
    current_section = "Abstract"
    section_order   = 0
    numbered_doc    = False   # set once a numbered heading ("1 Introduction") is seen
    after_refs      = False   # set once "References" is seen: appendices may follow
    top_section     = 0       # current top-level section number (sections only advance)
    chunk_idx       = 0
    prev_words: list[str] = []  # for overlap
    table_seconds   = 0.0

    for page_num in range(len(doc)):
        page = doc[page_num]

        # ── Tables ───────────────────────────────────────────────────────────
        # find_tables() costs seconds per page (measured: 348 s for a 99-page
        # survey, 97% of extraction time). Table text is already indexed via the
        # text blocks below; this only adds row/column structure. So it runs
        # only on pages that mention "Table N", within a fixed time budget.
        run_tables = (table_seconds <= TABLE_TIME_BUDGET_S
                      and bool(_TABLE_MENTION_RE.search(page.get_text("text"))))
        try:
            page_tables = []
            if run_tables:
                t_page = time.perf_counter()
                blocks = page.get_text("blocks", sort=True)
                page_tables = _assemble_tables(list(page.find_tables()), blocks)
                table_seconds += time.perf_counter() - t_page
            for t_idx, (rows, caption) in enumerate(page_tables):
                lines  = [caption] if caption else []
                header = [str(c).strip() if c else "" for c in rows[0]]
                lines.append(" | ".join(header))
                lines.append("-" * max(30, len(" | ".join(header))))
                for row in rows[1:]:
                    lines.append(" | ".join(str(c).strip() if c else "" for c in row))
                raw = "\n".join(lines)
                if len(raw) < 30:
                    continue
                # Labeled text for embedding (retrieval context)
                labeled  = f"[{current_section} | Page {page_num+1} | TABLE]\n{raw}"
                chunks.append({
                    "chunk_id":      f"{paper_id}_p{page_num+1}_t{t_idx}",
                    "text":          labeled,       # embedding text (with labels)
                    "raw_text":      raw,           # clean text (for LLM context)
                    "page":          page_num + 1,
                    "section":       current_section,
                    "section_order": section_order,
                    "type":          "table",
                    "has_math":      False,
                    "has_list":      False,
                    "is_caption":    False,
                    "paper_id":      paper_id,
                })
                chunk_idx += 1
        except Exception as e:
            logger.debug(f"[PDFIndex] Table p{page_num+1}: {e}")

        # ── Text blocks ───────────────────────────────────────────────────────
        for block in page.get_text("blocks", sort=True):
            raw = block[4].strip()
            if not raw:
                continue

            # Section heading — checked BEFORE the noise filter, which would
            # otherwise discard short headings like "1 Introduction" (<20 chars)
            heading = _section_heading(raw, numbered_doc, after_refs, top_section)
            if heading:
                numbered_doc    = numbered_doc or heading[0].isdigit()
                top_section     = _top_number(heading) or top_section
                after_refs      = after_refs or bool(_REFERENCES_RE.match(heading))
                current_section = heading
                section_order  += 1
                prev_words      = []  # reset overlap at section boundary
                continue

            if _is_noise(raw):
                continue

            # Skip the bibliography (whole section, and stray entries elsewhere)
            if _REFERENCES_RE.match(current_section) or _is_reference_entry(raw):
                continue

            has_math    = _has_math(raw)
            has_list    = _has_numbered_list(raw)
            is_caption  = _is_figure_caption(raw)

            # Build overlap prefix (50 words from previous chunk)
            if prev_words and not is_caption:
                overlap_text = " ".join(prev_words[-50:])
                raw_with_overlap = f"{overlap_text} [...] {raw}"
            else:
                raw_with_overlap = raw

            # Build tags for embedding label (NOT shown to LLM)
            tags = []
            if has_math:    tags.append("MATH")
            if has_list:    tags.append("LIST")
            if is_caption:  tags.append("FIGURE")
            tag_str = " | " + " | ".join(tags) if tags else ""

            labeled = f"[{current_section} | Page {page_num+1}{tag_str}]\n{raw}"

            chunks.append({
                "chunk_id":      f"{paper_id}_p{page_num+1}_b{chunk_idx}",
                "text":          labeled,              # embedding: labeled
                "raw_text":      raw_with_overlap,     # LLM: clean + overlap
                "clean_text":    raw,                  # pure clean (no overlap)
                "page":          page_num + 1,
                "section":       current_section,
                "section_order": section_order,
                "type":          "caption" if is_caption else ("math" if has_math else "text"),
                "has_math":      has_math,
                "has_list":      has_list,
                "is_caption":    is_caption,
                "paper_id":      paper_id,
            })

            # Update overlap buffer (use clean text only)
            prev_words = raw.split()
            chunk_idx += 1

    total_pages = len(doc)
    doc.close()

    math_count    = sum(1 for c in chunks if c["has_math"])
    caption_count = sum(1 for c in chunks if c["is_caption"])
    list_count    = sum(1 for c in chunks if c["has_list"])
    logger.info(
        f"[PDFIndex] {len(chunks)} chunks | {total_pages} pages | "
        f"{math_count} math | {caption_count} figure captions | {list_count} lists"
    )
    return chunks, total_pages


# ── Section Summaries ─────────────────────────────────────────────────────────

def _build_section_summaries(chunks: list[dict], paper_id: str) -> list[dict]:
    """One summary per section — used for high-level/overview questions."""
    by_section: dict[str, list[str]] = defaultdict(list)
    order_map:  dict[str, int]       = {}

    for c in chunks:
        if c["type"] in ("text", "math"):
            sec = c["section"]
            # Use clean_text for summaries — no overlap prefix
            by_section[sec].append(c.get("clean_text", c["raw_text"]))
            order_map[sec] = c["section_order"]

    summaries = []
    for sec, texts in by_section.items():
        combined = " ".join(texts)
        trimmed  = " ".join(combined.split()[:500])
        safe_sec = re.sub(r'[^a-z0-9]', '_', sec.lower())[:40]
        summaries.append({
            "chunk_id":      f"{paper_id}_sum_{safe_sec}",
            "text":          f"[SECTION OVERVIEW: {sec}]\n{trimmed}",
            "raw_text":      trimmed,
            "clean_text":    trimmed,
            "page":          0,
            "section":       sec,
            "section_order": order_map.get(sec, 0),
            "type":          "summary",
            "has_math":      any(_has_math(t) for t in texts),
            "has_list":      False,
            "is_caption":    False,
            "paper_id":      paper_id,
        })

    logger.info(f"[PDFIndex] {len(summaries)} section summaries")
    return summaries


# ── Store — FIX: use limit=10000 so where filter actually works ───────────────

def _store(all_chunks: list[dict], paper_id: str):
    """
    FIX: ChromaDB's where filter on get() silently returns nothing without
    a limit parameter. Adding limit=10000 ensures existing chunks are found
    and deleted before re-indexing, eliminating the duplicate ID spam and
    retrieval pollution from doubled embeddings.
    """
    collection = get_pdf_collection()
    _paper_bm25_cache.pop(paper_id, None)   # re-index -> rebuild full-paper BM25 next query

    try:
        existing = collection.get(
            where={"paper_id": paper_id},
            limit=10000,   # ← THE FIX: without this, where filter returns nothing
        )
        if existing and existing.get("ids"):
            collection.delete(ids=existing["ids"])
            logger.info(f"[PDFIndex] Cleared {len(existing['ids'])} old chunks for {paper_id}")
    except Exception as e:
        logger.warning(f"[PDFIndex] Pre-delete failed (safe to continue): {e}")

    if not all_chunks:
        return

    for i in range(0, len(all_chunks), 150):
        batch = all_chunks[i:i + 150]
        collection.add(
            ids       = [c["chunk_id"] for c in batch],
            documents = [c["text"] for c in batch],       # labeled text → embedding
            metadatas = [{
                "paper_id":      c["paper_id"],
                "page":          c["page"],
                "section":       c["section"],
                "section_order": c["section_order"],
                "type":          c["type"],
                "has_math":      c["has_math"],
                "has_list":      c.get("has_list", False),
                "is_caption":    c.get("is_caption", False),
                # Store clean raw_text for LLM — no label prefix noise.
                # Tables get a larger cap: cutting one drops its bottom rows,
                # which is where the strongest results usually are.
                "raw_text":      c.get("clean_text", c["raw_text"])[:3000 if c["type"] == "table" else 1000],
                # Store overlap version separately for continuity
                "raw_text_ctx":  c["raw_text"][:3000 if c["type"] == "table" else 1200],
            } for c in batch],
        )

    logger.info(f"[PDFIndex] Stored {len(all_chunks)} chunks for {paper_id}")


# ── Full-paper BM25, cached per paper ─────────────────────────────────────────
# BM25 must search EVERY chunk of the paper, not only dense search's candidates.
# Otherwise a chunk that dense search ranked below the cut-off (an exact name,
# a hyperparameter in a table) can never come back, and BM25 only reorders.

_paper_bm25_cache: dict[str, tuple] = {}
_BLOCK_IDX = re.compile(r"_b(\d+)$")


def _reading_order_key(cid: str, meta: dict) -> tuple:
    """Page, then the paragraph counter baked into the chunk id (…_b{idx})."""
    m = _BLOCK_IDX.search(cid)
    return (meta.get("page", 0), int(m.group(1)) if m else 10**9, cid)


def _paper_bm25(collection, paper_id: str) -> tuple:
    """
    Returns (chunk ids in reading order, chunk_map, BM25 over all of them,
    reading-order list of paragraph chunks only).
    chunk_map values are (doc, meta, dist) with dist=None, meaning
    "not scored by dense search". Built once per paper, then cached.
    """
    cached = _paper_bm25_cache.get(paper_id)
    if cached is not None:
        return cached

    res = collection.get(
        where   = {"paper_id": paper_id},
        include = ["documents", "metadatas"],
        limit   = 10000,   # same Chroma quirk as in _store: no limit -> nothing back
    )
    # Papers indexed before reference filtering existed still contain
    # bibliography entries; leave them out of retrieval entirely.
    rows = [(cid, doc, meta) for cid, doc, meta in
            zip(res.get("ids") or [], res.get("documents") or [], res.get("metadatas") or [])
            if not _is_reference_entry(meta.get("raw_text", ""))]
    ids = [r[0] for r in rows]

    chunk_map = {cid: (doc, meta, None) for cid, doc, meta in rows}
    ordered   = sorted(ids, key=lambda c: _reading_order_key(c, chunk_map[c][1]))
    texts     = [chunk_map[c][1].get("raw_text", chunk_map[c][0][:500]) for c in ordered]
    # Chain retrieval walks real paragraphs only: section "overview" chunks
    # (page 0) and tables are not neighbours of the paragraph before them.
    paragraphs = [c for c in ordered if _BLOCK_IDX.search(c)]

    entry = (ordered, chunk_map, BM25(texts), paragraphs)
    _paper_bm25_cache[paper_id] = entry
    logger.info(f"[PDFIndex] Built full-paper BM25 over {len(ordered)} chunks for {paper_id}")
    return entry


def is_paper_indexed(paper_id: str) -> bool:
    try:
        ordered, *_ = _paper_bm25(get_pdf_collection(), paper_id)
        if not ordered:
            _paper_bm25_cache.pop(paper_id, None)   # don't cache "not indexed yet"
        return bool(ordered)
    except Exception:
        return False


# ── Named entities ────────────────────────────────────────────────────────────

def _detect_named_entities(query: str) -> list[str]:
    camel  = re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b', query)
    acronm = re.findall(r'\b[A-Z]{2,}\b', query)
    return list(set(camel + acronm))


# ── Section boosts per intent ─────────────────────────────────────────────────
# Sections that should rank first for each intent type.
# Matching is case-insensitive substring so "4.1 Method" matches "Method".

SECTION_BOOSTS: dict[str, list[str]] = {
    "implement": [
        "Method", "Algorithm", "Architecture", "Framework",
        "Pipeline", "System", "Approach", "Implementation",
    ],
    "math": [
        "Preliminaries", "Notation", "Background", "Method",
        "Proof", "Theorem", "Derivation", "Analysis",
    ],
    "results": [
        "Experiments", "Results", "Evaluation", "Ablation",
        "Benchmark", "Performance", "Comparison",
    ],
    "formula": [
        "Method", "Preliminaries", "Notation", "Background",
        "Derivation", "Objective", "Loss",
    ],
}


def _apply_section_boost(
    sem_ids:   list[str],
    chunk_map: dict,
    intent:    str,
) -> list[str]:
    """
    Move chunks from boosted sections to the front of the semantic ranking
    before RRF so they have a higher chance of surviving into final results.
    Everything else stays in original order — no items removed.
    """
    boost_sections = SECTION_BOOSTS.get(intent, [])
    if not boost_sections:
        return sem_ids

    boosted = []
    rest    = []
    for cid in sem_ids:
        section = chunk_map.get(cid, (None, {}, 0))[1].get("section", "")
        if any(b.lower() in section.lower() for b in boost_sections):
            boosted.append(cid)
        else:
            rest.append(cid)
    return boosted + rest


# ── RRF with boosts ───────────────────────────────────────────────────────────

def _rrf_with_boosts(
    sem_ids:   list[str],
    bm25_ids:  list[str],
    chunk_map: dict,
    query:     str,
) -> list[str]:
    """
    RRF of the dense and BM25 rankings, plus three explainable nudges:
      • named-entity query (LoRA, laDeCo) → extra weight on the BM25 list,
        because exact-term match is the reliable signal for names
      • "what are the problems / steps / contributions" → numbered-list chunks
      • figure / table questions → caption chunks
    """
    scores = rrf([sem_ids, bm25_ids])

    if _detect_named_entities(query):
        for rank, cid in enumerate(bm25_ids):
            scores[cid] += 0.4 / (60 + rank + 1)

    list_triggers = [
        "problem", "challenge", "limitation", "step", "contribution",
        "what are", "approach", "method", "how does", "key", "main",
    ]
    if any(t in query.lower() for t in list_triggers):
        for cid, (_, meta, _dist) in chunk_map.items():
            if meta.get("has_list", False):
                scores[cid] *= 1.5

    if re.search(r'\b(figure|fig|diagram|table|illustration|plot|chart)\b', query, re.I):
        for cid, (_, meta, _dist) in chunk_map.items():
            if meta.get("is_caption", False):
                scores[cid] *= 1.6

    return sorted(scores, key=lambda x: scores[x], reverse=True)


# ── Batched multi-query retrieval ─────────────────────────────────────────────

def retrieve_chunks_multi(
    paper_id: str,
    queries:  list[str],
    n:        int = 10,
    intent:   str = "discuss",
) -> list[list[dict]]:
    """
    Hybrid retrieval for several queries over ONE paper, in one pass:

      1. embed all queries in one batch, one ChromaDB (HNSW) query call
      2. BM25 over every chunk of the paper (cached), per query
      3. per-query RRF of dense + BM25 (+ section / entity / list / caption nudges)
      4. ONE cross-encoder forward pass over all (query, candidate) pairs
      5. per-query top-n, scored by the cross-encoder

    Returns one ranked list per query; each item is
    {"id", "text", "text_ctx", "page", "section", "section_order", "type", "score", "source"}.
    Sync — call it from a worker thread.
    """
    if not queries:
        return []
    collection = get_pdf_collection()
    ordered, paper_map, bm25, _ = _paper_bm25(collection, paper_id)
    if not ordered:
        return [[] for _ in queries]

    fetch_n = min(max(n * 3, 15), 40)
    try:
        sem_res = collection.query(
            query_embeddings = embed(queries),
            n_results        = min(fetch_n, len(ordered)),
            where            = {"paper_id": paper_id},
            include          = ["documents", "metadatas", "distances"],
        )
    except Exception as e:
        logger.warning(f"[PDFIndex] Dense query failed: {e}")
        sem_res = {"ids": [[] for _ in queries], "documents": [[] for _ in queries],
                   "metadatas": [[] for _ in queries], "distances": [[] for _ in queries]}

    # Cross-encoder cost is linear in (query, passage) pairs (~35 ms/pair on a
    # laptop CPU), so the rerank pool is a fixed budget split across queries
    # rather than 2n per query.
    rerank_k = max(6, min(n * 2, MAX_RERANK_PAIRS // len(queries)))

    per_query_pools: list[tuple[str, list[str], dict, set]] = []
    for qi, q in enumerate(queries):
        chunk_map = {}
        sem_ids   = []
        for cid, doc, meta, dist in zip(sem_res["ids"][qi], sem_res["documents"][qi],
                                        sem_res["metadatas"][qi], sem_res["distances"][qi]):
            if dist > 1.8 or cid not in paper_map:   # unrelated (cos < ~0.1) or filtered (bibliography)
                continue
            chunk_map[cid] = (doc, meta, dist)
            sem_ids.append(cid)
        sem_ids  = _apply_section_boost(sem_ids, chunk_map, intent)
        bm25_ids = [ordered[i] for i, _ in bm25.top_k(q, fetch_n)]
        for cid in bm25_ids:
            chunk_map.setdefault(cid, paper_map[cid])
        # The cross-encoder makes the final ranking, so the pool must not let one
        # retriever crowd out the other: each retriever's top half is guaranteed
        # a slot, and RRF (with its boosts) fills whatever is left.
        half   = rerank_k // 2
        fused  = _rrf_with_boosts(sem_ids, bm25_ids, chunk_map, q)
        merged = list(dict.fromkeys(sem_ids[:half] + bm25_ids[:half] + fused))[:rerank_k]
        bm25_only = set(bm25_ids) - set(sem_ids)
        per_query_pools.append((q, merged, chunk_map, bm25_only))
        logger.info(f"[PDFIndex] q{qi}: {len(sem_ids)} dense + {len(bm25_only)} BM25-only → rerank {len(merged)}")

    # One cross-encoder pass for every (query, candidate) pair
    pairs, owners = [], []
    for qi, (q, merged, chunk_map, _) in enumerate(per_query_pools):
        for cid in merged:
            pairs.append((q, chunk_map[cid][1].get("raw_text", "")[:600]))
            owners.append((qi, cid))
    ce = rerank_scores(pairs)

    results: list[list[dict]] = [[] for _ in queries]
    for idx, (qi, cid) in enumerate(owners):
        _, meta, _ = per_query_pools[qi][2][cid]
        # Without a cross-encoder, fall back to the RRF order (rank → descending score)
        score = ce[idx] if ce is not None else 1.0 / (1 + per_query_pools[qi][1].index(cid))
        results[qi].append({
            "id":            cid,
            "text":          meta.get("raw_text", ""),
            "text_ctx":      meta.get("raw_text_ctx", meta.get("raw_text", "")),
            "page":          meta.get("page", 0),
            "section":       meta.get("section", ""),
            "section_order": meta.get("section_order", 0),
            "type":          meta.get("type", "text"),
            "score":         float(score),
            "source":        "bm25" if cid in per_query_pools[qi][3] else "dense",
        })
    for r in results:
        r.sort(key=lambda c: c["score"], reverse=True)
        del r[n:]
    return results


def chain_neighbours(paper_id: str, chunk_ids: list[str], max_extra: int = 4) -> list[dict]:
    """
    For implement / math answers: add the paragraph immediately before and after
    each selected chunk, in READING order and within the same section, so a
    derivation or algorithm isn't cut mid-way.
    """
    _, chunk_map, _, paragraphs = _paper_bm25(get_pdf_collection(), paper_id)
    pos      = {cid: i for i, cid in enumerate(paragraphs)}
    selected = set(chunk_ids)
    extra: list[dict] = []
    for cid in chunk_ids:
        if cid not in pos:
            continue
        section = chunk_map[cid][1].get("section", "")
        for j in (pos[cid] - 1, pos[cid] + 1):
            if 0 <= j < len(paragraphs):
                nb = paragraphs[j]
                meta = chunk_map[nb][1]
                if nb not in selected and meta.get("section", "") == section:
                    selected.add(nb)
                    extra.append({
                        "id": nb, "text": meta.get("raw_text", ""),
                        "text_ctx": meta.get("raw_text_ctx", meta.get("raw_text", "")),
                        "page": meta.get("page", 0), "section": section,
                        "section_order": meta.get("section_order", 0),
                        "type": meta.get("type", "text"), "score": 0.0, "source": "chain",
                    })
        if len(extra) >= max_extra:
            break
    return extra[:max_extra]


def reading_order(chunks: list[dict]) -> list[dict]:
    """Sort chunks the way they appear in the paper (page, paragraph counter)."""
    return sorted(chunks, key=lambda c: _reading_order_key(c["id"], {"page": c.get("page", 0)}))


# ── Index build ───────────────────────────────────────────────────────────────

async def build_paper_index(arxiv_id: str) -> dict:
    loop = asyncio.get_running_loop()

    def _sync():
        pdf_bytes           = _fetch_pdf(arxiv_id)
        chunks, total_pages = _extract_paragraphs(pdf_bytes, arxiv_id)
        summaries           = _build_section_summaries(chunks, arxiv_id)
        all_chunks          = chunks + summaries
        _store(all_chunks, arxiv_id)
        return {
            "doc_id":    arxiv_id,
            "tree":      [],
            "sections":  len(set(c["section"] for c in chunks)),
            "pages":     total_pages,
            "chunks":    len(all_chunks),
            "math":      sum(1 for c in chunks if c["has_math"]),
            "tables":    sum(1 for c in chunks if c["type"] == "table"),
            "captions":  sum(1 for c in chunks if c["is_caption"]),
            "summaries": len(summaries),
        }

    return await loop.run_in_executor(None, _sync)

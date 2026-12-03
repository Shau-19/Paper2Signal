# Paper2Signal — RAG design (global chat + deep paper chat)

How chat retrieval works, why each piece exists, what was deliberately left out, and what was measured. Every number below comes from runs on this repository's real data (354 papers; one 99-page indexed survey, arXiv 2605.04045) on a laptop CPU. Raw run outputs are not committed.

## The two chats

| | Global chat | Deep paper chat |
|---|---|---|
| Typical question | "Which papers should I read on X?", "Any hidden gems in RAG?" | "How is the loss defined?", "Implement the fusion module" |
| Corpus | Every ingested paper (title + abstract), plus live ArXiv | One paper's full PDF, chunked |
| Unit retrieved | A paper | A passage (paragraph, table, caption, section overview) |
| Streaming endpoint | `POST /chat/stream` | `POST /papers/{id}/chat/deep/stream` |
| JSON endpoint | `POST /chat` | `POST /papers/{id}/chat/deep` |

Both stream Server-Sent Events emitted by the engine as work happens: `status → plan → sources → token… → done` (plus `replace` if code was repaired, `error` on failure). The `done` event carries per-stage timings (`plan_ms`, `retrieval_ms`, `first_token_ms`, `generation_ms`, `total_ms`), the plan, and post-generation checks, so latency can be read from the browser's network tab. The chat session is saved when `done` is sent and its id is returned, so the next message continues the same session.

## Pipeline

```
question ──┬─► PLAN  one strict-JSON-schema call (Groq gpt-oss-120b; gpt-6-luna fallback)
           │         intent · single | parallel | sequential · 1–3 sub-questions
           │         global only: SQL route · domain · live-ArXiv flag · ArXiv key phrases
           └─► speculative retrieval on the raw question (runs while planning)
                    │
                    ▼
           RETRIEVE sub-questions in one batch (skipped for self-contained single-hop)
              dense (ChromaDB HNSW, MiniLM) ─┐
              BM25 (whole corpus, cached)  ──┴─► pool: each retriever's top half + RRF fill
                                                 └─► cross-encoder, one batched pass (≤16 pairs)
           sequential plan → BRIDGE hop: rewrite sub-question 2 with names found by hop 1
                    │
                    ▼
           SELECT   round-robin across sub-questions · dedupe (id and opening words)
                    · char budget · reading-order neighbours for code/math · sort as the paper reads
                    │
                    ▼
           GENERATE gpt-6-luna, streamed; reasoning effort by task   ─►  CHECK
                                                                    code: ast.parse → 1 repair call
                                                                    truncation reported · grounding note
```

## Design decisions and why

### Multi-hop = query decomposition, not a graph database
Multi-hop questions here are compositional ("compare A and B", "which benchmark do they use most, and what modalities does it contain?"). The planner labels each question:
- **single**: one retrieval answers it.
- **parallel**: independent parts, each retrieved in the same batch.
- **sequential**: a later part depends on something the first part finds. Exactly one bridge hop: a small structured call rewrites the next sub-question using the first hop's evidence, then retrieval runs again. Measured bridge rewrite: "what method does it build on?" → "What method does Corrective Retrieval Augmented Generation (CRAG) build on?" in 0.95 s.

Hops are capped at 2 because each costs an LLM round trip, and three-step dependent questions are rare for a paper assistant.

**Why not Neo4j / GraphRAG:** graph hops need edges. Paper2Signal stores no citation or method→dataset relations. Building them means LLM entity extraction over every paper: noisy, expensive, and unjustified for a few hundred papers. A citation graph (e.g. Semantic Scholar references) is the right next step if users start asking lineage questions ("what builds on X?").

**Why "HNSW" isn't the answer to multi-hop:** HNSW is the approximate-nearest-neighbour index ChromaDB already uses for dense search. It decides *how fast* nearest neighbours are found, not *which questions* get asked. At hundreds of vectors per paper it is effectively exact; tuning it changes nothing measurable.

### The planner
- **Strict JSON schema** output: intent, strategy, SQL route and domain are enums, so every plan is parseable and every field is a closed set the code acts on.
- **Follow-ups are resolved here.** Measured: "and which datasets are used for it?" (after "What is AVQA?") → sub-questions "What is AVQA in this paper" + "Which datasets are used for AVQA". Retrieval never sees a dangling pronoun.
- **Provider: Groq by default, gpt-6-luna fallback** (`RAG_PLANNER_PROVIDER`). On 4 planning prompts, Groq gpt-oss-120b took 0.66–1.1 s vs gpt-6-luna 1.7–3.8 s; both returned schema-valid plans. Groq missed one of two dependent (sequential) questions that luna caught, and once failed schema validation (fallback took over). Planning is on the critical path of *every* question while dependent questions are rare, so speed wins by default; set `RAG_PLANNER_PROVIDER=openai` to prefer planning quality.
- **Groq reasoning budget.** gpt-oss is a reasoning model and its hidden reasoning tokens count against `max_tokens`. At its default (medium) effort it spent 316–466 reasoning tokens on a plan, overflowed a 400-token budget, and Groq rejected the truncated JSON (`json_validate_failed`), silently falling back to gpt-6-luna (+~2 s). With `reasoning_effort: "low"` and a 1,000-token budget it used 78–103 reasoning tokens, never failed in 9 runs, and planned in 0.4–1.3 s.
- **Prompts are suggestions; invariants are code.** The planner is told not to copy the paper title into deep-chat sub-questions, but Groq still did, so the title is stripped deterministically. Sub-questions are capped at 3.
- **Degradation:** if both providers fail or time out (`RAG_PLANNER_TIMEOUT_S`), a rule-based plan is used (weighted regex intent, single hop). Chat gets simpler, it doesn't fail.

### Speculative retrieval
Retrieval for the raw question starts at the same time as the planner and its results are kept as one of the ranked lists, so planning latency overlaps retrieval. For a self-contained single-hop question (no history, strategy single), the rewritten sub-question would retrieve nearly the same thing, so the second retrieval is skipped (`retrieval_ms` 0 in those runs).

### Hybrid retrieval
- **Dense** (all-MiniLM-L6-v2 bi-encoder) catches paraphrases but blurs exact names, acronyms and numbers.
- **Okapi BM25** (k1 = 1.5, b = 0.75, inverted index, stopwords removed) catches exact terms. It searches **every** chunk of the paper and every paper in the catalogue, not just dense search's candidates, so it can *add* passages dense search missed. Built once per paper, cleared when the paper is re-indexed.
- **Rerank pool:** the cross-encoder makes the final ranking, so the pool guarantees each retriever's top half a slot and RRF (k = 60, with small nudges) fills the rest. Truncating by RRF alone let BM25-only chunks crowd out good dense ones (one query dropped from 0.38 to 0.21 mean relevance before this fix).
- **Cross-encoder** (ms-marco-MiniLM-**L-4**-v2) reads query and passage together. All sub-questions' pairs go through one batched forward pass, capped at 16 pairs per call because cost is linear in pairs.
- **Explainable nudges** (deep chat): extra BM25 weight for named-entity queries; numbered-list passages for "what are the problems/steps"; captions for figure/table questions; intent-relevant sections first for code/math/results.

### Evidence selection and citations
- **Coverage over raw score:** round-robin across the ranked lists (raw question + each sub-question), so every part of a multi-part question gets evidence before any part gets a second passage.
- **Dedupe** by chunk id and by the first 12 words (a section-overview chunk starts with the same words as that section's first paragraph; measured as a wasted duplicate slot before this).
- **Budget:** at most `EVIDENCE_BUDGET[intent]` passages (5 for a one-line fact … 16 for code) and `RAG_CONTEXT_CHAR_BUDGET` characters.
- **Reading order and real citations:** passages are sorted as they appear in the paper and labelled `[p.N · Section]`, so the model cites pages that exist. For code and maths, the paragraph before and after each passage (same section, reading order) is added.

### Chunking fixes found by inspecting real chunks
- **Bibliography removed.** 771 of 1,465 chunks in the indexed survey were reference-list entries ("[655] Pinci Yang, … Avqa: A dataset …") and ranked #1 for dataset questions. Entries matching `[n] Name …` plus a year or an author list are excluded at index time and filtered from existing indexes at query time. All 771 removed chunks were on the bibliography pages (57+), zero before.
- **Section headings fixed.** The old rule accepted any short capitalised line, so figure text ("Video Clip", "Generate a video: a small bird") became section names, and the noise filter (< 20 chars) ran *before* heading detection, discarding real headings like "1 Introduction". Now a heading is a short standalone block, numbered or a known section name, a number on its own line is joined to its title ("9" + "Open Challenges…"), and detection runs before the noise filter. Three structural rules then removed the remaining false headings found by auditing the real index: a title ending in a page number is a table-of-contents line ("10 Conclusion 56"); once a paper numbers its sections, an unnumbered "Methodology" is a table column header (only Abstract/References/Appendix may be unnumbered); lettered appendix headings ("A Proofs") are accepted only after References ("A ELLSA" was figure text); and section numbers only advance, so "4. Physical causal" inside section 9 is a list item. Result on the 99-page survey: 78 sections, all real headings in paper order, with the same 699 text chunks (nothing dropped). Figure axis labels on figure pages are still indexed: a short-line filter would also drop table rows ("AVQA [655] 17K 17K MC 10s"), which multi-hop table questions depend on.
- **Table extraction time-boxed.** PyMuPDF `find_tables()` took 348 s of a 356 s extraction (99 pages, 26 tables). Table text is already indexed through text blocks; `find_tables` only adds row/column structure. It now runs only on pages that mention "Table N", within a 30 s budget. Full re-index of the 99-page survey: 435 s → 119 s (the rest is mostly embedding 788 chunks on CPU).
- **Tables reassembled with header and caption.** Papers draw tables with horizontal rules only, and `find_tables()` separated header from data in a version-dependent way: PyMuPDF 1.27 returned the header as its own one-row table, 2.2 dropped it (it survived only as a text block). The data rows of Table 7 ("FastAV | 7B | 81.2 …") had no column names and no caption, so "What dataset does the strongest baseline in their AVQA table use?" got "the evidence does not include the table". Now: a ≤2-row table directly above another (no caption between) is its header; otherwise a text block just above with exactly one line per column is the header; the nearest "Table N" caption above is prepended. Checked on all 6 table pages of the survey in both PyMuPDF versions. Two follow-on fixes: tables are stored up to 3,000 chars (the cap was 1,000, which would drop the bottom rows, where the best results usually are), and when a table and its own caption block collide in near-duplicate removal, the table wins (with chat history the caption block came first and the rows never reached the model). Result: "FastAV (7B), 81.2 on MUSIC-AVQA [[page:27]]", with and without history.
- **One index build per paper at a time (single-flight).** React StrictMode runs mount effects twice in development, so one "Index PDF" click sent two `/index` requests; the two builds raced on deleting and adding the same chunk ids ("Add of existing embedding ID" warnings, 258 chunks stored where one build writes 246). The endpoint now keeps one task per paper and a second request awaits it; the frontend also shares one request promise per paper.

### Global chat specifics
- **Score questions go to SQL.** "Hidden gems", "overhyped", "top scored in RAG", "recently analysed" are filters over our scores. The planner picks one of four whitelisted queries by name (no text-to-SQL). SQLite is the source of truth for scores; results are joined at query time, so a paper analysed a second ago is visible. Measured: "What hidden gems did the Sentinel find?" → the one paper that qualifies, and the answer says there is only one.
- **Relevance gates from measured scores.** Cross-encoder probabilities on catalogue queries were bimodal: matching papers 0.77–0.999, non-matching 0.001–0.004. `LOCAL_MIN_RELEVANCE = 0.30` (below → the catalogue has nothing, go to ArXiv) and `MIN_CONTEXT_RELEVANCE = 0.05` (below → never shown to the model) both sit in that gap. Before the second gate, a chemistry question got unrelated ML papers presented as "most relevant".
- **Live ArXiv only when needed**: recency questions, or weak local results. The planner writes key phrases; all must match first (`all:"speculative decoding" AND …`, ML categories), and if that returns nothing and time remains, any phrase may match. Async with a hard timeout; live results are reranked by the same cross-encoder so they compete fairly with local ones.
- **ArXiv API etiquette.** The API terms allow one request every 3 seconds; the AND → OR retry used to send two back to back. Requests now go through one lock with ≥3 s spacing (a retry that can't fit in the time budget is skipped). A 403/429/503 pauses live search for 10 minutes: during testing ArXiv returned 403 and every global question waited ~3 s for another refusal. While paused, the answer says in one sentence that only the catalogue was searched, and the `sources` event reports `live_arxiv: "unavailable"`.
- **Retrieve on the topic, apply constraints separately.** Words like "recent", "papers", "production-ready", "best" state constraints on the answer, not its topic; recency and readiness are handled by ordering and score fields. Matched as text they dilute the query: the cross-encoder scored FP6-LLM 0.06 for "recent papers reducing LLM inference cost" but 0.85 for "LLM inference cost", so real matches fell under the 0.05 gate and the question "Which recent papers reduce LLM inference cost, and which are production-ready?" got one paper. `topic_query()` strips those words before dense search, BM25 and reranking. On 10 real questions, results passing the gate went from 27 to 47; that question went from 0 to 6, and no question lost its top paper.
- **Plan grounding (deterministic checks after the LLM plan).** A domain filter is kept only if the current question names it: with chat history, the planner carried the previous topic ("LLM") into "what's overhyped this week?" and filtered the list to zero papers (the 23 overhyped papers are in Vision, Multimodal, RAG…). Score lists also never trigger live ArXiv (it has no scores), which removed an up-to-6 s wait from those questions.
- **Score lists only for questions without a research topic.** After removing constraint words, score-list words ("hidden gems", "overhyped", "top scored") and domain names, any remaining topic words mean the question is about a topic: retrieval runs, and relevant papers are ordered by score. Without this rule the planner sometimes attached "top_scored" to "Which recent papers reduce LLM inference cost, and which are production-ready?" and answered with the 8 best papers on any topic. A score-list question skips topic search and keeps the list's SQL order. The plan's "off_topic" is overridden when the same plan picked a score list or domain (with history, "overhyped papers in Vision" was refused).
- **Source chips = papers the answer names** (by ArXiv id or title), not every retrieved paper.
- **Ranking rule for recommendations:** relevance first; for "what should I read/use" intents, papers that pass the relevance gate are then ordered by production score — a business rule on top of relevance, never instead of it.

### Generation
- **Model:** gpt-6-luna ($0.10 / $0.50 per 1M input/output tokens, structured outputs, streaming). Groq gpt-oss-120b is the fallback if OpenAI fails *before the first token*; after that, switching would show two half-answers, so a mid-stream failure is reported instead.
- **Reasoning effort scales with the task:** hidden reasoning tokens are generated before the first visible token. Global chat uses `none`: it synthesises already-ranked abstracts, and on 3 real questions `none` started streaming 0.8–1.1 s after retrieval vs 4–10 s with `low`, with the same papers cited and equal or clearer answers. Deep chat keeps `low` for code, maths and multi-part questions over long passages, `none` for lookups.
- **Today's date** is in the planner and answer prompts; without it "recent" was read as 2024.
- **Full abstracts** (up to 1,500 chars) in global context; at 600 chars the model kept saying "the excerpt ends before the results".
- **Batch API** (50% price, asynchronous) suits offline bulk scoring of papers, not interactive chat.
- **Code answers:** `RAG_MAX_TOKENS_CODE` output budget; the prompt asks for a cited component list, then one self-contained PyTorch block with a smoke test, and a `# ASSUMPTION:` comment on every value not found in the paper, so invented details are visible. Every ```python block is checked with `ast.parse`; a broken block triggers one repair call and the corrected answer replaces the streamed one. This guarantees *syntax*, not correctness. Measured: on a survey paper that names components but gives no architecture, the answer said so, marked every guess as an assumption, and the generated smoke test ran (`fused=(4, 10, 128), loss=1.94`). In a later browser test the model read "don't invent details" as permission to return `NotImplementedError` stubs; the rules now require runnable code, the standard choice for any unspecified part (e.g. InfoNCE for a contrastive loss) marked `# ASSUMPTION:`, and, for a survey, the most representative design it describes. Re-run: exit code 0, 7 assumption comments, no stubs.
- **Prompt-injection hygiene:** paper text and abstracts are labelled as data and the model is told to ignore instructions inside them; the reader UI HTML-escapes model output before rendering markdown and maths.

### Latency engineering
| Change | Measured effect |
|---|---|
| Models loaded once (was 3 copies of MiniLM) and warmed before the server accepts requests | first deep question: 20.0 s → 2.3 s to first token; server ready after ~32 s |
| Connections to OpenAI/Groq opened at startup | cold first planner call was 5.8 s vs ~1–2 s warm |
| Groq planner | 0.66–1.1 s vs 1.7–3.8 s |
| Cross-encoder L-6 → L-4 | 93 → 62 ms per pair, 91% top-8 agreement with L-6 (L-2: 33 ms but 81%) |
| Rerank budget (16 pairs per call) and batched sub-questions | single-query retrieval ~1.0 s, 3 sub-questions in one batch ~1.1 s (deep); ~0.5 s (global) |
| LLM-as-judge removed from the request path | one fewer LLM round trip on explain/discuss questions |
| Speculative retrieval + skipping redundant retrieval | retrieval hidden behind planning for single-hop questions |
| Streaming | the user reads the answer while it is generated |
| Catalogue BM25 + Chroma collections built at startup (were lazy) | first global question: retrieval 4.96 s → normal |
| Global chat reasoning `low` → `none`; score lists skip topic search and ArXiv | 7-question replay: question → first word 1.4–3.8 s (was 3.1–9.7 s in the browser) |
| Deep chat: skip the rewrite's retrieval when ≥60% of its content words are already in the question (`_covers`) | a follow-up table question: retrieval 0.57–1.4 s → 65 ms, same answer; "tell me more" (coverage 0) still retrieves |

Profiled one deep retrieval (99-page survey, 728 chunks): embed 11 ms, filtered Chroma query 24 ms, BM25 <1 ms, cross-encoder 16 pairs 264 ms, total 518 ms; a laptop CPU is roughly 2× slower. **Considered and not adopted:** dynamic int8 quantization of the cross-encoder — 1.49× faster (317 → 213 ms per call), 94% top-8 overlap, top-1 identical on 10/10 queries, Spearman 0.978 — but the PyTorch eager quantization API is deprecated (moving to torchao) and the saving is ~100 ms per call, smaller than removing a redundant call.

Typical warm timings from the end-to-end runs: plan 0.8–1.7 s; first token 2.1–3.3 s for lookups and comparisons, ~4.4 s for code (reasoning effort `low` on a long prompt); live-ArXiv questions add 1.5–3.5 s of network time.

## Measurements

**BM25 over the whole paper (deep chat).** Same 8 questions, same cross-encoder, comparing the old candidate pool (BM25 only re-scores dense's top 30) with the new one (BM25 over every chunk), bibliography filtered in both:

| Question | Mean cross-encoder relevance of top-8, old → new | Top-8 chunks found only by BM25 |
|---|---|---|
| What datasets are used for audio-visual question answering? | 0.882 → 0.957 | 2 |
| How does the model fuse audio and visual tokens? | 0.300 → 0.364 | 2 |
| What are the main open challenges and limitations? | 0.193 → 0.250 | 5 |
| Which benchmarks evaluate audio-visual LLMs? | 0.987 → 0.987 | 0 |
| Explain the training objective used for alignment | 0.082 → 0.113 | 3 |
| Implement an audio-visual fusion module | 0.005 → 0.295 | 7 |
| What is AVQA? | 0.844 → 0.937 | 4 |
| Compare early fusion and late fusion | 0.099 → 0.110 | 4 |
| **Mean** | **0.424 → 0.501** | 27 of 64 |

No question got worse. Caveat: the cross-encoder is both the final ranker and the yardstick here, so this measures whether the wider pool *contains* better passages under the same reranker, not human-judged relevance. A labelled relevance set is the honest next step.

**Unit tests:** `cd backend && python -m pytest tests -q` → 30 passed (BM25 and its Unicode tokenizer, RRF, evidence coverage and dedupe, code check, grounding proxy, ArXiv query building, heading and bibliography rules, planner fallbacks and title stripping). No models or API keys needed.

## Known limitations

- The grounding note is keyword overlap between answer and evidence: a cheap proxy, not an entailment check. An NLI model or LLM judge validated on hand-labelled answers is the planned replacement.
- Section "overview" chunks are the first ~500 words of each section, not abstractive summaries.
- Heading detection is rule-based; table-of-contents lines in long surveys can still become section names. Font-size-aware detection would fix this.
- Thresholds (`LOCAL_MIN_RELEVANCE`, `MIN_CONTEXT_RELEVANCE`, the 16-pair rerank budget) were set from small measured samples, not a tuned benchmark.
- BM25 caches are in-process; with several API workers each builds its own.
- Papers indexed before these changes keep their old section labels until re-indexed (`POST /papers/{id}/index?force=true`); bibliography filtering applies to them immediately.

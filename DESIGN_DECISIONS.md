# Paper2Signal: design decisions, inside out

This document explains why Paper2Signal is built the way it is. Every section answers the same questions: what was built, why, what was tried or rejected first, and what evidence supports it.

For the retrieval engine in full detail (every measurement, every threshold), see [RAG_DESIGN.md](RAG_DESIGN.md). This document is the map; that one is the lab notebook.

---

## 1. What the system does

Paper2Signal turns the daily flood of ArXiv papers into a ranked, explained feed for engineers who want to know: *can I build with this?*

```
ArXiv (scheduled)          ─► ingest · embed · cluster · velocity      (automatic)
Analyze (on demand / bulk) ─► 4-agent LangGraph pipeline ─► scores, brief, hype, verdict
Today                      ─► one edition per ingest day, ranked by production score
Ask (research agent)       ─► whole catalogue + score database + live ArXiv
Read & Chat                ─► one paper's full PDF, indexed in-house, cited by page
```

Three parts carry most of the engineering:

1. **The agent pipeline** that scores each paper.
2. **The PDF indexer** behind deep paper chat.
3. **The retrieval and reasoning layer** shared by both chats.

---

## 2. Ingestion and the daily feed

| Decision | Why |
|---|---|
| ArXiv is the only paper source | One clean, dated, de-duplicable source with stable IDs. GitHub (stars) and Semantic Scholar (citations) are used only as *signals* for velocity, never as paper sources. |
| MiniLM embeddings (`all-MiniLM-L6-v2`, 384-dim) of title ×2 + abstract | Small enough for CPU and fast at catalogue scale. Repeating the title weights the paper's own framing. |
| UMAP → HDBSCAN clustering, TF-IDF theme labels | HDBSCAN does not need a fixed cluster count and leaves outliers unclustered instead of forcing them into a theme. UMAP first, because density clustering degrades in 384 dimensions. |
| **Today = one edition per ingest day**, ranked | The platform ingests new papers every day, so "all papers ever analysed" is the wrong unit. An edition is everything ingested on one UTC day (`GET /editions`, `GET /analyzed?day=`), ranked by production score. |
| Scrape automatically, **score on demand** | Each paper costs four LLM calls. The scheduled job scrapes, embeds and clusters; scoring runs through `bulk.py` or *Analyze*. The UI shows "N ingested but not scored yet" rather than pretending everything is scored. |

---

## 3. The 4-agent pipeline (LangGraph)

```
Classifier ─► Scorer ─► Scribe (Brief) ─► Sentinel (Hype)
  domain       production     summary,         predicted
  novelty      score + 4      stack fit,       community
  has_code     sub-scores     action           hype
```

### Why four agents instead of one prompt
Asking one model to classify, score, write and predict hype in a single call produced generic, mid-range output. Splitting the job gives each step one responsibility, a model suited to it, and its own validation. A failure in one step is then isolated rather than corrupting the whole result.

### Why LangGraph
The pipeline is a typed state machine. `PaperState` is a `TypedDict` threaded through a `StateGraph`; each agent reads what it needs and writes only its own fields, and failures are appended to `errors`. The graph is linear today. LangGraph was chosen so that branches (e.g. skipping the Scribe for off-domain papers) are graph edges, not nested `if`s.

### A model per role
| Agent | Model | Why this model |
|---|---|---|
| Classifier | Groq `gpt-oss-120b`, temperature 0 | Label extraction: fast and cheap; temperature 0 gives the same paper the same labels. |
| Scorer | DeepSeek reasoning model (direct API → R1-Distill-Llama-8B via HF router → Groq), temperature 0 | Scoring means weighing evidence against a rubric; a reasoning model does that better than a fast extractor. |
| Scribe | Groq `gpt-oss-120b` | Short, grounded writing. Speed matters more than depth here. |
| Sentinel | Own GRPO fine-tune of Qwen2.5-1.5B (LoRA), local, with an HF Space fallback | A generic LLM cannot predict hype (see §4). |

The Classifier and the Scribe share a model. "Dedicated" means the model was chosen per role, not that every agent has a different one.

### Structured output and validation
Every agent must return JSON, and **nothing is stored until it passes code validation** ([guardrails.py](backend/agents/guardrails.py)):
1. **Schema:** valid JSON with all required keys. Failure is retried, up to 2 attempts.
2. **Score range:** numeric fields within 0–10. Out-of-range values are clamped and logged, not rejected.
3. **Grounding:** the Scribe's summary must share ≥10% of its content words with the abstract, otherwise it is retried as a likely hallucination.

**Why validation in code rather than provider-enforced JSON schema:** the pipeline spans four providers (Groq, DeepSeek, HF router, a local model), and not all of them support strict schemas. A validator in code behaves the same for every provider. The chat planner, which only talks to Groq or OpenAI, *does* use provider-enforced strict JSON schema (§7).

### Deterministic calibration: the LLM writes, code decides
- **Action is computed from the score**, never taken from the LLM: Skip < 4, Experiment < 6, Strong Experiment < 8, Adopt ≥ 8.
- **Scorer corrections:**
  - 0–1 outputs are rescaled ×10.
  - Non-ML domains are capped at 6.0.
  - Papers with both efficiency signals and code are floored at 7.0.
- **Verdicts live in one place** ([verdicts.py](backend/agents/verdicts.py)):
  - hidden gem = score ≥ 7 and hype ≤ 4;
  - overhyped = hype ≥ 7 and score ≤ 5.5.

  Before this file, Today and chat used different thresholds for "overhyped".

**Why:** a single bad generation should not be able to flip a verdict. A learned model plus a business-rule layer is also how production ranking systems are usually built.

**Trade-off, stated openly:** the infra + code floor can override real nuance. One test case (a safety paper with code) scores higher than expected because of it.

### Consistency across runs
The Classifier and Scorer run at temperature 0. The consistency check scores the same paper twice and reports the delta: ±0.5 in the recorded run (`metrics.py`, `eval_suite.py` tier 2).

### Fallbacks, with one deliberate exception
Every agent has a fallback chain except one: **the hype agent refuses to fall back to a generic LLM.** A generic model guessing "community hype" returns mid-range numbers that carry no signal, and a confident wrong number is worse than an honest `None`. If the Sentinel is unreachable, `hype_score` stays empty and the UI shows "Hype —".

---

## 4. The Sentinel: why GRPO, not SFT

- **Problem:** supervised fine-tuning on hype scores collapsed to the mean (everything scored 5–6), because hedging minimises squared error.
- **Fix:** GRPO, a reinforcement-learning method that rewards each answer relative to other sampled answers for the same prompt, so the model is pushed to separate HIGH from LOW. It uses two rewards:
  - **score accuracy:** Gaussian decay from the label, weighted by how trustworthy the label is (landmark papers count double; GPT-labelled papers ×0.7);
  - **grounding:** the stated reason must overlap with the abstract; boilerplate phrases are penalised.
- **Stopped at step 230:** KL divergence passed 0.35 and the grounding reward saturated at 1.0, which are early signs of reward hacking (keyword stuffing). Step 200 already had ≥90% of peak performance.
- **Correction layer after the model:** theory-only papers are capped at 4, papers without code at 5.5, papers without infra gains at 7; infra + code is floored at 7 but may go higher. The first version of this layer collapsed nearly every score onto 4 fixed values (only 4 unique scores across 34 papers). It was rewritten to widen each band's ceiling.

**Honest status:**
- The 10-paper hand-labelled test (100%) is too small and too easy to be a credible accuracy claim.
- The objective check (`eval_suite.py` tier 1) correlates hype with real GitHub stars. In the last run, Spearman ρ ≈ 0.06 with n = 12: no evidence yet either way, because most papers never get a repository.

---

## 5. Deep paper chat: from PageIndex to an in-house indexer

### Where it started
The first version of deep chat used **PageIndex**, a hosted service. You upload the PDF, PageIndex builds a table-of-contents tree, and an LLM navigates that tree to answer questions through PageIndex's own chat endpoint. There are no embeddings in this approach. The old client (`backend/ml/page_indexer.py`) has been removed and survives in git history. The `page_index_*` database columns kept their names to avoid a schema migration; they now store our own index's metadata.

### Why it was replaced
1. **Cost.** It was a paid, usage-billed API on top of the LLM costs the project already pays. Navigating the tree takes several LLM calls per question. The in-house index costs only CPU time to build, and answering costs one generation call.
2. **No control over the parts that matter.** Retrieval and answering happened inside their endpoint. We could not see which passages were used, add page citations, check generated code, choose the model, or stream our own progress events.
3. **Latency.** Upload, then poll until indexed, then multi-step navigation per question. In-house retrieval takes ~0.5–1 s, then the answer streams.
4. **Wrong fit for the questions.** A heading tree is good for "summarise section 3". The hard questions here hit **tables, captions and exact names** ("which baseline scores 81.2 on MUSIC-AVQA?"), where exact-term search plus a reranker does better.
5. **External dependency.** It needed an API key, the PDF went to a third party, and chat broke whenever the service was down.

### Decisions inside the in-house indexer ([pdf_indexer.py](backend/ml/pdf_indexer.py))
| Decision | Why | Evidence |
|---|---|---|
| PyMuPDF text blocks, chunked within sections, 50-word overlap | Local and fast. The overlap keeps a sentence that crosses a chunk boundary retrievable. | |
| Embed `[Section \| Page N \| MATH]`-labelled text, give the LLM clean text | Labels help retrieval, but in the generation context the model copied them into answers. | |
| Captions, maths and numbered lists tagged; captions are their own chunks | Answers figure questions without a vision API; lets retrieval favour lists for "what are the steps/problems". | |
| Bibliography removed (`[n] Author … year` entries) | Reference entries ranked #1 for dataset questions. | 771 of 1,465 chunks were references; all removed, all from bibliography pages |
| Rule-based headings: numbered or known names, ToC lines rejected, section numbers only go up | Figure text and table headers were becoming section names. | 78 real sections in paper order on a 99-page survey |
| Table detection only on pages that mention "Table N", 30 s budget | `find_tables()` took 348 of 356 s of extraction. | Re-index 435 s → 119 s |
| Tables reassembled with header row and caption; stored up to 3,000 chars | Data rows had no column names or caption, so table questions failed. | "FastAV (7B), 81.2 on MUSIC-AVQA [p.27]" now answered |
| One section-overview chunk per section | Lets broad questions ("what does section 4 cover?") hit a section summary. | |
| Single-flight build per paper | Two index requests at once (React StrictMode) raced and duplicated chunks. | 258 chunks stored where one build writes 246, before the fix |

---

## 6. Retrieval: how evidence is found

The same design serves both chats. Global chat retrieves *papers*; deep chat retrieves *passages*.

| Stage | Decision | Why |
|---|---|---|
| Dense | MiniLM bi-encoder in ChromaDB (HNSW) | Catches paraphrases. |
| Sparse | Okapi BM25 (k1 1.5, b 0.75) over **every** chunk or paper | Dense search blurs exact names, acronyms and numbers ("laDeCo", "AVQA", "81.2"); BM25 matches them. It searches the whole corpus, not just dense search's candidates, so it can *add* passages dense search missed. |
| Fusion | Reciprocal Rank Fusion (k = 60), and the pool guarantees each retriever's top half a slot | Scores from the two retrievers aren't comparable; ranks are. Truncating by RRF alone let BM25-only chunks crowd out good dense ones (one query dropped 0.38 → 0.21). |
| Rerank | Cross-encoder `ms-marco-MiniLM-L-4-v2`, ≤16 pairs per call, all sub-questions in one batch | Reads query and passage together, so it is far more precise than either retriever. L-4 instead of L-6: 62 vs 93 ms per pair with 91% top-8 agreement. |
| Query expansion | The planner expands one question into 1–3 self-contained sub-queries; the raw question is retrieved too (speculatively, while planning); all ranked lists are fused | Replaced the earlier hand-written expansion rules. It handles follow-ups ("and which datasets are used for it?") and multi-part questions. |
| Topic query | Constraint words ("recent", "papers", "best", "production-ready") are stripped before search | They describe the answer's constraints, not its topic, and they diluted relevance: FP6-LLM scored 0.06 for "recent papers reducing LLM inference cost" vs 0.85 for "LLM inference cost". On 10 questions, results passing the gate went from 27 to 47. |
| Selection | Round-robin across sub-questions, dedupe, character budget, reading order, `[p.N · Section]` labels | Every part of a multi-part question gets evidence before any part gets a second passage; citations point to pages that exist. |

**Measured:** BM25 over the whole paper vs only over dense's top 30, on 8 questions with the same reranker. Mean top-8 relevance went from 0.42 to 0.50; no question got worse, and 27 of 64 top passages were found only by BM25. Caveat: the reranker is also the yardstick, so this shows the wider pool *contains* better passages, not human-judged relevance.

---

## 7. Reasoning: the planner

One LLM call turns the question into a plan before retrieval ([planner.py](backend/agents/planner.py)):

- **Strict JSON schema** (provider-enforced): intent, strategy (single / parallel / sequential), 1–3 sub-questions, and for global chat a SQL route, domain, live-ArXiv flag and ArXiv key phrases. Every field the code acts on is a closed set, so every plan is parseable.
- **Groq `gpt-oss-120b` with `reasoning_effort: low`**:
  - Planning is on the critical path of every question: Groq took 0.66–1.1 s vs 1.7–3.8 s for gpt-6-luna.
  - At medium effort, hidden reasoning overflowed the token budget and Groq rejected the truncated JSON. Low effort never failed in 9 runs.
- **Prompts suggest; code enforces.** After the LLM plans, deterministic checks (`_ground_global`) fix known mistakes:
  - a domain filter is kept only if the current question names it (chat history once filtered "what's overhyped this week?" to zero papers);
  - score lists never trigger live ArXiv;
  - score lists are used only for questions without a research topic;
  - the paper title is stripped from deep-chat sub-questions.
- **Degradation:** if both providers fail, a rule-based plan is used. Chat gets simpler instead of failing.

---

## 8. Multi-hop: how it is approached

Multi-hop here means **query decomposition**, labelled by the planner:

| Strategy | Example | What happens |
|---|---|---|
| single | "What is AVQA?" | One retrieval. If the question is self-contained, the speculative raw-question retrieval is reused and no second retrieval runs. |
| parallel | "Compare early and late fusion" | Independent sub-questions, retrieved in one batch, evidence interleaved round-robin. |
| sequential | "Which benchmark do they use most, and what modalities does it contain?" | Hop 1 retrieves; a small structured **bridge call** rewrites sub-question 2 with the names hop 1 found; hop 2 retrieves. |

Measured bridge rewrite: "what method does it build on?" became "What method does Corrective Retrieval Augmented Generation (CRAG) build on?" in 0.95 s.

### Worked example: a sequential question
**Question** (deep chat on a 99-page audio-visual survey): *"Which benchmark does this survey use most, and what modalities does it contain?"*

1. **Plan.** The planner labels it `sequential`: part 2 refers to "it", which is whatever part 1 finds.
2. **Hop 1, retrieve:** "benchmark used most in this survey". BM25 and dense search find the benchmark table; the reranker puts it first. The evidence names **MUSIC-AVQA**.
3. **Bridge, one small structured LLM call:** rewrite part 2 with the names found in hop 1's evidence. The result is "What modalities does **MUSIC-AVQA** contain?" The call is told to rewrite, not answer, and to keep the sub-question unchanged if the evidence has no name.
4. **Hop 2, retrieve** with the rewritten question. It finds the passage that describes the dataset.
5. **Select and answer.** Evidence from both hops goes in round-robin and is sorted in reading order. The answer cites both pages.

**Why a single search fails here:** the name "MUSIC-AVQA" is not in the question. One search on the whole question matches passages about "benchmarks" and "modalities" in general. The passage that describes this particular dataset only matches once its name is known, and the name is only known after hop 1. Two failure modes sit inside naive RAG:
- **The linking entity is missing from the query**, so the second fact is unreachable.
- **One query embedding averages two information needs**, so it ranks passages that are half-relevant to both above passages fully relevant to either.

**The other two plans, for contrast:**
- `single`: "What is AVQA?" One search answers it.
- `parallel`: "Compare LoRA and QLoRA." Two searches, but neither depends on the other, so they run in one batch. A bridge would add an LLM round trip for nothing.

**What the trace shows:** the `plan` SSE event carries the strategy and sub-questions, and the `done` event carries per-stage timings. The UI shows the plan above the answer, so a reader can see *how* the question was broken down, not only the answer.

- **Capped at 2 hops.** Each hop costs an LLM round trip, and three-step dependent questions are rare for a paper assistant.
- **Skip redundant hops:** if ≥60% of a rewrite's content words are already in the question (`_covers`), its retrieval is skipped. One follow-up dropped from 0.57–1.4 s to 65 ms with the same answer.
- **Why not a graph database / GraphRAG:** graph hops need edges, and Paper2Signal stores no citation or method→dataset relations. Extracting them with an LLM over every paper is noisy and costly at a few hundred papers. A citation graph is the right next step if users start asking lineage questions ("what builds on X?").
- **Why HNSW tuning is not multi-hop:** HNSW decides *how fast* neighbours are found, not *which questions* get asked.

---

## 9. The research agent (Ask)

Ask is one agent with three sources, chosen per question by the plan:

1. **The catalogue:** hybrid retrieval over every ingested paper.
2. **The score database:** four whitelisted SQL queries (hidden gems, overhyped, top scored, recently analysed), picked by name. **No text-to-SQL:** the LLM chooses a route but never writes a query.
3. **Live ArXiv:** called only when needed:
   - the question asks about recent work, or
   - the best local result scores under `LOCAL_MIN_RELEVANCE`.

   Live results are de-duplicated against local ones and reranked by the same cross-encoder, so both compete fairly.

Supporting decisions:
- **Relevance gates from measured data:** cross-encoder scores were bimodal (matches 0.77–0.999, non-matches 0.001–0.004). The gates sit in that gap:
  - 0.30: below this, the catalogue has nothing and live ArXiv is searched;
  - 0.05: below this, a result is never shown to the model.
- **ArXiv etiquette:** one request per 3 s through a single lock. A 403/429/503 pauses live search for 10 minutes, and the answer says only the catalogue was searched.
- **Ranking rule:** relevance first; for "what should I read/use" questions, relevant papers are then ordered by production score.
- **UI:** sources are split into "From your catalogue" and "Live from ArXiv". A live paper has an *Analyze* button that sends it through the 4-agent pipeline.

---

## 10. Generation and output checks

- **Model:** gpt-6-luna, streamed. Groq is the fallback only *before the first token*; switching mid-stream would show two half-answers.
- **Reasoning effort by task:**
  - Global chat uses `none`: first token arrives 0.8–1.1 s after retrieval vs 4–10 s with `low`, with the same papers cited.
  - Deep chat uses `low` for code, maths and multi-part questions.
- **Code answers:**
  - every ```python block must pass `ast.parse`, and one repair call is made if it fails;
  - any value not found in the paper is marked `# ASSUMPTION:`;
  - this guarantees syntax, not correctness.
- **Grounding note:** keyword overlap between the answer and its evidence. A cheap proxy, labelled as one.
- **Prompt-injection hygiene:** paper text is labelled as data. The UI escapes model HTML before rendering markdown and maths.
- **Streaming (SSE):** the stages `status → plan → sources → tokens → done` are real events emitted as the work happens, and `done` carries per-stage timings.

Latency work (model warm-up, connection pre-opening, L-4 reranker, speculative retrieval) is in [RAG_DESIGN.md](RAG_DESIGN.md#latency-engineering). Example: the first deep question after startup went from 20 s to 2.3 s to first token.

---

## 11. Data and infrastructure: choices and trade-offs

The guiding constraint: one person, one machine, a few hundred to a few thousand papers. Every choice below is the simplest thing that is correct at that size. Each row also says what breaks first as the system grows, and what would replace it.

| Choice | Why | Trade-off / what breaks first | Replace with, when |
|---|---|---|---|
| **SQLite** via SQLAlchemy async (`aiosqlite`) | A single file; no server; zero setup; transactional. Async keeps the API from blocking. SQLAlchemy means the code is not tied to SQLite. | **One writer at a time.** Concurrent writes (bulk scoring while users chat) queue on a file lock. No row-level locking, weak concurrency. | **PostgreSQL** with several users or workers. Only the `DATABASE_URL` changes. |
| **SQLite is the source of truth for scores; Chroma holds vectors only** | Scores change whenever a paper is analysed. Copying them into vector metadata means two copies that drift apart. Results are joined with SQLite at query time, so a paper analysed a second ago is visible. | One extra lookup per search (a few ms at this size). | Keep the split. With Postgres, **pgvector** could hold both, which removes the join across two stores. |
| **JSON columns** (authors, categories, contributions, chat messages) | Lists and nested objects stored as-is; no join tables for data that is always read whole. | Can't index or query *inside* them efficiently (e.g. "every chat message mentioning LoRA"). A chat session is one row that grows. | Normalised tables (`messages`, `paper_authors`) once per-item queries are needed. |
| **No migrations tool**; old column names kept (`page_index_*`) | No Alembic history to maintain for a single-user app. Keeping the names avoided a migration when PageIndex was replaced. | Schema changes are manual, and the names now mislead (they hold the in-house index's metadata). | Alembic, with a rename migration, before any multi-user deployment. |
| **ChromaDB**, embedded, persistent | Vector search plus **metadata filtering** (`where={"paper_id": …}` for deep chat) plus persistence, in-process, with no server. Two collections: the catalogue (one vector per paper) and PDF chunks (filtered by paper). | HNSW index held in memory, single node, no built-in sparse retrieval. Fine for thousands of papers and tens of thousands of chunks, not for millions. | **Qdrant / Milvus / OpenSearch** at millions of documents: server-based, sharded, quantised vectors, native hybrid search. FAISS alone is a library; persistence and filtering would have to be built around it. |
| **BM25 in-process**, built once and cached (per paper, and for the catalogue) | Exact-term matching was the main gap of dense search. A hand-written Okapi BM25 is ~40 lines, testable, with no extra service. Built over *every* chunk, not dense search's candidates. | Lives in RAM, rebuilt on restart (catalogue) or first use (paper). Each API worker builds its own copy. | An inverted-index engine (OpenSearch / Elasticsearch, Tantivy) or a vector DB with native sparse vectors. |
| **Analysis jobs**: FastAPI `BackgroundTasks` and an in-memory `jobs` dict | A job id comes back instantly and the browser polls it every 3 s. No broker or worker process to run. | **Jobs are lost on restart** and are invisible to other processes. Nothing retries or limits concurrency. The browser keeps its job list (localStorage), so a reload survives but a server restart does not. | **Celery or RQ with Redis**, or a `jobs` table: durable, retryable, with concurrency limits. |
| **APScheduler in the API process** for the 6-hourly scrape | One process, one config value (`ARXIV_POLL_HOURS`). | Under several API workers, each would schedule its own scrape. The schedule only runs while the API runs. | cron, Celery beat, or a single dedicated scheduler process. |
| **SSE** for chat, read with `fetch` streaming | The server streams to the client, which is all chat needs. It is plain HTTP, so it passes through proxies, and events are typed (`plan`, `sources`, `token`, `done`). `fetch` is used because `EventSource` cannot send a POST body. | One-way only. A dropped connection ends the answer; there is no resume. | WebSockets only if the client must talk mid-stream (e.g. cancel or steer an investigation). |
| **Browser localStorage** (Zustand `persist`) for saved papers, snippets and the job list | No accounts, so the browser is the natural home for one person's things. | Per browser and per device; cleared with site data; nothing is shared. | A user table plus auth, once accounts exist (roadmap in the README). |
| **Models loaded once per process and warmed at startup** (MiniLM, cross-encoder) | Earlier code loaded three copies of MiniLM. Warming moved the first deep question from 20 s to 2.3 s. | ~30 s startup; memory per worker; CPU inference. | A shared inference server (e.g. text-embeddings-inference) once several workers or GPUs are involved. |
| **Pydantic settings**, every tunable in one file | Thresholds, budgets, models and providers are all set from `.env`, never hard-coded at the point of use. | None at this size. | — |

**One pattern across the table:** state that matters (scores, papers, sessions) is in SQLite. Anything rebuildable (vectors, BM25 caches, warm models) is derived and can be thrown away and rebuilt. That split decides what has to be backed up and what can be recomputed.

---

## 12. Evaluation: what each number measures

| Number | What it measures | Where | Caveat |
|---|---|---|---|
| Precision@5 (catalogue) | Share of the top 5 `/search` results whose title + summary contains a topic keyword, over 5 fixed queries | `eval_suite.py` tier 3a, `metrics.py` | Dense catalogue search only, not the hybrid chat pipeline; judged by keywords, not people |
| Faithfulness proxy | Whether a chat answer mentions its cited papers' titles | `eval_suite.py` tier 3b | A proxy, not an entailment or LLM-judge score |
| Mean top-8 relevance 0.42 → 0.50 | Deep-chat retrieval quality, with BM25 widened to the whole paper | RAG_DESIGN.md | Reranker is also the yardstick |
| Scoring consistency ±0.5 | Score delta when the same paper is scored twice | `metrics.py`, `eval_suite.py` tier 2 | Small sample |
| Hype vs GitHub stars ρ ≈ 0.06 (n = 12) | Whether predicted hype tracks real outcomes | `eval_suite.py` tier 1 | Too few papers with repos to conclude anything |
| 30 unit tests | BM25 and its Unicode tokenizer, RRF, evidence selection, code check, ArXiv query building, heading and bibliography rules, planner fallbacks | `backend/tests` | No models or keys needed |
| Dense → hybrid: P@5 0.41 → 0.53, MRR@5 0.86 → 0.97, nDCG@5 0.72 → 0.90 | Catalogue retrieval on 20 questions, pooled and blind-labelled | `retrieval_eval.py` | n = 20; labels LLM-proposed, human-reviewed; see below |

### Hand-labelled retrieval eval (dense vs hybrid)
The keyword-judged Precision@5 above is a smoke test, not a measurement. [backend/retrieval_eval.py](backend/retrieval_eval.py) replaces it with a standard pooled relevance judgement, as used in TREC evaluations:

1. **20 questions in three groups**, because each retriever fails differently:
   - 8 paraphrased topics (dense search should be fine);
   - 6 exact names and acronyms such as QLoRA, GPTQ and Mamba (dense search blurs these);
   - 6 chat-style questions with constraint words such as "recent" and "best" (they dilute the query).
2. **Pooling:** both systems' top 5 per question are merged into one sheet (146 papers), shuffled, with no system names, so labelling is blind.
3. **Labelling:** each paper is 1 if its *main contribution* is what the question asks for, otherwise 0 (strict: AWQ is 0 for "KV-cache memory" because it quantizes weights). Labels were proposed by an LLM from title and abstract, blind to which system returned the paper. The 38 borderline calls were reviewed by a person. 61 of 146 pooled papers are relevant.
4. **Scoring:** P@5, MRR@5 and nDCG@5 per system, per question group, plus per-question wins and losses.

**Results** (dense → hybrid):

| Questions | P@5 | MRR@5 | nDCG@5 |
|---|---|---|---|
| Topic paraphrases (8) | 0.40 → 0.55 | 0.90 → 0.94 | 0.66 → 0.83 |
| Exact names (6) | 0.27 → 0.30 | 0.83 → **1.00** | 0.82 → 0.99 |
| Chat-style questions (6) | 0.57 → 0.73 | 0.83 → **1.00** | 0.71 → 0.91 |
| **All (20)** | **0.41 → 0.53** | **0.86 → 0.97** | **0.72 → 0.90** |

- **Paired differences** (bootstrap, 10,000 resamples):
  - P@5 +0.12, 95% CI [0.03, 0.23];
  - nDCG@5 +0.18, CI [0.06, 0.33];
  - MRR@5 +0.12, CI [0.00, 0.27].
- **Per question:** hybrid better on 8, worse on 2, tied on 10. A sign test on 8 vs 2 gives p = 0.11. The improvement is consistent and its CIs exclude zero for P@5 and nDCG, but 20 questions are not enough for a sign test to call it significant.
- **Why P@5 looks low:** most questions have only 1–5 relevant papers in a 354-paper catalogue. With one relevant paper (QLoRA, ReAct, KTO, Mamba), the best possible P@5 is 0.2. Given the pool, the ceiling averages **0.60**, so hybrid reaches 88% of what is achievable and dense 68%. nDCG@5 corrects for this, which is why it is the headline number.

**Where each system wins, and why:**
- **Exact names → MRR 1.00.** Hybrid ranked the named paper first every time. Dense search did not return *Mamba* in its top 5 for "Mamba selective state spaces": the embedding matched "selective" and "state" in unrelated papers. BM25 matches the rare token "mamba" exactly.
- **Constraint words → largest gain.** "Which recent papers reduce LLM inference cost?" went from P@5 0.0 to 0.8. Dense search embedded "recent papers" and returned general LLM papers. Hybrid strips constraint words first (`topic_query`, §6) and retrieves on "LLM inference cost".
- **The two losses are lexical false friends**, the known failure mode of keyword matching:
  - "making attention faster on GPUs" pulled in LLM.int8() and Mistral 7B, which share "attention"/"GPU" vocabulary but are about quantization and a model release;
  - "new research on time-series forecasting" pulled in a time-series *classification* paper.
  
  In both, the cross-encoder did not push the false friend below a true match. A fix would be a reranker trained on scientific text, or a larger rerank pool. Both are measurable with this same sheet.

**Caveats:**
- Recall is relative to the pool. A relevant paper that neither system returned is invisible.
- For "recent" and "latest" questions, labels judge the topic, not the date. `search_local` does not sort by date; the chat applies recency elsewhere.
- Labels are LLM-proposed and human-reviewed, not independently double-annotated, so there is no inter-annotator agreement figure.
- One small catalogue (354 papers, mostly ML).

The two systems agreed on only 54 of 100 top-5 slots, so they really are different. That overlap is also the raw input for estimating how much both miss (see §13).

**Retrieval failures vs generation failures are measured separately on purpose:**
- Retrieval is judged on what was found (precision, mean relevance).
- Generation is judged on whether the answer stays within what was found (faithfulness proxy, grounding note, code checks).

One blended score would hide which half failed.

**LLM-as-judge, history:** the earlier indexer ran a Groq judge on every retrieval (1–5 score, logging poor retrievals). It was removed from the request path in the RAG rework, because it added an LLM round trip to every question and its scores were not validated against human labels. Judging now belongs offline, in evaluation.

---

## 13. Open problems: what this design does and does not solve

Paper2Signal is a small, English-only instance of a harder general problem: reasoning over messy documents with fixed models, where every gain comes from architecture. This section lists that problem's hard parts, what the system already does for each, and what is missing. Each one is stated so the next step can be measured.

### 13.1 Retrieval that knows what it missed
- **Has:**
  - A **relevance gate** gives the system a coarse "nothing here": if no local result scores ≥ 0.30, it concludes the catalogue has nothing and searches ArXiv.
  - Weak evidence (< 0.05) is never shown to the model.
  - When ArXiv is paused, the answer says only the catalogue was searched.
  - **Evidence that one retriever misses a lot:** BM25 over the whole paper found 27 of 64 top passages that dense search did not.
- **Missing:** any estimate of *how much* was missed, and a check that every sub-question actually found evidence.
- **Next:**
  - **Capture–recapture.** Treat dense and BM25 as two independent "catches" of the relevant set. The Lincoln–Petersen estimate N ≈ n₁·n₂ / overlap bounds the total number of relevant items, so recall ≈ found / N. The independence assumption is wrong in practice (both retrievers favour the same obvious documents), so the estimate is a lower bound on what was missed. Check it against the hand-labelled pool.
  - **Per-sub-question coverage:** a sub-question whose best evidence is under the gate is reported as unanswered, not silently skipped.
  - **Audit sampling:** label a random sample of documents that were *not* retrieved to estimate the miss rate directly.

### 13.2 Multi-hop reasoning across sources
- **Has:**
  - planned decomposition (single / parallel / sequential) and one bridge hop (§8);
  - three sources in one agent (catalogue, score database, live ArXiv), with live results reranked alongside local ones;
  - round-robin evidence so every sub-question is covered.
- **Missing:**
  - more than 2 hops;
  - an adaptive loop: retrieve again because a gap remains, not because the plan said so;
  - **time reasoning** beyond "recent". Embeddings ignore dates and words like "before/after", so a question like "what replaced X after 2024?" can retrieve the stale fact as readily as the current one.
- **Next:**
  - date metadata as hard filters;
  - an evidence check after each hop ("is the sub-question answered?") that decides whether to stop or hop again, capped by a budget.

### 13.3 Contradictions surfaced, not averaged
- **Has:** nothing specific. Evidence from several sources is merged into one answer.
- **Next:**
  - extract claims, each with its source and page;
  - run an NLI model (entail / contradict / neutral) between claims about the same entity;
  - show disagreements as disagreements, with both sources cited.

### 13.4 Uncertainty that survives the chain
- **Has, in spirit:** the system prefers "unknown" to false confidence:
  - the hype agent returns *None* rather than a guess;
  - code marks every assumed value `# ASSUMPTION:`;
  - truncation and weak grounding are reported;
  - the LLM never decides the verdict.
- **Missing:**
  - a numeric confidence carried from retrieval through each hop to the answer;
  - source reliability: an ArXiv preprint and a peer-reviewed paper count the same;
  - the gates are pass/fail.
- **Next:**
  - keep the reranker probability per evidence item, and combine it along each hop (an answer can't be more certain than its weakest hop);
  - weight evidence by source reliability, in the spirit of the intelligence community's Admiralty grading (source reliability × information credibility);
  - check calibration (e.g. expected calibration error on labelled questions) and abstain below a threshold.

### 13.5 Work longer than one context window
- **Has:**
  - chat sessions persisted in SQLite;
  - the planner rewrites each follow-up into a self-contained question, a small form of history compression;
  - evidence budgets per intent.
- **Missing:** an external working memory for long investigations.
- **Next:** a structured case file outside the model, with entities, claims and their sources, open questions and hypotheses. It is updated after each step and rebuilt into the prompt on demand, rather than carrying a growing transcript.

### 13.6 Multilingual, messy text
- **Has:**
  - robust PDF cleaning for English papers (§5);
  - **a Unicode-aware BM25 tokenizer** ([search_models.py](backend/ml/search_models.py), `_TOKEN_RE`), so keyword search works for Hindi, Urdu and other non-Latin text.
- **Fixed, and worth knowing why:**
  - The first tokenizer matched only `[a-zA-Z0-9_-]`. Hindi or Urdu text produced **zero tokens**, so it was invisible to keyword search, and "Schrödinger" was cut in two.
  - Switching to Python's `\w` was **not** enough. Indic vowel signs and viramas are Unicode *combining marks*, not letters, so `\w` cut "मॉडल" into fragments ("डल").
  - A token is now a run of letters, digits **and combining marks**. That character class is built once at import (~15 ms), English tokens are unchanged, and two unit tests cover Hindi and Urdu.
- **Missing, concretely:**
  - **MiniLM is an English model,** so dense search is still English-only.
  - There is no handling of one name written several ways (transliteration, spelling variants).
- **Next:**
  - a Unicode-aware tokenizer;
  - a multilingual embedding model (e.g. BGE-M3, which also produces sparse and multi-vector outputs);
  - entity resolution: normalise and transliterate names, block candidates, then fuzzy-match (e.g. Jaro–Winkler).

### 13.7 Self-hosted, no external APIs
- **Already local:** embeddings, BM25, the cross-encoder, ChromaDB and SQLite.
- **External:** every LLM call (planner, answers, agents) goes to Groq, OpenAI or DeepSeek.
- **Path:**
  - serve open-weight models (e.g. Qwen or Llama families) with vLLM behind the existing router, which already abstracts providers;
  - replace provider-enforced JSON schema with **constrained decoding** (grammar-guided generation), so plans stay parseable with any model;
  - re-measure planner quality and latency, since both were tuned on hosted models.

### 13.8 Smaller known limitations
- **The grounding check is keyword overlap.** An NLI model or a validated LLM judge is the planned replacement.
- **The PDF structure is heuristic.** Two-level table headers can lose structure, and figure axis labels are indexed as text.
- **Scoring is on demand.** Auto-scoring each day's edition (with a per-day cap for LLM cost) is the natural next step.
- **Single user, local.** There are no accounts; saved items live in browser storage.
- **Thresholds come from small measured samples,** not a tuned benchmark.

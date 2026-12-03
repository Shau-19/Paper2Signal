# Paper2Signal

**Production readiness radar for AI research papers.**
A multi-agent system that ingests ArXiv papers, scores them for engineering utility, predicts community hype using a GRPO fine-tuned model, and surfaces hidden gems — papers worth building with that nobody is talking about yet.

<img src="frontend/src/assets/landing.gif" width="800"/>

---

## What It Does

Most AI researchers consume papers passively. Engineers need to know: *can I ship this?* Paper2Signal answers that question automatically for every new ArXiv paper in your domain.

Given any ArXiv abstract, the system outputs:

| Signal | What it means |
|--------|--------------|
| **Production Score** (0–10) | How usable is this paper's method in an engineering stack today |
| **Action** | Skip / Experiment / Strong Experiment / Adopt |
| **Hype Score** (0–10) | Predicted community buzz — Twitter, GitHub, HuggingFace |
| **Hidden Gem** flag | High production score, low hype → worth implementing before the crowd |
| **Intelligence Brief** | 2-sentence summary + stack fit + reasoning |

---

## Why This Project

This is an agentic system, not a wrapper around a single prompt. Every design decision below exists because a naive version of it failed first:

- **A single LLM call can't do this job.** Asking one model to classify, score, write a brief, and predict hype in one shot produces generic, uncalibrated output. The task is decomposed into four agents, each with one responsibility, one model suited to that responsibility, and its own guardrails — a `LangGraph StateGraph`, not a chain of string concatenations.
- **LLMs default to hedging (5–6/10) when scoring is ambiguous.** Standard supervised fine-tuning of a hype model collapses to the mean for the same reason. Fixed with GRPO (reinforcement learning with relative rewards) instead of SFT — see [The Sentinel](#the-sentinel--grpo-fine-tuned-hype-detector) below.
- **Every LLM output is untrusted until validated.** Nothing generated is written to the database or shown to a user without passing schema validation, score-range checks, and a grounding/hallucination check first.
- **No single model provider is a dependency.** Every agent has a fallback chain (Groq → OpenAI, DeepSeek → Groq → OpenAI). The one exception is deliberate: the hype agent refuses to fall back to a generic LLM guess, because a wrong confident score is worse than an honest "unavailable."
- **Retrieval is hybrid because semantic search alone fails on exact terms.** Asking about a specific method name returns a smooth semantic near-miss unless it's combined with keyword (BM25) matching and reranked with a cross-encoder.

---

## System Architecture

<img src="diagrams/1_System_Architecture.png" width="850"/>

<details>
<summary>ASCII fallback</summary>

```
┌──────────────────────────────────────────────────────────────────────────┐
│                              Paper2Signal                                │
│                                                                            │
│   ArXiv API                                                               │
│      │  (poll every 6h — APScheduler)                                    │
│      ▼                                                                    │
│   ┌────────────────────────────────────────────────────────────────┐     │
│   │  INGESTION LAYER                                                │     │
│   │  Scraper → Embeddings (MiniLM) → ChromaDB → Clustering →        │     │
│   │  Velocity Score (GitHub stars + citations)                      │     │
│   └───────────────────────────────┬────────────────────────────────┘     │
│                                    │                                       │
│                                    ▼                                       │
│                  ┌──────────────────────────────────┐                     │
│                  │   4-AGENT LANGGRAPH PIPELINE      │                     │
│                  │   Classifier → Scorer → Brief →   │                     │
│                  │   Hype  (each agent guardrailed)  │                     │
│                  └────────────────┬───────────────────┘                   │
│                                    │                                       │
│          ┌─────────────────────────┼──────────────────────┐              │
│          ▼                         ▼                       ▼              │
│  ┌───────────────┐        ┌────────────────┐      ┌─────────────────┐    │
│  │  LLM Router    │        │  Sentinel      │      │  PDF Indexer +   │    │
│  │  Groq/OpenAI/  │        │  GRPO model    │      │  Hybrid RAG      │    │
│  │  DeepSeek-R1   │        │  (local/HF)    │      │  (BM25+dense+    │    │
│  │  w/ fallback   │        │                │      │  cross-encoder)  │    │
│  └───────────────┘        └────────────────┘      └─────────────────┘    │
│          │                                                    │           │
│          └─────────────────────────┬──────────────────────────┘           │
│                                     ▼                                     │
│                          ┌──────────────────┐                             │
│                          │  Guardrails Layer │                             │
│                          │  Schema / Score /  │                             │
│                          │  Grounding checks  │                             │
│                          └────────┬───────────┘                            │
│                                    ▼                                      │
│                          ┌──────────────────┐                             │
│                          │   FastAPI REST    │                             │
│                          │   (20+ endpoints, │                             │
│                          │   SSE streaming)  │                             │
│                          └────────┬───────────┘                            │
│                                    ▼                                      │
│                          ┌──────────────────┐                             │
│                          │   React SPA (Vite)│                             │
│                          └──────────────────┘                             │
└──────────────────────────────────────────────────────────────────────────┘
```

Mermaid sources for every diagram in this README live in [`ARCHITECTURE.md`](ARCHITECTURE.md), alongside notes on what each one covers and where it maps to the codebase.

</details>

---

## The 4-Agent Pipeline

Every paper passes through a LangGraph `StateGraph` with four sequential agents. Each agent has a dedicated LLM, a specific role, and guardrails on its output. State is a single typed dict (`PaperState`) threaded through the graph — every agent reads only what it needs and writes only its own fields, so failures are isolated per agent rather than corrupting the whole run.

<img src="diagrams/2_Agent_Pipeline.png" width="850"/>

<details>
<summary>ASCII fallback</summary>

```
Abstract Input
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  Agent 1 — The Classifier                                        │
│  Model: Groq openai/gpt-oss-120b (fast, free tier)               │
│  Output: domain, novelty, contributions[], has_code               │
│  Guard: schema validation, retry ×2                               │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  Agent 2 — The Scorer (DeepSeek)                                  │
│  Model: DeepSeek API (DEEPSEEK_MODEL) → R1-Distill-8B (HF) → Groq  │
│  Output: overall_score, reproducibility, compute_cost,             │
│          latency, adoption, reasoning                              │
│  Corrections applied (deterministic calibration layer):            │
│    • Scale normalized scores (< 1.0 → ×10)                         │
│    • Domain cap: non-ML papers → ≤ 6.0                             │
│    • Infra+code floor: efficiency papers with code → ≥ 7.0         │
│  Fallback: Groq if DeepSeek unavailable                            │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  Agent 3 — The Scribe                                              │
│  Model: Groq openai/gpt-oss-120b                                   │
│  Output: summary, stack_fit, action, action_reason                 │
│  Note: action is ALWAYS overridden by a deterministic score rule   │
│    (never trust the LLM's own action label):                       │
│    score < 4 → Skip | < 6 → Experiment |                           │
│    < 8 → Strong Experiment | ≥ 8 → Adopt                           │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────┐
│  Agent 4 — The Sentinel (GRPO Fine-tuned)                          │
│  Model: Qwen2.5-1.5B-Instruct + LoRA                                │
│         (shau1905/papersignal-hype-detector), local or HF fallback │
│  Output: hype_score (1–10), hype_reason                            │
│  Signal correction layer:                                           │
│    • theory + no code → cap ≤ 3                                    │
│    • no practical signals → cap ≤ 5                                │
│    • code + no infra → cap ≤ 6                                     │
│    • infra + code → floor ≥ 7                                      │
│  If Sentinel is unreachable → hype_score stays None.                │
│  Never silently substitutes a generic LLM guess.                   │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                               ▼
              is_hidden_gem = score ≥ 7 AND hype ≤ 4
```

</details>

Every agent call is wrapped with retry (×2 on guardrail failure) and instrumented — see [Agent Observability](#agent-observability) below.

---

## The Sentinel — GRPO Fine-tuned Hype Detector

The hype model is the most technically novel component of the system. Standard LLMs cannot reliably score community hype because they default to mid-range outputs (5–6) for everything. This is solved with **Group Relative Policy Optimization (GRPO)** fine-tuning instead of supervised fine-tuning — SFT on a scalar hype label produces mid-range collapse because the model minimizes MSE loss by hedging. GRPO uses relative reward signals between candidate outputs, forcing the model to discriminate between HIGH and LOW.

### Training Setup

| Component | Detail |
|-----------|--------|
| Base model | `Qwen2.5-1.5B-Instruct` (Unsloth 4-bit) |
| Fine-tuning method | GRPO via TRL |
| LoRA rank | r=16, α=32 |
| Dataset | 303 papers (87 HIGH / 103 MED / 113 LOW) |
| Training steps | 230 (stopped at KL divergence peak) |
| Hosted | `shau1905/papersignal-hype-detector` |

### Reward Design

Two reward functions trained simultaneously:

```
Reward 1 — Score Accuracy (confidence-weighted)
  • Gaussian decay from ground truth score
  • Landmark papers (FlashAttention, LoRA, Transformers): full penalty ×2
  • GPT-labeled papers: softened ×0.7 (noisy labels)
  • Missed HIGH by landmark: ×2.0 penalty
  • Missed HIGH by GPT paper: ×1.5 penalty

Reward 2 — Grounding Check
  • Keyword overlap between reason and abstract
  • < 10% overlap → -1.0 (generic boilerplate)
  • > 40% overlap → +1.0 (grounded in paper)
  • Blocks: "LLMs, agents, multimodal, diffusion" boilerplate patterns → -1.0
```

### Training Dynamics

```
Steps 0–100:    Learning phase     (reward: -0.3 → +0.5)
Steps 100–150:  Improving          (reward: +0.5 → +0.8)
Steps 150–200:  Peak zone ★        (reward: 0.8–1.0, grounding: ~1.0)
Steps 200+:     Post-peak drift    (KL diverging, reward unstable)
                → Stopped at step 230
```

**Why stop at step 230?** KL divergence reached 0.35+ and grounding reward saturated at 1.0 — both strong indicators of reward exploitation beginning (keyword stuffing). The model at step 200 already had ≥90% of peak performance; continuing would trade reward-hacking risk for no real accuracy gain.

### Test Results

| Paper Type | Expected | Got | Result |
|-----------|----------|-----|--------|
| LoRA (landmark) | 7–9 | 8.0 | ✅ |
| FlashAttention (infra) | 7–9 | 9.0 | ✅ |
| New paper, simple+useful | 7–9 | 8.0 | ✅ |
| Theory, no code | 1–3 | 3.0 | ✅ |
| Over-hyped, no implementation | 2–5 | 2.0 | ✅ |
| DeepSeek-R1 style | 8–10 | 8.0 | ✅ |
| Mamba SSM | 7–9 | 9.0 | ✅ |
| Safety paper with code | 5–7 | 8.0 | ❌ |

**Even the calibrated model isn't perfect** — the one miss above (a safety paper with code scoring higher than expected) is a known failure mode: the correction layer floors "infra + code" combinations at 7+, which overrides nuance the base model may have had. This is the tradeoff of a deterministic calibration layer over a learned one — documented here rather than hidden.

---

## Ingestion & ML Pipeline

```
ArXiv API (6-hour poll)
        │
        ▼
   Scraper.py
   ┌───────────────────────────────────────┐
   │ • Fetch by category: cs.LG, cs.AI,    │
   │   cs.CL, cs.CV, stat.ML               │
   │ • Deduplicate by arxiv_id              │
   │ • Extract GitHub URLs via regex        │
   │ • Store to SQLite via SQLAlchemy       │
   └──────────────────┬────────────────────┘
                      │
                      ▼
            Embeddings.py
   ┌───────────────────────────────────────┐
   │ Model: all-MiniLM-L6-v2                │
   │ Input: title (×2) + abstract           │
   │ Batch: 32 papers                       │
   │ Store: ChromaDB (cosine space)          │
   │ Metadata: score, action, summary       │
   └──────────────────┬────────────────────┘
                      │
                      ▼
            Clustering.py
   ┌───────────────────────────────────────┐
   │ UMAP: 384-dim → 5-dim (cosine)          │
   │ HDBSCAN: min_cluster=3, eom method      │
   │ Theme labels: TF-IDF on titles          │
   │ Output: cluster_id, cluster_theme       │
   └──────────────────┬────────────────────┘
                      │
                      ▼
            Velocity.py
   ┌───────────────────────────────────────┐
   │ GitHub API: star count                  │
   │ Semantic Scholar: citation count        │
   │ velocity = 0.6×star_rate                │
   │           + 0.4×citation_rate           │
   └───────────────────────────────────────┘
```

---

## Chat: Planned, Hybrid RAG (global + deep paper chat)

Two chats share one engine. **Global chat** searches every ingested paper (plus live ArXiv when needed); **deep chat** searches one paper's full PDF after the user clicks "Index PDF". Both stream real progress and tokens over SSE. Full rationale, rejected alternatives and every measurement: **[RAG_DESIGN.md](RAG_DESIGN.md)**.

<img src="diagrams/3_RAG_Pipeline.png" width="850"/>

<details>
<summary>ASCII version (current pipeline)</summary>

### Index build (deep chat, once per paper)

```
ArXiv PDF ─► PyMuPDF
   ├── text blocks: noise filter · headings (short standalone blocks, numbered or known
   │     names; checked before the noise filter) · bibliography entries dropped
   │     · 50-word overlap kept separately · captions / math / numbered lists tagged
   ├── tables: only on pages that mention "Table N", within a 30 s budget
   └── one overview chunk per section (first ~500 words)
ChromaDB: labelled text "[Section | Page N | MATH]" is embedded; clean text is what the LLM sees
```

### Per question

```
question ──┬─► PLAN (strict JSON schema; Groq gpt-oss-120b, gpt-6-luna fallback)
           │     intent · single | parallel | sequential · 1–3 self-contained sub-questions
           │     global: SQL route (hidden gems, top scored, overhyped…) · live-ArXiv flag + key phrases
           └─► speculative retrieval on the raw question, in parallel with planning
RETRIEVE  dense (HNSW) + BM25 over the WHOLE paper/catalogue ─► pool (each retriever's top half + RRF)
          ─► cross-encoder (MiniLM-L-4), one batched pass for all sub-questions
          sequential → one bridge hop: rewrite sub-question 2 with names found by hop 1
SELECT    round-robin across sub-questions · dedupe · char budget · reading order · [p.N · Section] labels
GENERATE  gpt-6-luna streamed; reasoning effort none (lookups) / low (code, maths, multi-part)
CHECK     ```python blocks must pass ast.parse (1 repair call otherwise) · truncation reported
          · keyword-overlap grounding note (a proxy, not entailment)
```

</details>

### What was measured

| Measurement | Result |
|---|---|
| Catalogue retrieval, dense vs hybrid (20 questions, pooled, blind-labelled; `retrieval_eval.py`) | P@5 **0.41 → 0.53** · MRR@5 **0.86 → 0.97** · nDCG@5 **0.72 → 0.90**; exact-name questions MRR 1.00 |
| BM25 over the whole paper vs only over dense's top 30 (8 questions, same reranker) | mean top-8 cross-encoder relevance **0.42 → 0.50**, no question worse; 27 of 64 top passages found only by BM25 |
| Bibliography filtering (99-page survey) | 771 reference-list chunks removed, all on the bibliography pages; they had ranked #1 for dataset questions |
| PDF re-index time (99 pages) | **435 s → 119 s** (table detection time-boxed) |
| First deep-chat question after startup | **20 s → 2.3 s** to first token (models warmed before the server accepts requests) |
| Planner (Groq vs gpt-6-luna) | 0.66–1.1 s vs 1.7–3.8 s, both schema-valid |
| Reranker L-4 vs L-6 | 62 vs 93 ms per pair, 91% top-8 agreement |
| Typical time to first token (warm) | 2.1–3.3 s; ~4.4 s for code answers |
| Generated code | every ```python block syntax-checked; the sample smoke test ran |

These are small, honest samples on a laptop CPU, scored by the same cross-encoder that ranks results — see the caveats in [RAG_DESIGN.md](RAG_DESIGN.md). An earlier "Precision@5 = 0.80" figure came from 5 queries judged by keyword overlap on `/search` only; it is not a measure of this pipeline. The dense vs hybrid comparison above replaces it: method, confidence intervals and the two questions hybrid lost are in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md#hand-labelled-retrieval-eval-dense-vs-hybrid).

---

## Guardrails

Every LLM output passes through a validation layer before it is stored or shown to a user. This is a deliberate design choice, not an afterthought — an agentic system that writes LLM output directly to a database without validation will eventually persist a hallucination as fact.

<img src="diagrams/4_Guardrails_Flow.png" width="850"/>

<details>
<summary>ASCII fallback</summary>

```
SchemaValidator     → required JSON keys present, valid structure, retryable ×2
ScoreValidator      → numeric fields in range, auto-clamp violations (not reject)
GroundingValidator  → keyword overlap between generated claim and source abstract
                       (< 10% overlap → flagged as likely hallucination, retried)
                       — applies only to the Brief agent's summary output
Off-topic Guard     → regex blocks: jailbreak/prompt-injection attempts,
                       irrelevant domains (crypto, weather, etc.)
Hallucination Guard → keyword overlap between chat answer and retrieved context;
                       < 20% overlap → appends an explicit confidence caveat
                       rather than silently presenting an ungrounded answer
```

</details>

**Design principle applied throughout the pipeline:** never let an LLM's own self-reported decision (e.g. its suggested `action` label) override a deterministic rule when one exists. The LLM writes reasoning and prose; scoring thresholds and action labels are computed in code from the LLM's numeric output. This bounds how much a single bad generation can affect the final result.

---

## Agent Observability

Every agent call is tracked — not just logged, but aggregated into live metrics exposed via `GET /agents/metrics`:

- Per-agent call count, success rate, p95 latency
- Fallback count (e.g. how often DeepSeek → Groq fallback fires)
- Guardrail failure count
- Score distribution (mean/median/stdev/bucket breakdown) for the Scorer agent
- Auto-computed health flags (e.g. "Scorer falling back to Groq >30% of the time — check HF_API_KEY")

This exists because a multi-agent, multi-provider pipeline fails in ways a single API call doesn't: one provider degrading silently shifts load onto a fallback path, and without instrumentation that's invisible until someone notices output quality drop.

---

## End-to-End Data Flow

How the pieces above compose in practice — one automatic phase (scheduled ingestion) and three on-demand phases (a user explicitly analyzes, indexes, or chats with a paper):

<img src="diagrams/5_Data_Flow.png" width="850"/>

Papers are ingested from **ArXiv only**. GitHub is used separately, later, only to fetch star counts for velocity scoring — it is not a paper source. HuggingFace is used as an LLM/model provider (DeepSeek-R1 routing, Sentinel hosting) — it is also not a paper source.

---

## System Metrics

Measured on the live system (254+ ingested papers, 60+ analyzed at time of last full run — see `metrics.py`):

| Metric | Value |
|--------|-------|
| Hype model accuracy (10-paper hand-labeled test set) | **100%** |
| Hype score std deviation | **2.79** (high discrimination — not defaulting to mid-range) |
| Hype score range | 1.0 – 9.0 |
| Deep-chat retrieval (BM25 over whole paper) | mean top-8 cross-encoder relevance 0.42 → 0.50 on 8 questions (see RAG_DESIGN.md) |
| Scoring consistency (2-run delta) | **±0.5** |
| Score range (live DB) | 2.5 – 9.0 |
| Chat time to first token (warm) | 2.1–3.3 s; ~4.4 s for code |
| Semantic search latency | ~300ms |
| PDF index build time | ~20–60s |
| Sentinel inference (CPU) | ~20s |

Reproduce with:
```bash
python metrics.py
```
This runs 5 evaluation suites against the live backend and Sentinel model: hype-model accuracy against a hand-labeled ground-truth set, RAG Precision@5 via keyword-overlap relevance judgment, pipeline scoring consistency (same paper run twice), live score-distribution analysis, and end-to-end endpoint latency. Numbers will vary run to run as the live database grows — this is a monitoring script, not a static claim.

---

## Tech Stack

### Backend
| Component | Technology |
|-----------|-----------|
| API framework | FastAPI + Uvicorn |
| Agent orchestration | LangGraph (StateGraph) |
| Database | SQLite + SQLAlchemy async |
| Vector store | ChromaDB (persistent) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Reranker | cross-encoder/ms-marco-MiniLM-L-4-v2 (measured choice, see RAG_DESIGN.md) |
| Clustering | UMAP + HDBSCAN + scikit-learn TF-IDF |
| PDF extraction | PyMuPDF (fitz) |

### LLMs & Agents
| Agent | Model | Provider |
|-------|-------|----------|
| Classifier (Agent 1) | openai/gpt-oss-120b | Groq |
| Scorer (Agent 2) | `DEEPSEEK_MODEL` (DeepSeek API), then DeepSeek-R1-Distill-Llama-8B, then gpt-oss-120b | DeepSeek → HF Router → Groq |
| Scribe (Agent 3) | openai/gpt-oss-120b | Groq |
| Hype/Sentinel (Agent 4) | Qwen2.5-1.5B + LoRA (GRPO) | Local / HF Space fallback |
| Chat query planner | openai/gpt-oss-120b (strict JSON schema) | Groq, gpt-6-luna fallback |
| Chat answers (global + deep) | gpt-6-luna, streamed | OpenAI, Groq fallback |
| Every agent | — | Has an explicit fallback chain |

### Frontend
| Component | Technology |
|-----------|-----------|
| Framework | React 19 + Vite |
| State / data | Zustand (local library) + TanStack Query |
| Design | Swell Club palette (navy / sand / tangerine), dark and light; Big Shoulders Display, Instrument Sans, JetBrains Mono; 3D tiles |
| Motion | GSAP intro timelines and staggered tiles; CSS scroll reveals; follows the OS reduced-motion setting, with a toggle in the nav |
| 3D | three.js paper map on the landing page: every paper as a point (PCA of its search embedding, `/map`), coloured by verdict |
| Answers | react-markdown + GFM tables + KaTeX maths; `[[page:N]]` citations are chips that move the PDF to that page; no raw HTML from the model is rendered |
| Chat | SSE streaming with live stage, the multi-hop plan, sources and timings |
| Icons | lucide-react |

### Training
| Component | Technology |
|-----------|-----------|
| Fine-tuning method | GRPO (TRL) |
| Base model | Qwen2.5-1.5B-Instruct (Unsloth 4-bit) |
| Platform | Google Colab T4 |
| Hosting | HuggingFace Hub |

---

## Project Structure

```
Paper2Signal/
├── backend/
│   ├── api/
│   │   └── app.py               # FastAPI routes (20+ endpoints, SSE streaming)
│   ├── agents/
│   │   ├── pipeline.py          # LangGraph 4-agent pipeline
│   │   ├── llm_router.py        # Multi-provider LLM routing + fallback chains
│   │   ├── rag.py                # Hybrid RAG engine (global + deep chat, SSE events)
│   │   ├── planner.py            # LLM query planner (single / parallel / multi-hop) + deterministic checks
│   │   ├── verdicts.py           # Hidden-gem / overhyped rules, defined once
│   │   └── guardrails.py         # Schema, score, grounding validators
│   ├── ml/
│   │   ├── pdf_indexer.py        # PDF extraction (headings, tables, captions) + hybrid retrieval
│   │   ├── paper_search.py       # Catalogue search, SQL score lists, live ArXiv (rate-limited)
│   │   ├── search_models.py      # Shared encoder, cross-encoder, BM25, RRF, Chroma client
│   │   ├── embeddings.py         # ChromaDB embedding pipeline
│   │   ├── clustering.py         # UMAP + HDBSCAN
│   │   └── velocity.py           # GitHub + citation velocity
│   ├── ingestion/
│   │   ├── scraper.py            # ArXiv scraper
│   │   └── models.py             # SQLAlchemy models
│   ├── config/
│   │   └── settings.py           # Pydantic settings (all tunables)
│   ├── hype_model.py              # Sentinel FastAPI server (port 8001)
│   ├── main.py                    # Uvicorn entrypoint (port 8000)
│   ├── scheduler.py                # APScheduler background pipeline
│   ├── bulk.py                     # Parallel batch analyzer
│   ├── metrics.py                  # Evaluation suite (5 metrics, reproducible)
│   ├── tests/test_rag_units.py     # 30 unit tests, no models or keys needed
│   └── req.txt                     # Python dependencies
├── diagrams/                       # Architecture diagram sources + exports
└── frontend/src/
    ├── App.jsx                 # Shell: sidebar (Feed / Research / Yours), routes, job poller, research-agent state
    ├── styles/global.css       # Design system: tokens (dark/light), 3D tiles, chat, markdown
    ├── ui/                     # Shared: Markdown (citations, KaTeX, code), PaperMap (three.js),
    │                           #   useChatStream (SSE), verdict badges, model picker
    └── pages/
        ├── Landing.jsx         # three.js paper map, GSAP intro, pipeline + RAG explainers
        ├── Today.jsx           # Daily editions (one per ingest day) as a ranked list; edition switcher
        ├── Ask.jsx             # Research agent: catalogue + live ArXiv, sources rail, Analyze for live papers
        ├── Explore.jsx         # Searchable list, themes
        ├── ReadChat.jsx        # PDF viewer + deep chat (page-jump citations)
        ├── Library.jsx         # Saved papers, snippets, sessions, activity
        ├── Jobs.jsx            # Analysis runs
        └── Analyze.jsx         # Queue a paper for the 4-agent pipeline
```

---

## Key Design Decisions

The full reasoning behind every major choice (agents, the move from PageIndex to the in-house PDF indexer, retrieval, planning, multi-hop, evaluation) is in **[DESIGN_DECISIONS.md](DESIGN_DECISIONS.md)**. The highlights:

**Why GRPO instead of SFT for the hype model?**
Supervised fine-tuning on hype scores produces mid-range collapse (everything scores 5–6) because the model learns to minimize MSE loss by hedging. GRPO uses relative reward signals between candidate outputs, forcing the model to discriminate between HIGH and LOW. The grounding reward prevents the model from ignoring the abstract entirely and outputting template phrases.

**Why a deterministic signal-correction layer on top of a learned model?**
The GRPO model learned strong pattern recognition but imperfect calibration — theory papers with no experiments still occasionally scored 4 instead of ≤3. A correction layer (4 deterministic rules based on abstract signals) fixes systematic calibration errors without retraining. This mirrors how production ranking systems are actually built: a learned model plus a calibration/business-rule layer on top, not a learned model alone.

**Why separate clean/labeled text in ChromaDB?**
Storing a `[Section | Page 5 | MATH]` prefix in the same field used for LLM generation causes context leakage — the model sees and repeats these artifacts in its answers. Labeled text is stored for embedding (retrieval benefits from structural signals); clean text is stored for generation (no artifacts).

**Why BM25 + semantic instead of semantic alone?**
Semantic search fails on exact named-entity queries. Asking "what problems does laDeCo face" can return a section summary (high semantic similarity, wrong answer) instead of the numbered problem paragraph (low embedding similarity, but high BM25 score because "laDeCo" is an exact term match). RRF merges both signals; the cross-encoder then reranks the merged pool with joint query-document understanding.

**Why does the hype agent refuse to fall back to a generic LLM?**
Every other agent in this system has a fallback chain, because a slightly-worse answer is still useful. The hype agent is the deliberate exception: a generic LLM asked to predict community hype defaults to mid-range guesses indistinguishable from noise. Returning `None` and surfacing that clearly is more honest — and more useful downstream — than returning a confident-looking number with no signal behind it.

---

## Status & Limitations

What works end to end today, and where the edges are:

- **Single user, local.** There are no accounts (see the roadmap below). Saved papers and code snippets live in the browser's localStorage; chat sessions and the activity log are in SQLite and are shared by whoever uses the instance.
- **Daily scrape, on-demand scoring.** `/pipeline/run` scrapes the day's ArXiv submissions, embeds and clusters them; it does not run the four agents. Papers are scored by `bulk.py` or one at a time with *Analyze*, so an edition on Today shows "N ingested but not scored yet" until that runs.
- **Deep chat needs the PDF indexed.** Until you click *Index full PDF* (10–60 s per paper, about 2 min for a 100-page survey), paper chat answers from the abstract and says so in the UI.
- **PDF structure is heuristic.** Section headings and tables are reconstructed with rules (numbering, ToC lines, table headers and captions); they were checked on a 99-page survey and a 23-page paper. Two-level table headers can lose structure; figure axis labels are still indexed as text.
- **Live ArXiv is rate-limited.** The client keeps to ArXiv's one-request-per-3-seconds rule and pauses live search for 10 minutes after a refusal; while paused, answers say only the catalogue was searched.
- **Code answers are syntax-checked, not run.** Every Python block is parsed (`ast.parse`) and repaired once if broken; anything the paper does not specify is marked `# ASSUMPTION:`.
- **Retrieval runs on CPU.** One retrieval pass (embed, Chroma, BM25, 16 cross-encoder pairs) takes ~0.5 s here and roughly twice that on a laptop.
- **Evaluation sets are small.** The RAG and Sentinel numbers come from hand-built sets (see Evaluation and RAG_DESIGN.md), not from a public benchmark.

---

## Roadmap: Accounts

Accounts were removed rather than faked: the old profile page was one hard-coded user with a made-up email. Building them properly:

1. **Sign-in:** OAuth 2.0 / OpenID Connect with GitHub or Google (Authlib or fastapi-users), authorization-code flow with PKCE. No passwords are stored.
2. **Sessions:** an opaque session id in an `HttpOnly`, `Secure`, `SameSite=Lax` cookie, with server-side session rows (revocable), plus a CSRF token on state-changing requests.
3. **Data model:** a `users` table (`id`, `provider`, `provider_sub`, `email`, `created_at`) and a `user_id` foreign key on `chat_sessions`, `user_activity`, and new `saved_papers` / `snippets` tables (moved out of localStorage), plus per-user preferences (stack, alert threshold, default model).
4. **Authorization:** the paper catalogue and analyses stay shared; chat history, library and preferences are filtered by `user_id` in every query.
5. **Cost control:** per-user rate limits on chat and analysis, since both call paid LLMs.
6. **Storage:** move from SQLite to PostgreSQL (`asyncpg` is already in `req.txt`) with Alembic migrations; existing anonymous sessions are archived.
7. **Privacy:** keep only the profile fields needed; a delete-account endpoint removes the user's rows.

---

## Running Locally

```bash
# 1. Backend
cd backend
pip install -r req.txt
python main.py                          # port 8000

# 2. Sentinel (separate terminal, from backend/)
python hype_model.py                    # port 8001

# 3. Ingest + analyze papers (from backend/)
python bulk.py --limit 50 --concurrency 3

# 4. Frontend (separate terminal, from repo root)
cd frontend && npm install && npm run dev   # port 5173
```

Required `backend/.env`:
```
GROQ_API_KEY=...
HF_API_KEY=...
OPENAI_API_KEY=...   # optional, used for math/implement queries
GITHUB_TOKEN=...     # optional, for velocity scoring
```

---

## Evaluation

Run the full metrics suite (from `backend/`):
```bash
python metrics.py
```
Tests: Sentinel accuracy, RAG Precision@5, scoring consistency (2-run delta), score distribution, end-to-end latency. See [System Metrics](#system-metrics) above for methodology notes.

# Video Diagrams — GRPO Dataset & RAG Chunking

Two focused diagrams for the 60-second video, each answering one question: "what did you specifically own?"

**Status:** Diagram 2 (RAG Chunking) has a polished hand-drawn version ready — see `diagrams/video_2_RAG_Chunking.png` (or whatever filename it's saved as). That version is dense (6 side panels + center flow) and works well as a README/portfolio asset, but is too much to read in a 15-20s video beat — for the actual recording, use only its center column (PDF → Extraction → Split → Labeled/Clean → Answer), either by cropping the image or redrawing a simplified version from the Mermaid source below. Its "Example (from PDF)" panel is illustrative placeholder text, not a captured screenshot from the real system — worth being able to say so if asked.

Diagram 1 (GRPO Dataset) still needs its polished version — the Mermaid source below is the current reference for that redraw.

---

## 1. GRPO Hype Model — Curated Dataset → Training → Prediction

```mermaid
flowchart LR
    subgraph CURATE["Curated by me: 303 papers"]
        direction TB
        H["87 HIGH<br/>(incl. landmarks:<br/>FlashAttention, LoRA)"]
        M["103 MED"]
        L["113 LOW"]
    end

    CURATE --> TRAIN["GRPO Training<br/>Qwen2.5-1.5B + LoRA<br/>relative reward, not MSE"]

    TRAIN --> R1["Reward 1: Score Accuracy<br/>(confidence-weighted,<br/>landmark papers weighted 2x)"]
    TRAIN --> R2["Reward 2: Grounding<br/>(reason must reference<br/>the actual abstract)"]

    R1 --> MODEL["Sentinel<br/>hype_score 1-10"]
    R2 --> MODEL

    MODEL --> OUT["Every new paper →<br/>predicted hype + reason"]

    classDef curated fill:#0f3460,stroke:#e94560,color:#fff
    class CURATE,H,M,L curated
    classDef result fill:#1a1a2e,stroke:#e9c046,color:#fff
    class MODEL,OUT result
```

**One-line why:** standard fine-tuning on a hype score collapses to the mean (everything scores 5-6) because MSE loss rewards hedging. GRPO's relative reward forces the model to actually discriminate — but only if the training set itself is curated to contain real signal, which is why the 303-paper set deliberately includes landmark papers weighted higher, not just a random sample.

---

## 2. RAG Chunking — PageIndex-Inspired Design → Grounded Answers

```mermaid
flowchart TD
    PDF["ArXiv PDF"] --> EXTRACT["PyMuPDF Extraction<br/>paragraph + section aware"]

    EXTRACT --> SPLIT{"My design:<br/>split each chunk<br/>into two versions"}

    SPLIT --> LABELED["Labeled text<br/>[Section | Page N | MATH]<br/>→ used for embedding"]
    SPLIT --> CLEAN["Clean text<br/>no tags<br/>→ used for generation"]

    LABELED --> EMBED["ChromaDB<br/>structural signals boost retrieval"]
    CLEAN --> CONTEXT["Sent to LLM as context<br/>no leaked artifacts"]

    EMBED --> RETRIEVE["Hybrid retrieve<br/>BM25 + dense + rerank"]
    RETRIEVE --> CONTEXT

    CONTEXT --> ANSWER["Answer + [[page:N]]<br/>[[section:Name]] citations"]

    classDef mine fill:#0f3460,stroke:#e94560,color:#fff
    class SPLIT,LABELED,CLEAN mine
    classDef result fill:#1a1a2e,stroke:#e9c046,color:#fff
    class ANSWER result
```

**One-line why:** inspired by PageIndex's reasoning-based retrieval, but the specific problem I solved was context leakage — if you embed and generate from the same text, the model sees and repeats structural tags like "[Section 3 | Page 5]" in its actual answers. Splitting labeled text (retrieval) from clean text (generation) fixes that while still letting every answer cite exact page/section.

---

## Notes for the video

- Diagram 1 fits a ~15-20s beat: "I curated 303 papers, weighted landmarks higher, trained with GRPO instead of standard fine-tuning because SFT collapses to the mean."
- Diagram 2 fits a ~15-20s beat: "Inspired by PageIndex, I designed the chunking so retrieval and generation use different versions of the same text — that's what makes citations exact instead of vague."
- Keep both diagrams on screen only long enough to gesture at the highlighted (dark navy) boxes — those are the two "this part is mine" nodes in each diagram.

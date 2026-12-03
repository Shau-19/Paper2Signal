"""
Unit tests for the deterministic parts of the RAG pipeline.
No models, network or API keys needed:  python -m pytest tests -q   (from backend/)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from agents.planner import _clean, _heuristic_global, detect_intent
from agents.rag import _select_evidence, code_errors, grounding_overlap
from ml.paper_search import arxiv_query
from ml.pdf_indexer import _is_reference_entry, _section_heading
from ml.search_models import BM25, rrf, tokenize


# ── BM25 / RRF ────────────────────────────────────────────────────────────────

def test_bm25_prefers_exact_rare_term():
    docs = ["attention is all you need transformer encoder",
            "laDeCo decomposes the latent space for faster decoding",
            "a survey of transformer models and attention"]
    top = BM25(docs).top_k("what problems does laDeCo face", 3)
    assert top[0][0] == 1                      # the only doc containing the rare name


def test_bm25_ignores_stopwords_and_unknown_terms():
    bm = BM25(["alpha beta", "gamma delta"])
    assert bm.top_k("the of and", 5) == []
    assert bm.top_k("zeta", 5) == []
    assert "the" not in tokenize("The model of the year")


def test_tokenize_keeps_non_latin_words_whole():
    # Indic vowel signs and viramas are combining marks: a word must not be cut at them
    assert tokenize("मॉडल क्वांटाइज़ेशन") == ["मॉडल", "क्वांटाइज़ेशन"]
    assert tokenize("اردو زبان") == ["اردو", "زبان"]
    assert tokenize("Schrödinger state-of-the-art QLoRA 4-bit") == ["schrödinger", "state-of-the-art", "qlora", "4-bit"]


def test_bm25_finds_hindi_term():
    docs = ["low-rank adaptation for language models", "भाषा मॉडल का क्वांटाइज़ेशन"]
    assert BM25(docs).top_k("क्वांटाइज़ेशन", 2)[0][0] == 1


def test_rrf_rewards_agreement_between_rankers():
    s = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert s["a"] > s["c"] and s["b"] > s["d"]  # in both lists beats in one
    assert abs(s["a"] - s["b"]) < 1e-12         # symmetric ranks → equal score


# ── Evidence selection ────────────────────────────────────────────────────────

def _chunk(cid, score, size=100, text=None):
    return {"id": cid, "score": score, "text_ctx": "x" * size, "text": text or f"unique passage {cid}",
            "page": 1, "section": "S", "source": "dense"}


def test_select_evidence_drops_near_duplicate_text():
    para    = _chunk("p12_b40", .99, text="Audio-visual tokenization converts signals into units " * 3)
    summary = _chunk("sum_tok", .98, text="Audio-visual tokenization converts signals into units " * 5)
    other   = _chunk("p13_b41", .50)
    chosen = [c["id"] for c in _select_evidence([[para, summary, other]], 10, 10_000)]
    assert chosen == ["p12_b40", "p13_b41"]


def test_select_evidence_covers_every_sub_question():
    raw  = [_chunk("a", .9), _chunk("b", .8), _chunk("c", .7)]
    sub1 = [_chunk("d", .6), _chunk("e", .5)]
    sub2 = [_chunk("f", .4)]
    chosen = [c["id"] for c in _select_evidence([raw, sub1, sub2], budget=3, char_budget=10_000)]
    assert chosen == ["a", "d", "f"]            # one per list before a second from any


def test_select_evidence_dedupes_and_respects_budgets():
    l1 = [_chunk("a", .9), _chunk("b", .8)]
    l2 = [_chunk("a", .9), _chunk("c", .7)]
    assert [c["id"] for c in _select_evidence([l1, l2], 10, 10_000)] == ["a", "b", "c"]
    assert len(_select_evidence([l1, l2], 10, char_budget=150)) == 1


def test_select_evidence_prefers_table_over_its_caption_block():
    cap = "Table 7 Open-ended audio-visual QA on MUSIC-AVQA, AVSD, and VGGSound, using the OE-AVQA setting"
    caption_block = _chunk("p27_b347", .93, text=cap)
    table = dict(_chunk("p27_t1", .91, size=900, text=cap + "\nMethod | Size | MUSIC-AVQA\nFastAV | 7B | 81.2"),
                 type="table")
    chosen = _select_evidence([[caption_block, table]], 10, 10_000)
    assert [c["id"] for c in chosen] == ["p27_t1"]          # the rows survive


def test_covers_detects_redundant_rewrites():
    from agents.rag import _covers
    assert _covers("What dataset does the strongest baseline in their AVQA table use?",
                   "strongest baseline AVQA table dataset used")
    assert not _covers("tell me more", "AVQA challenges datasets and methods beyond definition")
    assert not _covers("anything", "")


def test_select_evidence_drops_weak_non_top_hits():
    l1 = [_chunk("a", .9), _chunk("weak", .001)]
    assert [c["id"] for c in _select_evidence([l1], 10, 10_000)] == ["a"]


# ── Post-generation checks ───────────────────────────────────────────────────

def test_code_errors_flags_only_broken_python_blocks():
    good = "Here:\n```python\nimport torch\nx = torch.zeros(2)\n```"
    bad  = "```python\ndef f(:\n    pass\n```"
    other = "```bash\nif [ x ]; then\n```"
    assert code_errors(good) == []
    assert len(code_errors(bad)) == 1
    assert code_errors(other) == []             # only Python is checked


def test_grounding_overlap_ignores_code():
    ctx = "The encoder uses cross attention between audio tokens and visual tokens."
    ans = "The encoder applies cross attention between audio and visual tokens.\n```python\nfoobarbaz = 1\n```"
    assert grounding_overlap(ans, ctx) > 0.8


# ── ArXiv query building ─────────────────────────────────────────────────────

def test_arxiv_query_quotes_phrases_and_limits_categories():
    q = arxiv_query(['speculative decoding', 'LLM', '"bad (input)"', 'extra phrase'])
    assert 'all:"speculative decoding"' in q and "all:LLM" in q
    assert "extra phrase" not in q              # max 3 phrases
    assert '"bad input"' in q.replace("all:", "")
    assert "cat:cs.LG" in q
    assert arxiv_query([]) == ""
    assert '"speculative decoding" OR all:LLM' in arxiv_query(["speculative decoding", "LLM"], "OR")


def _fake_arxiv(monkeypatch, status):
    """Replace the HTTP client in paper_search; record calls and sleeps."""
    import asyncio
    import ml.paper_search as S
    calls, sleeps = [], []

    class Resp:
        status_code = status
        text = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'

    class Client:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, *a, **k):
            calls.append(1)
            return Resp()

    async def fake_sleep(s):
        sleeps.append(s)
    monkeypatch.setattr(S.httpx, "AsyncClient", Client)
    monkeypatch.setattr(S.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(S, "_arxiv", {"last": 0.0, "paused_until": 0.0, "lock": None})
    return S, calls, sleeps


def test_arxiv_requests_are_spaced_per_api_terms(monkeypatch):
    import asyncio
    S, calls, sleeps = _fake_arxiv(monkeypatch, 200)

    async def two():
        await S._arxiv_fetch("all:x", True, 3, 10.0)
        await S._arxiv_fetch("all:y", True, 3, 10.0)
    asyncio.run(two())
    assert len(calls) == 2 and sleeps and sleeps[0] > 2.5      # waited ~3 s before the 2nd request


def test_arxiv_refusal_pauses_live_search(monkeypatch):
    import asyncio
    S, calls, _ = _fake_arxiv(monkeypatch, 403)
    assert asyncio.run(S._arxiv_fetch("all:x", True, 3, 10.0)) is None
    assert not S.arxiv_available()
    assert asyncio.run(S._arxiv_fetch("all:y", True, 3, 10.0)) is None
    assert len(calls) == 1                                       # no second request while paused


# ── PDF chunking rules ───────────────────────────────────────────────────────

def test_section_heading_accepts_real_headings():
    assert _section_heading("1 Introduction") == "1 Introduction"
    assert _section_heading("3.2 Cross-modal Fusion") == "3.2 Cross-modal Fusion"
    assert _section_heading("9\nOpen Challenges, Limitations, and Future Directions") == \
        "9 Open Challenges, Limitations, and Future Directions"   # number on its own line
    assert _section_heading("References") == "References"
    assert _section_heading("Appendix A") == "Appendix A"


def test_section_heading_rejects_figure_text_and_paragraphs():
    assert _section_heading("Video Clip") is None                       # figure label
    assert _section_heading("Generate a video: a small bird") is None
    assert _section_heading("A large body of work has studied this.") is None
    assert _section_heading("We propose a method.\nIt works.\nThird line.") is None


def test_section_heading_rejects_toc_lines_and_table_headers():
    assert _section_heading("10 Conclusion 56") is None                  # ToC: title + page no.
    assert _section_heading("Methodology") == "Methodology"              # fine before numbering
    assert _section_heading("Methodology", numbered_doc=True) is None    # table column header
    assert _section_heading("References", numbered_doc=True) == "References"
    assert _section_heading("Appendix A", numbered_doc=True) == "Appendix A"
    assert _section_heading("A ELLSA") is None                           # figure text, page 4
    assert _section_heading("A Proofs", after_refs=True) == "A Proofs"   # real appendix
    assert _section_heading("Abstract") == "Abstract"                    # starts with "A " too
    assert _section_heading("4. Physical causal", min_top=9) is None     # list item in section 9
    assert _section_heading("9.6 Interactive and Responsible AVI", min_top=9) is not None
    assert _section_heading("4 Methods", numbered_doc=True) == "4 Methods"


def test_reference_entry_detection():
    assert _is_reference_entry("[655] Pinci Yang, Xin Wang, Xuguang Duan. Avqa: A dataset. ACM MM, 2022.")
    long_authors = "[81] " + ", ".join(f"Author{i} Name" for i in range(40)) + ". Title. 2021."
    assert _is_reference_entry(long_authors)                             # year far from the start
    assert not _is_reference_entry("[12] showed that fusion helps")      # in-text citation
    assert not _is_reference_entry("Audio-visual fusion was studied in 2023 by many groups, e.g. [3].")


# ── Planner fallbacks ────────────────────────────────────────────────────────

def test_detect_intent_weighted():
    assert detect_intent("implement a retrieval-memory module in PyTorch") == "implement"
    assert detect_intent("what is the loss function") == "formula"
    assert detect_intent("tell me more") == "discuss"


def test_heuristic_global_routes_score_questions_to_sql():
    assert _heuristic_global("What hidden gems did the Sentinel find?")["structured"] == "hidden_gems"
    assert _heuristic_global("what's overhyped this week")["structured"] == "overhyped"
    p = _heuristic_global("latest papers on speculative decoding")
    assert p["needs_live_arxiv"] and p["intent"] == "latest" and p["arxiv_keywords"]


def test_plan_deep_strips_paper_title(monkeypatch):
    import asyncio
    import agents.planner as planner

    async def fake_chat_json(*a, **k):
        return {"intent": "explain", "strategy": "parallel", "_provider": "groq",
                "sub_questions": ["definition of AVQA in Audio-Visual Intelligence in Large Foundation Models",
                                  'fusion design in "Audio-Visual Intelligence in Large Foundation Models"']}
    monkeypatch.setattr(planner, "chat_json", fake_chat_json)
    plan = asyncio.run(planner.plan_deep("q", [], "Audio-Visual Intelligence in Large Foundation Models"))
    assert plan["sub_questions"] == ["definition of AVQA", "fusion design"]
    assert plan["planner"] == "groq"


def test_strip_title_never_damages_words():
    from agents.planner import strip_title
    # regression: a one-letter title once deleted every "t" from the sub-question
    assert strip_title("dataset used by strongest baseline", "T") == "dataset used by strongest baseline"
    assert strip_title("attention in Transformers Explained", "Transformers Explained Simply") == \
        "attention in Transformers Explained"                  # partial title: untouched
    assert strip_title("fusion design of the paper Audio-Visual Intelligence in Large Foundation Models",
                       "Audio-Visual Intelligence in Large Foundation Models") == "fusion design"


def test_planner_unavailable_falls_back_to_rules(monkeypatch):
    import asyncio
    import agents.planner as planner

    async def none_json(*a, **k):
        return None
    monkeypatch.setattr(planner, "chat_json", none_json)
    plan = asyncio.run(planner.plan_deep("implement the loss in PyTorch", [], "T"))
    assert plan == {"intent": "implement", "strategy": "single",
                    "sub_questions": ["implement the loss in PyTorch"], "planner": "heuristic"}


def test_topic_query_keeps_topic_drops_constraints():
    from ml.paper_search import topic_query
    assert topic_query("Which recent papers reduce LLM inference cost, and which of them are production-ready?") \
        == "reduce LLM inference cost"
    assert topic_query("latest papers on speculative decoding") == "speculative decoding"
    assert topic_query("Compare LoRA and QLoRA for fine-tuning on one GPU") == "Compare LoRA QLoRA fine-tuning one GPU"
    assert topic_query("what's new this week?") == "what's new this week?"     # nothing left → unchanged


def test_global_plan_grounding():
    from agents.planner import _ground_global
    carried = {"structured": "overhyped", "domain": "LLM", "needs_live_arxiv": True}
    p = _ground_global(dict(carried), "what's overhyped this week?")
    assert p["domain"] == "" and p["needs_live_arxiv"] is False        # topic from history dropped
    assert _ground_global(dict(carried), "overhyped LLMs?")["domain"] == "LLM"
    assert _ground_global({"structured": "none", "domain": "Fine-tuning", "needs_live_arxiv": True},
                          "best fine tuning papers")["domain"] == "Fine-tuning"
    assert _ground_global({"structured": "none", "domain": "RL", "needs_live_arxiv": False},
                          "world models")["domain"] == ""                 # "rl" inside "world" is not a match


def test_score_lists_only_for_topicless_questions():
    from agents.planner import _ground_global, topic_words
    assert topic_words("What hidden gems did the Sentinel find?") == []
    assert topic_words("overhyped papers in Vision") == []
    assert topic_words("hidden gems in speculative decoding") == ["speculative", "decoding"]
    p = _ground_global({"structured": "top_scored", "domain": "LLM", "needs_live_arxiv": False, "intent": "recommend"},
                       "Which recent papers reduce LLM inference cost, and which are production-ready?")
    assert p["structured"] == "none"                      # topic question → retrieval, ordered by score
    q = _ground_global({"structured": "overhyped", "domain": "Vision", "needs_live_arxiv": False,
                        "intent": "off_topic"}, "overhyped papers in Vision")
    assert q["structured"] == "overhyped" and q["domain"] == "Vision" and q["intent"] != "off_topic"


def test_cited_keeps_only_papers_named_in_answer():
    from agents.rag import _cited
    cits = [{"id": "2305.14314", "title": "QLoRA: Efficient Finetuning of Quantized LLMs"},
            {"id": "2605.03724", "title": "Some unrelated retrieved paper"}]
    assert [c["id"] for c in _cited(cits, "QLoRA (arXiv:2305.14314) fits 65B on one GPU.")] == ["2305.14314"]
    assert len(_cited(cits, "I found nothing relevant.")) == 2


def test_clean_plan_caps_and_falls_back():
    p = _clean({"strategy": "parallel", "sub_questions": ["a", " ", "b", "c", "d"]}, "q")
    assert p["sub_questions"] == ["a", "b", "c"]
    assert _clean({"strategy": "single", "sub_questions": []}, "q")["sub_questions"] == ["q"]
    assert _clean({"strategy": "single", "sub_questions": ["x", "y"]}, "q")["sub_questions"] == ["x"]

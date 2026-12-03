"""
Paper2Signal — Central Configuration
All tunables live here. Nothing is hardcoded in business logic.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from typing import List
from pathlib import Path

ROOT = Path(__file__).parent.parent


class Settings(BaseSettings):

    # ── App ──────────────────────────────────────────────────────────
    APP_NAME: str = "Paper2Signal"
    ENV: str = Field(default="development")
    LOG_LEVEL: str = "INFO"
    SQL_ECHO: bool = False          # True → log every SQL statement (debugging only)

    # ── Database ─────────────────────────────────────────────────────
    DATABASE_URL: str = Field(default="sqlite+aiosqlite:///./papersignal.db")
    CHROMA_PATH: str = Field(default=str(ROOT / "data" / "chroma"))
    CHROMA_COLLECTION: str = "papers"

    # ── ArXiv Scraper ────────────────────────────────────────────────
    ARXIV_CATEGORIES: List[str] = Field(
        default=["cs.AI", "cs.LG", "cs.CL", "cs.CV", "stat.ML"]
    )
    ARXIV_MAX_RESULTS: int = 100
    ARXIV_POLL_HOURS: int = 6
    ARXIV_DAYS_BACK: int = 7

    # ── Embeddings ───────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32

    # ── Clustering ───────────────────────────────────────────────────
    HDBSCAN_MIN_CLUSTER_SIZE: int = 3
    HDBSCAN_MIN_SAMPLES: int = 2
    UMAP_N_COMPONENTS: int = 5
    UMAP_N_NEIGHBORS: int = 10

    # ── Velocity Scoring ─────────────────────────────────────────────
    GITHUB_TOKEN: str = ""
    VELOCITY_WINDOW_DAYS: int = 7
    VELOCITY_STAR_WEIGHT: float = 0.6
    VELOCITY_CITATION_WEIGHT: float = 0.4

    # ── LLMs ─────────────────────────────────────────────────────────
    GROQ_API_KEY: str = Field(default="")
    OPENAI_API_KEY: str = Field(default="")

    # Agent 1 & 3 — fast tasks
    GROQ_FAST_MODEL: str = "openai/gpt-oss-120b"
    # Lighter fallback if 120b is unavailable
    GROQ_FALLBACK_MODEL: str = "openai/gpt-oss-20b"
    # Fallback / RAG generation model — gpt-6-luna: cheaper and larger
    # context than gpt-4o-mini ($0.10/$0.50 per 1M tokens vs $0.15/$0.60),
    # positioned by OpenAI for high-volume chat/classification workloads.
    OPENAI_FALLBACK_MODEL: str = "gpt-6-luna"

    LLM_MAX_TOKENS: int = 1024
    RAG_TOP_K: int = 5

    # ── RAG chat (global + deep paper chat) ──────────────────────────
    # gpt-6-luna: $0.10/$0.50 per 1M tokens, 1M context, structured outputs,
    # reasoning_effort none|low|medium|high. Planning runs at "none" (fast);
    # answers at "low", which is enough to keep generated code consistent.
    OPENAI_CHAT_MODEL: str = "gpt-6-luna"
    RERANK_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-4-v2"
    RAG_PLANNER_PROVIDER: str = "groq"       # "groq" (faster) or "openai" (better at dependent questions)
    RAG_PLANNER_TIMEOUT_S: float = 6.0       # planner slower than this → heuristic plan
    RAG_ARXIV_TIMEOUT_S: float = 6.0         # live ArXiv slower than this → skip it
    RAG_MAX_TOKENS_ANSWER: int = 2000        # explain / results / compare / discuss
    RAG_MAX_TOKENS_CODE: int = 8000          # implement intent (reasoning tokens count too)
    RAG_CONTEXT_CHAR_BUDGET: int = 24000     # ~6k tokens of retrieved evidence per answer

    # ── DeepSeek — direct API (Agent 2 reasoning, preferred over HF router) ──
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_MODEL: str = "deepseek-flash"

    # ── HuggingFace Models ────────────────────────────────────────────
    HF_API_KEY: str = ""
    # Agent 2 fallback — DeepSeek-R1 reasoning via HF router (used only if
    # DEEPSEEK_API_KEY is unset or the direct API call fails)
    HF_REASONING_MODEL: str = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B:nscale"
    # Hype detector — GRPO fine-tuned model
    HF_HYPE_MODEL: str = "shau1905/papersignal-hype-detector"

    # ── PageIndex — deep paper chat ───────────────────────────────────
    # Get key at: pageindex.ai
    # Used for: full PDF indexing + reasoning-based chat
    PAGEINDEX_API_KEY: str = ""

    # ── API ───────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_RELOAD: bool = False

    class Config:
        env_file = str(ROOT / ".env")
        env_file_encoding = "utf-8"
        case_sensitive = True


settings = Settings()
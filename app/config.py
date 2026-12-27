"""All settings, read from environment variables so docker-compose can override them."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class Settings:
    def __init__(self) -> None:
        self.data_dir = Path(os.getenv("DATA_DIR", ROOT / "data"))
        self.db_path = os.getenv("DB_PATH", str(ROOT / "var" / "ops.db"))
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("MODEL", "granite4.1:3b")
        # Only sent when set: models without a thinking mode do not need it.
        self.think = {"true": True, "false": False}.get(os.getenv("MODEL_THINK", "").lower())
        self.num_ctx = int(os.getenv("NUM_CTX", "8192"))
        self.num_predict = int(os.getenv("NUM_PREDICT", "400"))
        self.llm_timeout_s = float(os.getenv("LLM_TIMEOUT_S", "300"))
        self.max_steps = int(os.getenv("MAX_STEPS", "6"))
        self.max_repairs = int(os.getenv("MAX_REPAIRS", "1"))
        self.history_tokens = int(os.getenv("HISTORY_TOKENS", "1500"))

"""Runtime settings. Secrets are read from environment or a local .env file."""
from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    docs_path: Path = Path(os.getenv("DOCUMENTATION_PATH", ROOT / "data" / "documentation.json"))
    database_path: Path = Path(os.getenv("DATABASE_PATH", ROOT / "storage" / "decisions.sqlite3"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", ROOT / "evaluation" / "results"))
    confidence_threshold: float = _float("CONFIDENCE_THRESHOLD", 0.60)
    retrieval_min_score: float = _float("RETRIEVAL_MIN_SCORE", 0.08)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    model_name: str = os.getenv("MODEL_NAME", "meta-llama/llama-3.1-8b-instruct")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "").strip()
    openrouter_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1/chat/completions")
    request_timeout_seconds: float = _float("MODEL_TIMEOUT_SECONDS", 12.0)

    def __post_init__(self) -> None:
        for name in ("docs_path", "database_path", "output_dir"):
            value = Path(getattr(self, name))
            if not value.is_absolute():
                object.__setattr__(self, name, self.root / value)

    @property
    def model_enabled(self) -> bool:
        return bool(self.openrouter_api_key)

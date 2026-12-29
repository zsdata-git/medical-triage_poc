"""Journalisation structurée des interactions avec l'API."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "api_interactions.jsonl"

logger = logging.getLogger("medical_triage")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def log_interaction(
    request_id: str,
    model: str,
    language: str,
    status: str,
    latency_seconds: float,
    urgency: str | None = None,
    schema_valid: bool | None = None,
    error_type: str | None = None,
) -> None:
    """Enregistre les métadonnées techniques d'une interaction."""

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "model": model,
        "language": language,
        "status": status,
        "latency_seconds": round(latency_seconds, 4),
        "urgency": urgency,
        "schema_valid": schema_valid,
        "error_type": error_type,
    }

    logger.info(json.dumps(event, ensure_ascii=False))
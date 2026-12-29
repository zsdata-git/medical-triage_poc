"""Configuration du service de triage médical."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Informations sur l'API
API_TITLE = "Medical Triage API - CHSA"
API_VERSION = "1.0.0"

# Serveur d'inférence vLLM
VLLM_BASE_URL = os.getenv(
    "VLLM_BASE_URL",
    "http://localhost:8001/v1",
).rstrip("/")

VLLM_API_KEY = os.getenv("VLLM_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "medical-triage")

# Paramètres de génération
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.0
REQUEST_TIMEOUT = 120.0

# Journalisation
LOG_DIR = PROJECT_ROOT / "logs"
AUDIT_LOG_PATH = LOG_DIR / "triage_audit.jsonl"

# Schéma de réponse
TRIAGE_CONFIG_PATH = PROJECT_ROOT / "configs" / "triage_config.json"

with TRIAGE_CONFIG_PATH.open(encoding="utf-8") as file:
    TRIAGE_CONFIG = json.load(file)

SYSTEM_PROMPTS = TRIAGE_CONFIG["system_prompts"]
RESPONSE_SCHEMA = TRIAGE_CONFIG["response_schema"]
URGENCY_LEVELS = TRIAGE_CONFIG["urgency_levels"]
SUPPORTED_LANGUAGES = TRIAGE_CONFIG["supported_languages"]
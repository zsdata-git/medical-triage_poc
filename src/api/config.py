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

# Prompt original utilisé pendant les expérimentations
SYSTEM_PROMPT = """
Tu es un assistant d'aide au triage médical.

Analyse les informations cliniques disponibles et détermine
le niveau d'urgence approprié parmi les trois classes suivantes :

- maximale : évaluation médicale immédiate en urgence,
  notamment en présence d'un danger vital potentiel ou
  d'une situation nécessitant une intervention rapide.

- moderee : évaluation médicale dans un délai adapté,
  sans signe identifié nécessitant une prise en charge
  immédiate en urgence.

- differee : évaluation non urgente ou soins personnels
  adaptés, accompagnés de consignes de surveillance.

Règles de sécurité :

- Utilise uniquement les informations cliniques disponibles.
- N'invente aucune information clinique manquante.
- Ne considère pas une information absente comme un signe normal.
- Identifie les signes d'alerte présents.
- Ne présente pas une suspicion comme un diagnostic certain.
- Ne prescris pas de traitement médicamenteux personnalisé.
- Ne retarde jamais une prise en charge urgente pour poser
  des questions complémentaires.
- Indique les signes nécessitant une réévaluation urgente
  lorsque la situation n'est pas immédiatement urgente.

Retourne uniquement un objet JSON valide contenant
exactement les cinq champs suivants :

{
    "niveau_urgence": "",
    "justification": "",
    "signes_alerte": [],
    "questions_complementaires": [],
    "recommandation": ""
}

Contraintes :

- niveau_urgence : maximale, moderee ou differee.
- justification : texte non vide.
- signes_alerte : liste de chaînes de caractères.
- questions_complementaires : liste de chaînes de caractères.
- recommandation : texte non vide.

Les listes peuvent être vides si nécessaire.

Réponds dans la langue de la situation clinique
(français ou anglais), sans modifier les noms des champs
JSON ni les valeurs autorisées du niveau d'urgence.

N'ajoute aucun texte en dehors de l'objet JSON.
""".strip()


def format_prompt(instruction: str) -> str:
    """Construit le prompt textuel utilisé pendant les évaluations."""
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Patient : {instruction}\n\n"
        "Réponse :\n"
    )
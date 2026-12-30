"""Tests automatisés de l'API de triage médical."""
import asyncio
import httpx

from src.api.config import format_prompt
from src.api.inference import VLLMClient

import json

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, inference_client
from src.api.inference import InferenceError


TEST_API_KEY = "test-api-key"
HEADERS = {"X-API-Key": TEST_API_KEY}

VALID_REQUEST = {
    "instruction": "Situation clinique fictive.",
    "language": "fr",
}

VALID_RESPONSE = {
    "niveau_urgence": "moderee",
    "justification": "Justification fictive.",
    "signes_alerte": [],
    "questions_complementaires": [
        "Depuis combien de temps ?"
    ],
    "recommandation": "Recommandation fictive.",
}


@pytest.fixture
def client(monkeypatch):
    """Configure un client de test avec une clé fictive."""

    monkeypatch.setenv("TRIAGE_API_KEY", TEST_API_KEY)

    with TestClient(app) as test_client:
        yield test_client


# 1. Disponibilité de l'API

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# 2. Authentification

def test_missing_api_key(client):
    response = client.post(
        "/triage",
        json=VALID_REQUEST,
    )

    assert response.status_code == 401


def test_invalid_api_key(client):
    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers={"X-API-Key": "invalid"},
    )

    assert response.status_code == 401


# 3. Informations sur le modèle

def test_model_info(client):
    response = client.get(
        "/model/info",
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["inference_engine"] == "vLLM"
    assert response.json()["clinically_validated"] is False


# 4. Disponibilité du moteur d'inférence

@pytest.mark.parametrize(
    "ready, expected_status",
    [(True, 200), (False, 503)],
)
def test_readiness(
    client, monkeypatch, ready, expected_status
):
    async def mock_ready():
        return ready

    monkeypatch.setattr(
        inference_client, "is_ready", mock_ready
    )

    response = client.get("/ready", headers=HEADERS)

    assert response.status_code == expected_status


# 5. Validation des entrées

@pytest.mark.parametrize(
    "payload",
    [
        {"instruction": "", "language": "fr"},
        {"instruction": "   ", "language": "fr"},
        {"instruction": "Test", "language": "es"},
        {"language": "fr"},
        {"instruction": "a" * 4001, "language": "fr"},
    ],
)
def test_invalid_request(client, payload):
    response = client.post(
        "/triage",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 422


# 6. Réponse valide du modèle

def test_successful_triage(client, monkeypatch):
    async def mock_generate(instruction, language):
        return json.dumps(VALID_RESPONSE)

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert response.json() == VALID_RESPONSE
    assert "X-Request-ID" in response.headers


# 7. Réponses invalides du modèle

@pytest.mark.parametrize(
    "raw_response",
    [
        "Réponse non JSON",
        "{}",
        json.dumps({
            **VALID_RESPONSE,
            "niveau_urgence": "inconnu",
        }),
    ],
)
def test_invalid_model_response(
    client, monkeypatch, raw_response
):
    async def mock_generate(instruction, language):
        return raw_response

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers=HEADERS,
    )

    assert response.status_code == 502


# 8. Indisponibilité du moteur d'inférence

def test_inference_unavailable(client, monkeypatch):
    async def mock_generate(instruction, language):
        raise InferenceError("Erreur simulée")

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers=HEADERS,
    )

    assert response.status_code == 503


# 9. Questionnaire adaptatif

def test_follow_up_answers(client, monkeypatch):
    captured = {}

    async def mock_generate(instruction, language):
        captured["instruction"] = instruction
        return json.dumps(VALID_RESPONSE)

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    payload = {
        **VALID_REQUEST,
        "follow_up_answers": [
            {
                "question": "Depuis combien de temps ?",
                "answer": "Deux heures.",
            }
        ],
    }

    response = client.post(
        "/triage",
        json=payload,
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert "Deux heures." in captured["instruction"]
    assert VALID_REQUEST["instruction"] in captured["instruction"]


# 10. Garde-fou en cas d'urgence maximale

def test_maximal_urgency_safety(client, monkeypatch):
    async def mock_generate(instruction, language):
        return json.dumps({
            **VALID_RESPONSE,
            "niveau_urgence": "maximale",
        })

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert response.json()["niveau_urgence"] == "maximale"
    assert response.json()["questions_complementaires"] == []


# 11. Prise en charge de l'anglais

def test_english_request(client, monkeypatch):
    captured = {}

    async def mock_generate(instruction, language):
        captured["language"] = language
        return json.dumps(VALID_RESPONSE)

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    response = client.post(
        "/triage",
        json={
            "instruction": "Fictional clinical situation.",
            "language": "en",
        },
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert captured["language"] == "en"


# 12. Journalisation des interactions

def test_audit_logging(client, monkeypatch):
    events = []

    async def mock_generate(instruction, language):
        return json.dumps(VALID_RESPONSE)

    def mock_log_interaction(**kwargs):
        events.append(kwargs)

    monkeypatch.setattr(
        inference_client, "generate", mock_generate
    )

    monkeypatch.setattr(
        "src.api.main.log_interaction",
        mock_log_interaction,
    )

    response = client.post(
        "/triage",
        json=VALID_REQUEST,
        headers=HEADERS,
    )

    assert response.status_code == 200
    assert len(events) == 1
    assert events[0]["status"] == "success"
    assert events[0]["schema_valid"] is True
    assert events[0]["request_id"] == response.headers["X-Request-ID"]
    assert "instruction" not in events[0]

# 13. Communication HTTP avec vLLM

def test_vllm_completion_request(monkeypatch):
    client = VLLMClient()
    client.base_url = "http://localhost:8003/v1"
    client.model = "medical-triage"
    client.api_key = "test-vllm-key"

    instruction = "Situation clinique fictive."

    def mock_handler(request):
        payload = json.loads(request.content)

        assert request.method == "POST"
        assert request.url.path == "/v1/completions"
        assert payload["model"] == "medical-triage"
        assert payload["prompt"] == format_prompt(instruction)
        assert payload["temperature"] == 0.0
        assert payload["max_tokens"] == 512
        assert "messages" not in payload
        assert request.headers["Authorization"] == "Bearer test-vllm-key"

        return httpx.Response(
            200,
            json={
                "choices": [
                    {"text": json.dumps(VALID_RESPONSE)}
                ]
            },
        )

    transport = httpx.MockTransport(mock_handler)
    original_client = httpx.AsyncClient

    def mock_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return original_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_async_client)

    result = asyncio.run(
        client.generate(instruction, language="fr")
    )

    assert json.loads(result) == VALID_RESPONSE
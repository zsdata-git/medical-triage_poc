"""API REST du POC de triage médical CHSA."""

import os
import secrets
import time
from uuid import uuid4

from fastapi import Request
from fastapi import Depends, FastAPI, HTTPException, Response, Security
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from src.api.config import API_TITLE, API_VERSION
from src.api.schemas import (
    HealthResponse,
    TriageRequest,
    TriageResponse,
)
from src.api.inference import VLLMClient, InferenceError
from src.api.logger import log_interaction


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "POC expérimental d'aide au triage médical. "
        "Non validé cliniquement. "
        "Utilisation réservée aux situations fictives. "
        "Ne remplace pas un professionnel de santé."
    ),
)

inference_client = VLLMClient()

@app.middleware("http")
async def log_rejected_requests(request: Request, call_next):
    """Journalise les requêtes de triage rejetées avant l'inférence."""

    start = time.perf_counter()
    response = await call_next(request)

    if (
        request.url.path == "/triage"
        and request.method == "POST"
        and response.status_code in (401, 422)
    ):
        request_id = str(uuid4())

        error_types = {
            401: "authentication_error",
            422: "request_validation_error",
        }

        log_interaction(
            request_id=request_id,
            model=inference_client.model,
            language="unknown",
            status="error",
            latency_seconds=time.perf_counter() - start,
            error_type=error_types[response.status_code],
        )

        response.headers["X-Request-ID"] = request_id

    return response

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
)


def verify_api_key(
    api_key: str | None = Security(api_key_header),
) -> None:
    """Vérifie la clé d'accès à l'API."""

    expected_key = os.getenv("TRIAGE_API_KEY", "")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Authentification non configurée.",
        )

    if not api_key or not secrets.compare_digest(
        api_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Clé API absente ou invalide.",
        )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Monitoring"],
)
async def health():
    """Vérifie que l'API métier est opérationnelle."""

    return HealthResponse(
        status="ok",
        version=API_VERSION,
    )

@app.get(
    "/ready",
    tags=["Monitoring"],
    dependencies=[Depends(verify_api_key)],
)
async def readiness():
    """Vérifie la disponibilité du modèle attendu."""

    if not await inference_client.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Modèle d'inférence indisponible.",
        )

    return {
        "status": "ready",
        "model": inference_client.model,
    }


@app.get(
    "/model/info",
    tags=["Monitoring"],
    dependencies=[Depends(verify_api_key)],
)
async def model_info():
    """Retourne la configuration du modèle attendu."""

    return {
        "model_version": "M2",
        "base_model": "Qwen3-1.7B-Base",
        "training": "SFT-QLoRA + DPO",
        "served_model": inference_client.model,
        "inference_engine": "vLLM",
        "clinically_validated": False,
    }


@app.post(
    "/triage",
    response_model=TriageResponse,
    tags=["Triage"],
    dependencies=[Depends(verify_api_key)],
)
async def triage(
    request: TriageRequest,
    response: Response,
):
    """Analyse une situation clinique fictive."""

    request_id = str(uuid4())
    start = time.perf_counter()

    response.headers["X-Request-ID"] = request_id

    instruction = request.instruction

    if request.follow_up_answers:
        heading = (
            "Informations complémentaires :"
            if request.language == "fr"
            else "Additional information:"
        )

        additional_information = "\n".join(
            f"- {item.question}: {item.answer}"
            for item in request.follow_up_answers
        )

        instruction = (
            f"{instruction}\n\n"
            f"{heading}\n"
            f"{additional_information}"
        )

    try:
        raw_response = await inference_client.generate(
            instruction=instruction,
            language=request.language,
        )

        result = TriageResponse.model_validate_json(
            raw_response
        )

    except InferenceError:

        log_interaction(
            request_id=request_id,
            model=inference_client.model,
            language=request.language,
            status="error",
            latency_seconds=time.perf_counter() - start,
            error_type="inference_error",
        )

        raise HTTPException(
            status_code=503,
            detail="Serveur d'inférence indisponible.",
            headers={"X-Request-ID": request_id},
        )

    except ValidationError:

        log_interaction(
            request_id=request_id,
            model=inference_client.model,
            language=request.language,
            status="error",
            latency_seconds=time.perf_counter() - start,
            schema_valid=False,
            error_type="invalid_model_response",
        )

        raise HTTPException(
            status_code=502,
            detail="Réponse du modèle non conforme.",
            headers={"X-Request-ID": request_id},
        )

    # Ne pas prolonger le questionnaire en cas d'urgence maximale.
    if result.niveau_urgence == "maximale":
        result.questions_complementaires = []

    log_interaction(
        request_id=request_id,
        model=inference_client.model,
        language=request.language,
        status="success",
        latency_seconds=time.perf_counter() - start,
        urgency=result.niveau_urgence,
        schema_valid=True,
    )

    return result
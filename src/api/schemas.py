"""Schémas de validation des entrées et sorties de l'API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class FollowUpAnswer(BaseModel):
    """Réponse à une question complémentaire."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(min_length=1, max_length=1000)


class TriageRequest(BaseModel):
    """Informations cliniques transmises au service."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    instruction: str = Field(
        min_length=1,
        max_length=4000,
        description="Description de la situation clinique.",
    )

    language: Literal["fr", "en"] = Field(
        default="fr",
        description="Langue de la réponse.",
    )

    follow_up_answers: list[FollowUpAnswer] = Field(
        default_factory=list,
        max_length=10,
        description="Réponses aux questions complémentaires.",
    )


class TriageResponse(BaseModel):
    """Réponse structurée du modèle de triage."""

    model_config = ConfigDict(extra="forbid")

    niveau_urgence: Literal[
        "maximale",
        "moderee",
        "differee",
    ]

    justification: str = Field(min_length=1)
    signes_alerte: list[str]
    questions_complementaires: list[str]
    recommandation: str = Field(min_length=1)


class HealthResponse(BaseModel):
    """État du service API."""

    status: Literal["ok"]
    version: str
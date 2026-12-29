"""Client HTTP pour communiquer avec le serveur vLLM."""

import os

import httpx
from dotenv import load_dotenv

from src.api.config import SYSTEM_PROMPTS

load_dotenv()


class InferenceError(RuntimeError):
    """Erreur lors de l'inférence du modèle."""


class VLLMClient:
    def __init__(self):
        self.base_url = os.getenv(
            "VLLM_BASE_URL",
            "http://localhost:8001/v1",
        ).rstrip("/")

        self.model = os.getenv(
            "VLLM_MODEL",
            "medical-triage",
        )

        self.api_key = os.getenv("VLLM_API_KEY", "")
        self.timeout = float(os.getenv("VLLM_TIMEOUT", "60"))

    async def generate(
        self,
        instruction: str,
        language: str = "fr",
    ) -> str:

        headers = {}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPTS[language],
                },
                {
                    "role": "user",
                    "content": instruction,
                },
            ],
            "temperature": 0.0,
            "max_tokens": 512,
        }

        try:
            async with httpx.AsyncClient(
                timeout=self.timeout
            ) as client:

                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                )

                response.raise_for_status()

                result = response.json()
                content = result["choices"][0]["message"]["content"]

                if not isinstance(content, str) or not content.strip():
                    raise InferenceError("Réponse du modèle vide ou invalide.")

                return content

        except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as exc:
            raise InferenceError(
                "Échec de la communication avec le serveur vLLM."
            ) from exc

    async def is_ready(self) -> bool:
        """Vérifie que le modèle attendu est annoncé par vLLM."""

        headers = {}

        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(
                    f"{self.base_url}/models",
                    headers=headers,
                )

                response.raise_for_status()

                models = response.json()["data"]

                return any(
                    model["id"] == self.model
                    for model in models
                )

        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return False
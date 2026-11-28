
import math
from typing import Any, Sequence

from trodn_core.retrieval.embeddings import Embedding


_MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbeddingProvider:
    """Embedding provider backed by the OpenAI Embeddings API."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        dimensions: int | None = None,
        batch_size: int = 32,
        client: Any | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must not be empty")

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        if dimensions is not None and dimensions < 1:
            raise ValueError("dimensions must be >= 1")

        if dimensions is not None and model == "text-embedding-ada-002":
            raise ValueError(
                "Custom dimensions are not supported by text-embedding-ada-002"
            )

        resolved_dimensions = dimensions or _MODEL_DIMENSIONS.get(model)

        if resolved_dimensions is None:
            raise ValueError(
                "dimensions must be provided for models with unknown dimensions"
            )

        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "OpenAI is required. Install it with: "
                    "uv add openai"
                ) from exc

            client = OpenAI()

        self._client = client
        self._model = model
        self._dimensions = resolved_dimensions
        self._batch_size = batch_size

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model

    @property
    def model_version(self) -> str | None:
        return None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_query(self, text: str) -> Embedding:
        """Generate an embedding for a single query."""

        self._validate_text(text)
        return self._embed_batch([text])[0]

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> tuple[Embedding, ...]:
        """Generate embeddings for a batch of documents."""

        if not texts:
            return ()

        for text in texts:
            self._validate_text(text)

        embeddings: list[Embedding] = []

        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            embeddings.extend(self._embed_batch(batch))

        return tuple(embeddings)

    def _embed_batch(
        self,
        texts: Sequence[str],
    ) -> tuple[Embedding, ...]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "input": list(texts),
        }

        if self._model.startswith("text-embedding-3-"):
            kwargs["dimensions"] = self._dimensions

        response = self._client.embeddings.create(**kwargs)

        data = sorted(response.data, key=lambda item: item.index)

        if len(data) != len(texts):
            raise ValueError(
                "OpenAI returned an unexpected number of embeddings"
            )

        return tuple(
            self._validate_vector(item.embedding)
            for item in data
        )

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding text must not be empty")

    def _validate_vector(self, vector: Any) -> Embedding:
        values = tuple(float(value) for value in vector)

        if len(values) != self._dimensions:
            raise ValueError(
                "Embedding dimensions do not match configured dimensions"
            )

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite")

        return values

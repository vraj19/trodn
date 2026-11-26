import math
from typing import Any, Sequence

from trodn_core.retrieval.embeddings import Embedding


class SentenceTransformersEmbeddingProvider:
    """Local embedding provider backed by Sentence Transformers."""

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        *,
        batch_size: int = 32,
        device: str | None = None,
        model_instance: Any | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self._model_name = model
        self._batch_size = batch_size

        if model_instance is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Sentence Transformers is required. "
                    "Install it with: uv pip install sentence-transformers"
                ) from exc

            model_instance = SentenceTransformer(model, device=device)

        self._model = model_instance

        dimensions = self._model.get_embedding_dimension()
        if dimensions is None or dimensions < 1:
            raise ValueError("Model must expose a valid embedding dimension")

        self._dimensions = int(dimensions)

    @property
    def provider(self) -> str:
        return "sentence-transformers"

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str | None:
        return None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_query(self, text: str) -> Embedding:
        """Generate an embedding for a single query."""

        self._validate_text(text)

        result = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        return self._validate_vector(result)

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> tuple[Embedding, ...]:
        """Generate embeddings for a batch of documents."""

        if not texts:
            return ()

        for text in texts:
            self._validate_text(text)

        results = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        vectors = results.tolist()

        if len(vectors) != len(texts):
            raise ValueError("Model returned an unexpected number of embeddings")

        return tuple(self._validate_vector(vector) for vector in vectors)

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding text must not be empty")

    def _validate_vector(self, vector: Any) -> Embedding:
        values = tuple(float(value) for value in vector)

        if len(values) != self._dimensions:
            raise ValueError("Embedding dimensions do not match model dimensions")

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Embedding values must be finite")

        return values
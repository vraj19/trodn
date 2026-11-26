
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, Sequence


Embedding = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class StoredEmbedding:
    """Persisted embedding for a procedure version."""

    procedure_version_id: str
    vector: Embedding
    provider: str
    model: str
    model_version: str | None
    dimensions: int
    created_at: datetime

    def __post_init__(self) -> None:
        vector = tuple(float(value) for value in self.vector)
        object.__setattr__(self, "vector", vector)

        if not self.procedure_version_id.strip():
            raise ValueError("procedure_version_id must not be empty")

        if not self.provider.strip():
            raise ValueError("provider must not be empty")

        if not self.model.strip():
            raise ValueError("model must not be empty")

        if self.dimensions < 1:
            raise ValueError("dimensions must be >= 1")

        if len(vector) != self.dimensions:
            raise ValueError("Embedding dimensions do not match vector length")

        if not all(math.isfinite(value) for value in vector):
            raise ValueError("Embedding values must be finite")

        if (
            not isinstance(self.created_at, datetime)
            or self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")


class EmbeddingProvider(Protocol):
    """Provider-independent embedding generation contract."""

    @property
    def provider(self) -> str:
        ...

    @property
    def model(self) -> str:
        ...

    @property
    def model_version(self) -> str | None:
        ...

    def embed_query(self, text: str) -> Embedding:
        ...

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> tuple[Embedding, ...]:
        ...

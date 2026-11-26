
from datetime import datetime, timezone
from itertools import islice
from typing import Iterable

from trodn_core.procedures.models import ProcedureVersionStatus
from trodn_core.retrieval.embeddings import (
    EmbeddingProvider,
    StoredEmbedding,
)
from trodn_core.retrieval.text import build_procedure_text
from trodn_core.storage.repositories import (
    EmbeddingRepository,
    ProcedureRepository,
)


class ProcedureEmbeddingIndexer:
    """Generate and persist embeddings for eligible procedure versions."""

    INDEXABLE_STATUSES = (
        ProcedureVersionStatus.VALIDATED,
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    def __init__(
        self,
        procedure_repository: ProcedureRepository,
        embedding_repository: EmbeddingRepository,
        embedding_provider: EmbeddingProvider,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        self.procedure_repository = procedure_repository
        self.embedding_repository = embedding_repository
        self.embedding_provider = embedding_provider
        self.batch_size = batch_size

    def index_version(self, version_id: str) -> bool:
        """Index a single eligible procedure version."""

        return bool(self.index_versions((version_id,)))

    def index_versions(
        self,
        version_ids: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Batch-index selected eligible procedure versions."""

        unique_ids = tuple(dict.fromkeys(version_ids))
        pending = []

        for version_id in unique_ids:
            version = self.procedure_repository.get_version(version_id)

            if version is None:
                raise ValueError(
                    f"Procedure version not found: {version_id}"
                )

            if version.status not in self.INDEXABLE_STATUSES:
                raise ValueError(
                    f"Procedure version is not indexable: {version_id}"
                )

            if self.embedding_repository.get(version_id) is not None:
                continue

            procedure = self.procedure_repository.get(version.procedure_id)

            if procedure is None:
                raise ValueError(
                    f"Procedure not found: {version.procedure_id}"
                )

            text = build_procedure_text(procedure, version)
            pending.append((version, text))

        indexed_ids = []

        for batch in self._batches(pending):
            texts = tuple(text for _, text in batch)

            vectors = self.embedding_provider.embed_documents(texts)

            if len(vectors) != len(batch):
                raise ValueError(
                    "Embedding provider returned an unexpected result count"
                )

            embeddings = tuple(
                StoredEmbedding(
                    procedure_version_id=version.id,
                    vector=vector,
                    provider=self.embedding_provider.provider,
                    model=self.embedding_provider.model,
                    model_version=self.embedding_provider.model_version,
                    dimensions=len(vector),
                    created_at=datetime.now(timezone.utc),
                )
                for (version, _), vector in zip(batch, vectors)
            )

            for embedding in embeddings:
                self.embedding_repository.save(embedding)
                indexed_ids.append(embedding.procedure_version_id)

        return tuple(indexed_ids)

    def index_all_eligible_versions(self) -> tuple[str, ...]:
        """Index all validated and under-validation versions."""

        versions = tuple(
            version
            for status in self.INDEXABLE_STATUSES
            for version in self.procedure_repository.get_versions_by_status(
                status
            )
        )

        return self.index_versions(
            tuple(version.id for version in versions)
        )

    def _batches(self, items: list) -> Iterable[list]:
        """Yield batches without loading additional data."""

        iterator = iter(items)

        while batch := list(islice(iterator, self.batch_size)):
            yield batch

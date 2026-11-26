from collections import OrderedDict
from dataclasses import dataclass

import faiss
import numpy as np

from trodn_core.procedures.models import ProcedureVersionStatus
from trodn_core.retrieval.embeddings import (
    Embedding,
    EmbeddingProvider,
)
from trodn_core.storage.repositories import (
    EmbeddingRepository,
    ProcedureRepository,
)


@dataclass(frozen=True, slots=True)
class SemanticMatch:
    """A procedure version ranked by semantic similarity."""

    procedure_version_id: str
    similarity: float


class SemanticMatcher:
    """Search procedure embeddings using validated and matchable FAISS indexes."""

    MATCHABLE_STATUSES = (
        ProcedureVersionStatus.VALIDATED,
        ProcedureVersionStatus.UNDER_VALIDATION,
    )

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        embedding_repository: EmbeddingRepository,
        procedure_repository: ProcedureRepository,
        cache_size: int = 256,
        expected_provider_errors: tuple[type[Exception], ...] = (),
        hnsw_m: int = 32,
        ef_search: int = 64,
    ) -> None:
        if cache_size < 0:
            raise ValueError("cache_size must be >= 0")
        if hnsw_m < 1:
            raise ValueError("hnsw_m must be >= 1")
        if ef_search < 1:
            raise ValueError("ef_search must be >= 1")

        self.embedding_provider = embedding_provider
        self.embedding_repository = embedding_repository
        self.procedure_repository = procedure_repository
        self.cache_size = cache_size
        self.expected_provider_errors = expected_provider_errors
        self.hnsw_m = hnsw_m
        self.ef_search = ef_search

        self._query_cache: OrderedDict[str, Embedding] = OrderedDict()

        self._validated_index: faiss.IndexIDMap2 | None = None
        self._matchable_index: faiss.IndexIDMap2 | None = None

        self._validated_version_ids: dict[int, str] = {}
        self._matchable_version_ids: dict[int, str] = {}

        self._next_id = 0
        self._dimensions: int | None = None
        self._index_loaded = False

    def match(
        self,
        query: str,
        limit: int = 100,
    ) -> tuple[SemanticMatch, ...] | None:
        """
        Search validated procedure versions.

        Intended for agent-facing procedure retrieval.

        Returns None when an explicitly configured provider error occurs.
        """
        return self._search(
            query=query,
            limit=limit,
            index_type="validated",
        )

    def match_candidates(
        self,
        query: str,
        limit: int = 100,
    ) -> tuple[SemanticMatch, ...] | None:
        """
        Search validated and under-validation procedure versions.

        Intended for matching newly extracted procedures against
        existing procedure identities.

        Returns None when an explicitly configured provider error occurs.
        """
        return self._search(
            query=query,
            limit=limit,
            index_type="matchable",
        )

    def refresh(self) -> None:
        """Rebuild both derived FAISS indexes from persisted embeddings."""

        self._validated_index = None
        self._matchable_index = None

        self._validated_version_ids.clear()
        self._matchable_version_ids.clear()

        self._next_id = 0
        self._dimensions = None
        self._index_loaded = False

        self._ensure_indexes()

    def _search(
        self,
        query: str,
        limit: int,
        index_type: str,
    ) -> tuple[SemanticMatch, ...] | None:
        if not query.strip():
            raise ValueError("query must not be empty")
        if limit < 1:
            raise ValueError("limit must be >= 1")

        query_embedding = self._get_query_embedding(query)

        if query_embedding is None:
            return None

        vector = self._normalise(query_embedding)

        self._ensure_indexes()

        if index_type == "validated":
            index = self._validated_index
            version_ids = self._validated_version_ids
        else:
            index = self._matchable_index
            version_ids = self._matchable_version_ids

        if index is None or index.ntotal == 0:
            return ()

        if len(query_embedding) != self._dimensions:
            raise ValueError("Query embedding dimensions do not match index")

        count = min(limit, index.ntotal)
        scores, ids = index.search(vector, count)

        matches = []

        for score, index_id in zip(scores[0], ids[0]):
            version_id = version_ids.get(int(index_id))

            if version_id is None:
                continue

            matches.append(
                SemanticMatch(
                    procedure_version_id=version_id,
                    similarity=float(score),
                )
            )

        return tuple(matches)

    def _ensure_indexes(self) -> None:
        """Build both indexes once from compatible persisted embeddings."""

        if self._index_loaded:
            return

        stored_embeddings = self.embedding_repository.get_all()

        compatible = [
            stored
            for stored in stored_embeddings
            if (
                stored.provider == self.embedding_provider.provider
                and stored.model == self.embedding_provider.model
                and stored.model_version
                == self.embedding_provider.model_version
            )
        ]

        if not compatible:
            self._index_loaded = True
            return

        dimensions = compatible[0].dimensions

        if any(item.dimensions != dimensions for item in compatible):
            raise ValueError("Stored embedding dimensions are inconsistent")

        vectors = np.asarray(
            [item.vector for item in compatible],
            dtype=np.float32,
        )

        if not np.isfinite(vectors).all():
            raise ValueError("Stored embeddings must contain finite values")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Stored embeddings must not contain zero vectors")

        faiss.normalize_L2(vectors)

        validated_ids = {
            version.id
            for version in self.procedure_repository.get_versions_by_status(
                ProcedureVersionStatus.VALIDATED
            )
        }

        matchable_ids = set(validated_ids)

        matchable_ids.update(
            version.id
            for version in self.procedure_repository.get_versions_by_status(
                ProcedureVersionStatus.UNDER_VALIDATION
            )
        )

        validated_positions = [
            position
            for position, stored in enumerate(compatible)
            if stored.procedure_version_id in validated_ids
        ]

        matchable_positions = [
            position
            for position, stored in enumerate(compatible)
            if stored.procedure_version_id in matchable_ids
        ]

        self._dimensions = dimensions

        self._validated_index, self._validated_version_ids = (
            self._build_index(
                vectors,
                compatible,
                validated_positions,
            )
        )

        self._matchable_index, self._matchable_version_ids = (
            self._build_index(
                vectors,
                compatible,
                matchable_positions,
            )
        )

        self._index_loaded = True

    def _build_index(
        self,
        vectors: np.ndarray,
        stored_embeddings: list,
        positions: list[int],
    ) -> tuple[faiss.IndexIDMap2 | None, dict[int, str]]:
        """Build one FAISS index from selected embedding positions."""

        if not positions:
            return None, {}

        selected_vectors = vectors[positions].copy()

        base_index = faiss.IndexHNSWFlat(
            self._dimensions,
            self.hnsw_m,
            faiss.METRIC_INNER_PRODUCT,
        )
        base_index.hnsw.efSearch = self.ef_search

        index = faiss.IndexIDMap2(base_index)

        ids = np.arange(
            self._next_id,
            self._next_id + len(positions),
            dtype=np.int64,
        )

        index.add_with_ids(selected_vectors, ids)

        version_ids = {
            int(index_id): stored_embeddings[position].procedure_version_id
            for index_id, position in zip(ids, positions)
        }

        self._next_id += len(positions)

        return index, version_ids

    def _get_query_embedding(
        self,
        query: str,
    ) -> Embedding | None:
        """Return a cached query embedding or generate a new one."""

        if query in self._query_cache:
            self._query_cache.move_to_end(query)
            return self._query_cache[query]

        try:
            embedding = tuple(
                float(value)
                for value in self.embedding_provider.embed_query(query)
            )
        except self.expected_provider_errors:
            return None

        if not embedding:
            raise ValueError("Query embedding must not be empty")

        if not np.isfinite(embedding).all():
            raise ValueError("Embedding values must be finite")

        if self.cache_size > 0:
            self._query_cache[query] = embedding
            self._query_cache.move_to_end(query)

            if len(self._query_cache) > self.cache_size:
                self._query_cache.popitem(last=False)

        return embedding

    @staticmethod
    def _normalise(embedding: Embedding) -> np.ndarray:
        """Convert an embedding to a normalized FAISS float32 vector."""

        vector = np.asarray([embedding], dtype=np.float32)

        if not np.isfinite(vector).all():
            raise ValueError("Embedding values must be finite")

        if np.linalg.norm(vector) == 0:
            raise ValueError("Embedding must not be a zero vector")

        faiss.normalize_L2(vector)
        return vector
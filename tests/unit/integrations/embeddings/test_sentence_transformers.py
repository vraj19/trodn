import numpy as np
import pytest

from trodn_integrations.embeddings.sentence_transformers import (
    SentenceTransformersEmbeddingProvider,
)

pytestmark = pytest.mark.integrations


class FakeSentenceTransformer:
    def __init__(self, dimensions=3):
        self.dimensions = dimensions
        self.calls = []

    def get_sentence_embedding_dimension(self):
        return self.dimensions

    def encode(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))

        if isinstance(inputs, str):
            return np.array([0.1, 0.2, 0.3])

        return np.array(
            [
                [0.1, 0.2, 0.3]
                for _ in inputs
            ]
        )


class TestSentenceTransformersEmbeddingProvider:

    def test_provider_metadata(self):
        model = FakeSentenceTransformer()

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=model,
        )

        assert provider.provider == "sentence-transformers"
        assert provider.model == "all-MiniLM-L6-v2"
        assert provider.model_version is None
        assert provider.dimensions == 3

    def test_embed_query(self):
        model = FakeSentenceTransformer()

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=model,
        )

        result = provider.embed_query("database recovery")

        assert result == (0.1, 0.2, 0.3)
        assert isinstance(result, tuple)

    def test_embed_documents(self):
        model = FakeSentenceTransformer()

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=model,
            batch_size=16,
        )

        result = provider.embed_documents(
            ["database recovery", "cache invalidation"]
        )

        assert len(result) == 2
        assert result[0] == (0.1, 0.2, 0.3)

        inputs, kwargs = model.calls[0]

        assert inputs == ["database recovery", "cache invalidation"]
        assert kwargs["batch_size"] == 16
        assert kwargs["normalize_embeddings"] is False

    def test_empty_document_batch(self):
        model = FakeSentenceTransformer()

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=model,
        )

        assert provider.embed_documents([]) == ()
        assert model.calls == []

    def test_rejects_empty_query(self):
        provider = SentenceTransformersEmbeddingProvider(
            model_instance=FakeSentenceTransformer(),
        )

        with pytest.raises(ValueError, match="must not be empty"):
            provider.embed_query(" ")

    def test_rejects_empty_document(self):
        provider = SentenceTransformersEmbeddingProvider(
            model_instance=FakeSentenceTransformer(),
        )

        with pytest.raises(ValueError, match="must not be empty"):
            provider.embed_documents(["valid text", " "])

    def test_rejects_invalid_batch_size(self):
        with pytest.raises(ValueError, match="batch_size"):
            SentenceTransformersEmbeddingProvider(
                batch_size=0,
                model_instance=FakeSentenceTransformer(),
            )

    def test_rejects_dimension_mismatch(self):
        class InvalidModel(FakeSentenceTransformer):
            def encode(self, inputs, **kwargs):
                return np.array([0.1, 0.2])

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=InvalidModel(),
        )

        with pytest.raises(ValueError, match="dimensions"):
            provider.embed_query("database recovery")

    def test_rejects_non_finite_values(self):
        class InvalidModel(FakeSentenceTransformer):
            def encode(self, inputs, **kwargs):
                return np.array([0.1, float("nan"), 0.3])

        provider = SentenceTransformersEmbeddingProvider(
            model_instance=InvalidModel(),
        )

        with pytest.raises(ValueError, match="finite"):
            provider.embed_query("database recovery")

from types import SimpleNamespace

import pytest

from trodn_integrations.embeddings.openai import (
    OpenAIEmbeddingProvider,
)

pytestmark = pytest.mark.integrations


class FakeOpenAIClient:
    def __init__(self, dimensions=3):
        self.dimensions = dimensions
        self.calls = []

        self.embeddings = self
        self.create = self._create

    def _create(self, **kwargs):
        self.calls.append(kwargs)

        inputs = kwargs["input"]

        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    index=index,
                    embedding=[0.1, 0.2, 0.3][:self.dimensions],
                )
                for index, _ in enumerate(inputs)
            ]
        )


class TestOpenAIEmbeddingProvider:

    def test_provider_metadata(self):
        client = FakeOpenAIClient()

        provider = OpenAIEmbeddingProvider(
            client=client,
            dimensions=3,
        )

        assert provider.provider == "openai"
        assert provider.model == "text-embedding-3-small"
        assert provider.model_version is None
        assert provider.dimensions == 3

    def test_embed_query(self):
        provider = OpenAIEmbeddingProvider(
            client=FakeOpenAIClient(),
            dimensions=3,
        )

        result = provider.embed_query("database recovery")

        assert result == (0.1, 0.2, 0.3)
        assert isinstance(result, tuple)

    def test_embed_documents(self):
        client = FakeOpenAIClient()

        provider = OpenAIEmbeddingProvider(
            client=client,
            dimensions=3,
            batch_size=16,
        )

        result = provider.embed_documents(
            ["database recovery", "cache invalidation"]
        )

        assert len(result) == 2
        assert result[0] == (0.1, 0.2, 0.3)

        kwargs = client.calls[0]

        assert kwargs["input"] == [
            "database recovery",
            "cache invalidation",
        ]
        assert kwargs["model"] == "text-embedding-3-small"
        assert kwargs["dimensions"] == 3

    def test_empty_document_batch(self):
        client = FakeOpenAIClient()

        provider = OpenAIEmbeddingProvider(
            client=client,
            dimensions=3,
        )

        assert provider.embed_documents([]) == ()
        assert client.calls == []

    def test_rejects_empty_query(self):
        provider = OpenAIEmbeddingProvider(
            client=FakeOpenAIClient(),
            dimensions=3,
        )

        with pytest.raises(ValueError, match="must not be empty"):
            provider.embed_query(" ")

    def test_rejects_empty_document(self):
        provider = OpenAIEmbeddingProvider(
            client=FakeOpenAIClient(),
            dimensions=3,
        )

        with pytest.raises(ValueError, match="must not be empty"):
            provider.embed_documents(["valid text", " "])

    def test_rejects_invalid_batch_size(self):
        with pytest.raises(ValueError, match="batch_size"):
            OpenAIEmbeddingProvider(
                batch_size=0,
                client=FakeOpenAIClient(),
                dimensions=3,
            )

    def test_rejects_dimension_mismatch(self):
        class InvalidClient(FakeOpenAIClient):
            def _create(self, **kwargs):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(
                            index=0,
                            embedding=[0.1, 0.2],
                        )
                    ]
                )

        provider = OpenAIEmbeddingProvider(
            client=InvalidClient(),
            dimensions=3,
        )

        with pytest.raises(ValueError, match="dimensions"):
            provider.embed_query("database recovery")

    def test_rejects_non_finite_values(self):
        class InvalidClient(FakeOpenAIClient):
            def _create(self, **kwargs):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(
                            index=0,
                            embedding=[0.1, float("nan"), 0.3],
                        )
                    ]
                )

        provider = OpenAIEmbeddingProvider(
            client=InvalidClient(),
            dimensions=3,
        )

        with pytest.raises(ValueError, match="finite"):
            provider.embed_query("database recovery")

    def test_batches_large_document_sets(self):
        client = FakeOpenAIClient()

        provider = OpenAIEmbeddingProvider(
            client=client,
            dimensions=3,
            batch_size=2,
        )

        result = provider.embed_documents(
            ["one", "two", "three"]
        )

        assert len(result) == 3
        assert len(client.calls) == 2
        assert len(client.calls[0]["input"]) == 2
        assert len(client.calls[1]["input"]) == 1

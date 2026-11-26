
import pytest

from trodn_integrations.embeddings.sentence_transformers import (
    SentenceTransformersEmbeddingProvider,
)


pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def embedding_provider():
    return SentenceTransformersEmbeddingProvider(
        model="all-MiniLM-L6-v2",
        batch_size=16,
    )


def test_real_query_embedding(embedding_provider):
    result = embedding_provider.embed_query(
        "database recovery"
    )

    assert isinstance(result, tuple)
    assert len(result) == embedding_provider.dimensions
    assert all(isinstance(value, float) for value in result)
    assert all(
        __import__("math").isfinite(value)
        for value in result
    )


def test_real_document_embeddings(embedding_provider):
    results = embedding_provider.embed_documents(
        [
            "database recovery",
            "cache invalidation",
        ]
    )

    assert len(results) == 2

    for embedding in results:
        assert isinstance(embedding, tuple)
        assert len(embedding) == embedding_provider.dimensions
        assert all(
            __import__("math").isfinite(value)
            for value in embedding
        )


import math

import pytest

from trodn_integrations.embeddings.openai import (
    OpenAIEmbeddingProvider,
)
from dotenv import load_dotenv

load_dotenv()


pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def embedding_provider():
    return OpenAIEmbeddingProvider(
        model="text-embedding-3-small",
        batch_size=16,
    )


def test_real_query_embedding(embedding_provider):
    result = embedding_provider.embed_query(
        "database recovery"
    )

    assert isinstance(result, tuple)
    assert len(result) == embedding_provider.dimensions
    assert all(isinstance(value, float) for value in result)
    assert all(math.isfinite(value) for value in result)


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
        assert all(math.isfinite(value) for value in embedding)

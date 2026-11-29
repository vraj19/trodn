
import pytest

from trodn.config import TrodnConfig

pytestmark = pytest.mark.sdk

def test_learning_requires_embedding_provider_and_llm_client():
    with pytest.raises(
        ValueError,
        match="embedding_provider is required when learning is configured",
    ):
        TrodnConfig(
            extractor=object(),
        )


def test_learning_requires_llm_client():
    with pytest.raises(
        ValueError,
        match="llm_client is required when learning is configured",
    ):
        TrodnConfig(
            extractor=object(),
            embedding_provider=object(),
        )


def test_embedding_provider_alone_enables_retrieval_configuration():
    provider = object()

    config = TrodnConfig(
        embedding_provider=provider,
    )

    assert config.embedding_provider is provider
    assert config.extractor is None
    assert config.validator is None

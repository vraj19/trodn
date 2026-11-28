
import pytest

from trodn.config import TrodnConfig

pytestmark = pytest.mark.sdk

def test_learning_dependencies_must_be_provided_together():
    with pytest.raises(
        ValueError,
        match="Learning configuration is incomplete",
    ):
        TrodnConfig(
            extractor=object(),
        )


def test_learning_requires_embedding_provider():
    with pytest.raises(
        ValueError,
        match="embedding_provider is required",
    ):
        TrodnConfig(
            extractor=object(),
            rule_based_generator=object(),
            composite_diagnosis_generator=object(),
            learning_policy=object(),
        )


def test_embedding_provider_alone_enables_retrieval_configuration():
    provider = object()

    config = TrodnConfig(
        embedding_provider=provider,
    )

    assert config.embedding_provider is provider
    assert config.extractor is None
    assert config.validator is None


from dataclasses import FrozenInstanceError

import pytest

from trodn_core.diagnosis.models import Finding, FindingType
from trodn_core.procedures import (
    Procedure,
    ProcedureExtractor,
)
from trodn_core.procedures.extraction import ExtractionResult
from trodn_core.procedures.models import (
    ProcedureStep,
    ProcedureVersion,
    ProcedureVersionStatus,
)

pytestmark = pytest.mark.procedures

def create_extraction_result():
    procedure = Procedure(
        name="API Rate Limit Handling",
        description="Handle API rate limits safely.",
    )

    version = ProcedureVersion(
        procedure_id=procedure.id,
        version=1,
        steps=(
            ProcedureStep(
                instruction="Apply exponential backoff"
            ),
        ),
        source_finding_ids=("finding-1",),
        status=ProcedureVersionStatus.DRAFT,
    )

    return ExtractionResult(
        procedure=procedure,
        version=version,
    )


class StubProcedureExtractor(ProcedureExtractor):
    """Test implementation of the extraction contract."""

    def extract(
        self,
        findings: tuple[Finding, ...],
    ) -> tuple[ExtractionResult, ...]:
        if not findings:
            return ()

        return (create_extraction_result(),)


def test_extraction_result_creation():
    result = create_extraction_result()

    assert isinstance(result.procedure, Procedure)
    assert isinstance(result.version, ProcedureVersion)


def test_extraction_result_is_frozen():
    result = create_extraction_result()

    with pytest.raises(FrozenInstanceError):
        result.procedure = Procedure(
            name="Another procedure",
            description="Another strategy.",
        )


def test_procedure_extractor_is_abstract():
    with pytest.raises(TypeError):
        ProcedureExtractor()


def test_extractor_returns_candidate_procedures():
    extractor = StubProcedureExtractor()

    findings = (
        Finding(
            finding_type=FindingType.SUCCESS,
            description="Exponential backoff succeeded.",
            code="test code"
        ),
    )

    results = extractor.extract(findings)

    assert len(results) == 1
    assert isinstance(results[0], ExtractionResult)


def test_extractor_can_return_multiple_candidates():
    class MultiResultExtractor(ProcedureExtractor):
        def extract(
            self,
            findings: tuple[Finding, ...],
        ) -> tuple[ExtractionResult, ...]:
            return (
                create_extraction_result(),
                create_extraction_result(),
            )

    extractor = MultiResultExtractor()

    results = extractor.extract(
        (
            Finding(
                finding_type=FindingType.SUCCESS,
                description="Retry strategy worked.",
                code="test code"
            ),
        )
    )

    assert len(results) == 2


def test_extractor_can_return_no_candidates():
    extractor = StubProcedureExtractor()

    results = extractor.extract(())

    assert results == ()


def test_extracted_candidate_starts_as_draft():
    extractor = StubProcedureExtractor()

    findings = (
        Finding(
            finding_type=FindingType.SUCCESS,
            description="Exponential backoff succeeded.",
            code="test code"
        ),
    )

    results = extractor.extract(findings)

    assert (
        results[0].version.status
        == ProcedureVersionStatus.DRAFT
    )

import pytest

from trodn_core.storage.repositories import (
    DiagnosisRepository,
    ExecutionEventRepository,
    ExperienceRepository,
    LearningCycleRepository,
    OutcomeRepository,
    ProcedureRepository,
)

pytestmark = pytest.mark.storage

def test_repository_contracts_are_importable():
    assert ExperienceRepository is not None
    assert DiagnosisRepository is not None
    assert ExecutionEventRepository is not None
    assert OutcomeRepository is not None
    assert ProcedureRepository is not None
    assert LearningCycleRepository is not None

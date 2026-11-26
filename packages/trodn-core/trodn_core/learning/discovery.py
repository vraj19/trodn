
from dataclasses import dataclass

from trodn_core.experience.models import Experience
from trodn_core.storage.repositories import (
    ExperienceRepository,
    LearningClaimRepository,
)


@dataclass(frozen=True, slots=True)
class DiscoveryResult:
    """Experiences successfully claimed for a learning cycle."""

    experiences: tuple[Experience, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "experiences",
            tuple(self.experiences),
        )

    @property
    def experience_ids(self) -> tuple[str, ...]:
        return tuple(
            experience.id for experience in self.experiences
        )


class ExperienceDiscovery:
    """Discovers and atomically claims experiences for learning."""

    def __init__(
        self,
        experience_repository: ExperienceRepository,
        claim_repository: LearningClaimRepository,
    ) -> None:
        self.experience_repository = experience_repository
        self.claim_repository = claim_repository

    def discover(
        self,
        learning_cycle_id: str,
    ) -> DiscoveryResult:
        if (
            not isinstance(learning_cycle_id, str)
            or not learning_cycle_id.strip()
        ):
            raise ValueError(
                "learning_cycle_id must be a non-empty string"
            )

        candidates = (
            self.experience_repository.get_eligible_for_learning()
        )

        if not candidates:
            return DiscoveryResult(experiences=())

        candidate_ids = tuple(
            experience.id for experience in candidates
        )

        candidate_id_set = set(candidate_ids)

        claimed_ids = set(
            self.claim_repository.claim(
                candidate_ids,
                learning_cycle_id,
            )
        )

        if not claimed_ids.issubset(candidate_id_set):
            raise ValueError(
                "Claim repository returned unknown experience IDs"
            )

        claimed_experiences = tuple(
            experience
            for experience in candidates
            if experience.id in claimed_ids
        )

        return DiscoveryResult(
            experiences=claimed_experiences,
        )


import asyncio
import logging
from dataclasses import replace
from datetime import datetime, timezone
from typing import Protocol

from trodn_core.learning.discovery import ExperienceDiscovery
from trodn_core.learning.models import (
    LearningCycle,
    LearningCycleStatus,
    LearningExperienceStatus,
)
from trodn_core.procedures.extraction import ProcedureExtractor
from trodn_core.procedures.lifecycle import (
    mark_validated,
    return_to_draft,
    start_validation,
    update_current_version,
)
from trodn_core.procedures.matching import ProcedureMatcher
from trodn_core.procedures.models import (
    ProcedureVersion,
    ProcedureVersionStatus,
)
from trodn_core.procedures.validation import (
    DefaultProcedureValidator,
    ProcedureValidator,
    ValidationEvidence,
    ValidationStatus,
)
from trodn_core.storage.repositories import (
    DiagnosisRepository,
    ExecutionEventRepository,
    LearningClaimRepository,
    LearningCycleExperienceRepository,
    LearningCycleRepository,
    OutcomeRepository,
    ProcedureRepository,
)

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ProcedureIndexer(Protocol):
    """Contract for indexing procedure versions."""

    def index_version(self, version_id: str) -> bool:
        ...


class SemanticIndex(Protocol):
    """Contract for refreshing the semantic search index."""

    def refresh(self) -> None:
        ...


class LearningCoordinator:
    """Coordinates the experience-learning workflow."""

    def __init__(
        self,
        discovery: ExperienceDiscovery,
        cycle_repository: LearningCycleRepository,
        history_repository: LearningCycleExperienceRepository,
        claim_repository: LearningClaimRepository,
        diagnosis_repository: DiagnosisRepository,
        procedure_repository: ProcedureRepository,
        extractor: ProcedureExtractor,
        matcher: ProcedureMatcher,
        event_repository: ExecutionEventRepository,
        outcome_repository: OutcomeRepository,
        procedure_indexer: ProcedureIndexer,
        semantic_index: SemanticIndex,
        validator: ProcedureValidator | None = None,
    ) -> None:
        self.discovery = discovery
        self.cycle_repository = cycle_repository
        self.history_repository = history_repository
        self.claim_repository = claim_repository
        self.diagnosis_repository = diagnosis_repository
        self.procedure_repository = procedure_repository
        self.extractor = extractor
        self.matcher = matcher
        self.procedure_indexer = procedure_indexer
        self.semantic_index = semantic_index
        self.validator = (
            validator if validator is not None
            else DefaultProcedureValidator()
        )
        self.event_repository = event_repository
        self.outcome_repository = outcome_repository

    async def run(self, cycle: LearningCycle) -> LearningCycle:
        if cycle.status != LearningCycleStatus.PENDING:
            raise ValueError("Only pending learning cycles can be executed")

        cycle_id = cycle.id

        self.cycle_repository.save(cycle)

        cycle = replace(
            cycle,
            status=LearningCycleStatus.RUNNING,
            started_at=utc_now(),
        )
        self.cycle_repository.update(cycle)

        claimed_ids: tuple[str, ...] = ()
        history_recorded = False
        processed_ids: set[str] = set()
        primary_error: BaseException | None = None

        try:
            # Discover and claim experiences.
            discovery_result = self.discovery.discover(cycle_id)
            experiences = discovery_result.experiences
            claimed_ids = discovery_result.experience_ids

            cycle = replace(
                cycle,
                experience_ids=claimed_ids,
                metrics=replace(
                    cycle.metrics,
                    experiences_discovered=len(experiences),
                    experiences_claimed=len(claimed_ids),
                ),
            )
            self.cycle_repository.update(cycle)

            # Record newly discovered experiences.
            if claimed_ids:
                self.history_repository.record(cycle_id, claimed_ids)
                history_recorded = True

            # Validate existing versions against independent executions,
            # including executions from previous learning cycles.
            versions_validated = self._validate_existing_versions()

            cycle = replace(
                cycle,
                metrics=replace(
                    cycle.metrics,
                    versions_validated=(
                        cycle.metrics.versions_validated + versions_validated
                    ),
                ),
            )
            self.cycle_repository.update(cycle)

            # Validation must still run when there are no new candidates.
            if not claimed_ids:
                return self._complete(cycle)

            # Collect diagnoses and findings.
            diagnoses = self.diagnosis_repository.get_by_experience_ids(
                claimed_ids
            )

            findings = tuple(
                finding
                for diagnosis in diagnoses
                for finding in diagnosis.findings
            )

            cycle = replace(
                cycle,
                diagnosis_ids=tuple(
                    diagnosis.id for diagnosis in diagnoses
                ),
                metrics=replace(
                    cycle.metrics,
                    diagnoses_processed=len(diagnoses),
                    findings_processed=len(findings),
                ),
            )
            self.cycle_repository.update(cycle)

            # Extract candidate procedures.
            extraction_results = await self.extractor.extract(findings)

            candidate_ids = []
            matched_count = 0

            # Load the existing procedure catalogue once.
            existing_procedures = list(
                self.procedure_repository.get_all()
            )

            for result in extraction_results:
                # Match the extracted candidate against existing procedures.
                match = self.matcher.match(
                    result,
                    tuple(existing_procedures),
                )

                if match is None:
                    self.procedure_repository.save(result.procedure)

                    initial_version = start_validation(result.version)
                    self.procedure_repository.save_version(initial_version)

                    # Generate and persist the embedding immediately.
                    self.procedure_indexer.index_version(initial_version.id)
                    self.semantic_index.refresh()

                    candidate_ids.append(result.procedure.id)
                    existing_procedures.append(result.procedure)

                else:
                    # Ensure the matcher returned a procedure from the catalogue.
                    matched_procedure = next(
                        (
                            procedure
                            for procedure in existing_procedures
                            if procedure.id == match.procedure.id
                        ),
                        None,
                    )

                    if matched_procedure is None:
                        raise ValueError(
                            "ProcedureMatcher returned an unknown procedure"
                        )

                    # Determine the next version number.
                    existing_versions = self.procedure_repository.get_versions(
                        matched_procedure.id
                    )

                    latest_version = max(
                        (
                            matched_procedure.current_version,
                            *(version.version for version in existing_versions),
                        )
                    )

                    # Attach the extracted content to the existing procedure.
                    new_version = replace(
                        result.version,
                        procedure_id=matched_procedure.id,
                        version=latest_version + 1,
                    )

                    new_version = start_validation(new_version)

                    self.procedure_repository.save_version(new_version)

                    # Generate and persist the embedding immediately.
                    self.procedure_indexer.index_version(new_version.id)
                    self.semantic_index.refresh()

                    candidate_ids.append(matched_procedure.id)
                    matched_count += 1

            # Persist candidate IDs and extraction/matching metrics.
            cycle = replace(
                cycle,
                candidate_procedure_ids=tuple(candidate_ids),
                metrics=replace(
                    cycle.metrics,
                    procedures_extracted=len(extraction_results),
                    procedures_matched=matched_count,
                ),
            )
            self.cycle_repository.update(cycle)

            # Mark each experience processed.
            for experience_id in claimed_ids:
                self.history_repository.update_status(
                    cycle_id,
                    experience_id,
                    LearningExperienceStatus.PROCESSED,
                )
                processed_ids.add(experience_id)

            return self._complete(cycle)

        except asyncio.CancelledError as exc:
            primary_error = exc
            cancelled_cycle = replace(
                cycle,
                status=LearningCycleStatus.CANCELLED,
                completed_at=utc_now(),
            )
            try:
                self.cycle_repository.update(cancelled_cycle)
            except Exception:
                logger.exception(
                    "Failed to persist cancelled learning cycle %s",
                    cycle_id,
                )
            raise

        except Exception as exc:
            primary_error = exc

            # Best-effort failure bookkeeping must never replace the original
            # exception. Only mark experiences that were not already processed.
            if history_recorded:
                for experience_id in claimed_ids:
                    if experience_id in processed_ids:
                        continue
                    try:
                        self.history_repository.update_status(
                            cycle_id,
                            experience_id,
                            LearningExperienceStatus.FAILED,
                        )
                    except Exception:
                        logger.exception(
                            "Failed to mark experience %s as failed in cycle %s",
                            experience_id,
                            cycle_id,
                        )

            failed_cycle = replace(
                cycle,
                status=LearningCycleStatus.FAILED,
                completed_at=utc_now(),
            )
            try:
                self.cycle_repository.update(failed_cycle)
            except Exception:
                logger.exception(
                    "Failed to persist failed learning cycle %s",
                    cycle_id,
                )
            raise

        finally:
            try:
                self.claim_repository.release(cycle_id)
            except Exception:
                if primary_error is None:
                    raise
                logger.exception(
                    "Failed to release claims for learning cycle %s",
                    cycle_id,
                )

    def _validate_existing_versions(self) -> int:
        """Validate procedure versions using accumulated independent evidence.

        Evidence is collected from all executions that explicitly applied
        the procedure version, regardless of whether those executions were
        discovered for a learning cycle.

        Returns the number of versions newly validated.
        """

        versions = self.procedure_repository.get_versions_by_status(
            ProcedureVersionStatus.UNDER_VALIDATION
        )

        if not versions:
            return 0

        version_ids = {
            version.id for version in versions
        }

        # Retrieve procedure application events across all learning cycles.
        application_events = self.event_repository.get_by_name(
            "procedure_applied"
        )

        events_by_version: dict[str, dict[str, list]] = {}

        for event in application_events:
            version_id = event.input.get("procedure_version_id")

            if version_id not in version_ids:
                continue

            events_by_version.setdefault(
                version_id, {}
            ).setdefault(
                event.experience_id, []
            ).append(event)

        # Collect every experience that applied one of these versions.
        evidence_experience_ids = tuple(
            dict.fromkeys(
                experience_id
                for experiences_by_id in events_by_version.values()
                for experience_id in experiences_by_id
            )
        )

        if not evidence_experience_ids:
            return 0

        experiences = self.discovery.experience_repository.get_many(
            evidence_experience_ids
        )

        experiences_by_id = {
            experience.id: experience
            for experience in experiences
        }

        # Reconstruct procedure provenance from source findings.
        processed_ids = (
            self.history_repository.get_processed_experience_ids()
        )

        provenance_experience_ids = tuple(
            dict.fromkeys(
                (*processed_ids, *evidence_experience_ids)
            )
        )

        diagnoses = self.diagnosis_repository.get_by_experience_ids(
            provenance_experience_ids
        )

        finding_to_experience = {
            finding.id: diagnosis.experience_id
            for diagnosis in diagnoses
            for finding in diagnosis.findings
        }

        validated_count = 0
        index_status_changed = False

        for version in versions:
            source_experience_ids = {
                finding_to_experience[finding_id]
                for finding_id in version.source_finding_ids
                if finding_id in finding_to_experience
            }

            evidence = []

            version_events = events_by_version.get(version.id, {})

            for experience_id, experience_events in version_events.items():
                # Never validate a procedure against its source experience.
                if experience_id in source_experience_ids:
                    continue

                experience = experiences_by_id.get(experience_id)

                if experience is None:
                    continue

                outcome = self.outcome_repository.get_by_experience_id(
                    experience_id
                )

                if outcome is None:
                    continue

                evidence.append(
                    ValidationEvidence(
                        experience=experience,
                        outcome=outcome,
                        events=tuple(experience_events),
                    )
                )

            result = self.validator.validate(
                version,
                tuple(evidence),
            )

            if result.procedure_version_id != version.id:
                raise ValueError(
                    "Validator returned a result for a different procedure version"
                )

            if result.status == ValidationStatus.INSUFFICIENT_EVIDENCE:
                continue

            if result.status == ValidationStatus.NEEDS_REFINEMENT:
                updated_version = return_to_draft(version)
                self.procedure_repository.update_version(updated_version)
                index_status_changed = True
                continue

            if result.status == ValidationStatus.VALIDATED:
                updated_version = mark_validated(version)

                self.procedure_repository.update_version(updated_version)
                index_status_changed = True

                procedure = self.procedure_repository.get(
                    version.procedure_id
                )

                if procedure is None:
                    raise ValueError(
                        f"Procedure not found: {version.procedure_id}"
                    )

                # Avoid moving the current version pointer backwards.
                if version.version > procedure.current_version:
                    updated_procedure = update_current_version(
                        procedure,
                        updated_version,
                    )
                    self.procedure_repository.update(updated_procedure)

                validated_count += 1

        # Refresh the derived indexes after any eligibility-changing transition.
        # Existing embeddings are reused; no generation occurs here.
        if index_status_changed:
            self.semantic_index.refresh()

        return validated_count

    def _complete(self, cycle: LearningCycle) -> LearningCycle:
        completed_cycle = replace(
            cycle,
            status=LearningCycleStatus.COMPLETED,
            completed_at=utc_now(),
        )
        self.cycle_repository.update(completed_cycle)
        return completed_cycle

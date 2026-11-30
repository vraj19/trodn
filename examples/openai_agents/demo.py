import asyncio
from pathlib import Path

from agents import Runner
from dotenv import load_dotenv

from trodn import TrodnConfig, create_local_trodn, OutcomeStatus, LearningCycle

from agent import (
    DemoContext,
    SimulatedPartnerAPI,
    build_agent,
)

env_file = Path(__file__).resolve().parents[2] / ".env"
if env_file.exists():
    load_dotenv(env_file)

# Use shared database in examples/ root for all frameworks
DATABASE_PATH = Path(__file__).resolve().parent.parent / "trodn.db"


async def run_learning(trodn, goal: str):
    """Run a learning cycle to evaluate recent experiences."""
    return await trodn.learn(
        LearningCycle(
            metadata={
                "goal": goal,
                "task_type": "customer_data_retrieval",
            }
        )
    )


async def run_agent(trodn, customer_id: str) -> tuple:
    """
    Run the customer operations agent with one unified experience.
    
    Handles the complete lifecycle:
    1. Create experience to record this task
    2. Retrieve applicable procedures through that experience
    3. Execute agent with procedure instructions
    4. Record which procedures were actually applied
    5. Record outcome
    
    Everything else—learning, validation, promotion—is Trodn's responsibility.
    """
    api = SimulatedPartnerAPI()

    # Create the experience that will record this entire agent run
    experience = trodn.experience(
        "Fetch a customer profile from the partner API",
        agent_id="customer-operations-agent",
        task_type="customer_data_retrieval",
        context={"customer_id": customer_id},
    )

    # Retrieve applicable procedures through this experience
    deliveries = experience.recall(context={"task_type": "customer_data_retrieval"})

    # Build procedure instructions for the agent
    procedure_instructions = ""
    if deliveries:
        procedure_instructions = "\n\nRECOMMENDED PROCEDURES FROM PRIOR LEARNING:\n"
        for delivery in deliveries:
            retrieved = delivery.retrieved_procedure
            proc = retrieved.procedure if retrieved else None
            version = retrieved.version if retrieved else None
            if proc:
                version_text = (
                    f"v{version.version}"
                    if version is not None
                    else "unknown version"
                )
                procedure_instructions += (
                    f"\n• {proc.name} ({version_text})\n"
                )
                if proc.description:
                    procedure_instructions += f"  {proc.description}\n"

    # Build context for the agent
    context = DemoContext(
        experience=experience,
        api=api,
        retrieved_procedures=list(deliveries) if deliveries else [],
    )

    try:
        agent = build_agent(procedure_instructions)
        result = await Runner.run(
            agent,
            input=f"Fetch the profile for {customer_id}.",
            context=context,
            max_turns=6,
        )
    except Exception as exc:
        experience.finish(OutcomeStatus.FAILURE, summary=str(exc))
        raise

    # Record which retrieved procedures were actually applied
    # Application is recorded independently of outcome
    # Trodn will evaluate whether the application succeeded or failed
    if context.applied_procedures:
        for delivery in context.applied_procedures:
            delivery.mark_used()

    # Record the outcome
    status = OutcomeStatus.SUCCESS if api.succeeded else OutcomeStatus.FAILURE
    experience.finish(status, summary=str(result.final_output))

    retrieved = list(deliveries) if deliveries else []
    applied_count = len(context.applied_procedures)
    return status, result.final_output, retrieved, applied_count


def print_retrieved_procedures(deliveries) -> None:
    if not deliveries:
        print("No procedures retrieved.")
        return

    print("Retrieved procedures:")

    for delivery in deliveries:
        retrieved = delivery.retrieved_procedure
        procedure = retrieved.procedure if retrieved else None
        version = retrieved.version if retrieved else None

        if procedure and version:
            print(
                f"  - {procedure.name} "
                f"(v{version.version}, status: {version.status})"
            )
            if retrieved.selection is not None:
                selection = retrieved.selection
                print("    SelectionAssessment:")
                print(
                    "      decision="
                    f"{selection.suggested_decision.value}, "
                    f"tier={selection.tier.value}, "
                    f"score={selection.score:.3f}"
                )
                print(
                    "      components="
                    f"(relevance={selection.relevance_score:.3f}, "
                    f"reliability={selection.reliability_score:.3f}, "
                    f"applicability={selection.applicability_score:.3f})"
                )
                print(
                    "      reliability="
                    f"(mean={selection.reliability_mean:.3f}, "
                    f"lower_bound={selection.reliability_lower_bound:.3f}, "
                    f"runs={selection.reliability_runs})"
                )
            elif retrieved.applicability is not None:
                print(
                    "    SelectionAssessment: unavailable "
                    f"(applicability={retrieved.applicability.decision.value})"
                )


async def main(config: TrodnConfig | None = None) -> None:
    """
    OpenAI Agents + Trodn: Learning reusable procedures from agent experience.
    
    Three runs demonstrating the lifecycle:
    1. Learn: Agent works, Trodn discovers what made it succeed
    2. Validate: Retrieve candidate, apply it, record evidence
    3. Reuse: Retrieved procedure used again
    
    Args:
        config: Optional TrodnConfig with custom credentials/settings.
    """
    # Initialize Trodn
    if config is None:
        config = TrodnConfig(database_path=DATABASE_PATH)
    
    trodn = create_local_trodn(config)

    try:
        print("\n" + "=" * 70)
        print("TRODN + OpenAI Agents Demo")
        print("Your agent does the work. Trodn learns what worked and makes it reusable.")
        print("=" * 70)

        # RUN 1: Learn
        print("\n[RUN 1] Agent works, Trodn learns the pattern")
        print("-" * 70)
        status1, output1, procs1, applied1 = await run_agent(trodn, "customer-123")
        print(f"Status: {status1.value}")
        print(f"Output: {output1[:60]}...")
        print(f"Procedures retrieved: {len(procs1)}")
        print(f"Procedures applied: {applied1}")

        print("\nTrodn learning cycle (extracting procedures from successful execution)...")
        cycle1 = await run_learning(trodn, "Learn from customer API retrieval experience")
        print(f"Extracted: {cycle1.metrics.procedures_extracted} procedure(s)")
        if cycle1.candidate_procedure_ids:
            print(f"Status: Candidates created and ready for validation")

        # RUN 2: Retrieve and apply candidate procedure
        print("\n[RUN 2] Retrieve candidate procedure and apply")
        print("-" * 70)
        status2, output2, procs2, applied2 = await run_agent(trodn, "customer-456")
        print(f"Status: {status2.value}")
        print(f"Output: {output2[:60]}...")
        print(f"Procedures retrieved: {len(procs2)}")
        print(f"Procedures applied: {applied2}")
        print_retrieved_procedures(procs2)

        print("\nTrodn learning cycle (evaluating procedure applications)...")
        cycle2 = await run_learning(trodn, "Validate procedures from Run 1")
        print(f"Versions validated: {cycle2.metrics.versions_validated}")
        if cycle2.metrics.versions_validated > 0:
            print(f"Status: Procedures promoted to VALIDATED")
        else:
            print(f"Status: Procedures remain under validation (need more evidence)")

        # RUN 3: Retrieve and reuse
        print("\n[RUN 3] Retrieve and apply again (reliability evidence)")
        print("-" * 70)
        status3, output3, procs3, applied3 = await run_agent(trodn, "customer-789")
        print(f"Status: {status3.value}")
        print(f"Output: {output3[:60]}...")
        print(f"Procedures retrieved: {len(procs3)}")
        print(f"Procedures applied: {applied3}")
        print_retrieved_procedures(procs3)

        # Summary
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"\nDatabase: {DATABASE_PATH}")
        print(f"Learning: {'✓ Configured' if trodn.learning_coordinator else '✗ Requires OPENAI_API_KEY'}")
        print(f"Retrieval: {'✓ Configured' if trodn.procedure_retriever else '✗ Requires embedding provider'}")
        
        print("\nExecution summary:")
        print(
            "  • Run 1: "
            f"status={status1.value}, retrieved={len(procs1)}, applied={applied1}"
        )
        print(
            "  • Run 2: "
            f"status={status2.value}, retrieved={len(procs2)}, applied={applied2}"
        )
        print(
            "  • Run 3: "
            f"status={status3.value}, retrieved={len(procs3)}, applied={applied3}"
        )
        
        print("\nOpen the UI to explore:")
        print("  • http://localhost:5173")
        print("  • See all procedures and their current status")
        print("  • Review evidence: What led to learning?")
        print("  • Check applications: Which procedures were attempted?")
        print("  • Track reliability: Success rate across applications")

    finally:
        trodn.close()


if __name__ == "__main__":
    asyncio.run(main())

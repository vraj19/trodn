import asyncio
from pathlib import Path

from agents import Runner
from dotenv import load_dotenv

from trodn import TrodnConfig, create_local_trodn
from trodn_core.experience.outcomes import OutcomeStatus
from trodn_core.learning.models import LearningCycle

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


async def execute_agent_run(
    trodn,
    run_num: int,
    customer_id: str,
    retrieved_procedures: list = None,
) -> tuple:
    """
    Execute a single agent run and return experience and status.
    
    Args:
        trodn: Trodn instance
        run_num: Run number for context
        customer_id: Customer ID to fetch
        retrieved_procedures: Optional list of Delivery objects from procedure recall
    """
    api = SimulatedPartnerAPI()

    experience = trodn.experience(
        "Fetch a customer profile from the partner API",
        agent_id="customer-operations-agent",
        task_type="customer_data_retrieval",
        context={
            "demo": "openai_agents",
            "customer_id": customer_id,
            "run": run_num,
        },
    )

    # Build a list of procedure instructions for the agent
    procedure_instructions = ""
    if retrieved_procedures:
        procedure_instructions = "\n\nRECOMMENDED PROCEDURES FROM PRIOR LEARNING:\n"
        for delivery in retrieved_procedures:
            proc = delivery.retrieved_procedure.procedure if delivery.retrieved_procedure else None
            if proc:
                procedure_instructions += f"\n• {proc.name} (v{proc.version})\n"
                if proc.description:
                    procedure_instructions += f"  {proc.description}\n"

    context = DemoContext(
        experience=experience,
        api=api,
        retrieved_procedures=retrieved_procedures or [],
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
        experience.finish(
            OutcomeStatus.FAILURE,
            summary=str(exc),
        )
        raise

    status = (
        OutcomeStatus.SUCCESS
        if api.succeeded
        else OutcomeStatus.FAILURE
    )

    # Record procedure application or withholding
    if retrieved_procedures:
        for delivery in retrieved_procedures:
            if api.attempted_retry:
                delivery.mark_used()
            else:
                delivery.mark_withheld()

    experience.finish(
        status,
        summary=str(result.final_output),
    )

    return experience, status, result.final_output


async def main(config: TrodnConfig | None = None) -> None:
    """
    Complete demo showing:
    1. Agent execution with experience recording (Run 1)
    2. Learning cycle to extract procedures from Run 1 (Learn)
    3. Run 2 retrieves & applies candidate procedure for validation (Validate)
    4. Run 3 retrieves & applies promoted procedure (Apply)
    
    Args:
        config: Optional TrodnConfig with custom credentials/settings.
                If not provided, creates default config and relies on
                environment variables or .env file for credentials.
    """
    # Create trodn with learning enabled
    if config is None:
        config = TrodnConfig(database_path=DATABASE_PATH)
    
    trodn = create_local_trodn(config)

    print("\n" + "=" * 70)
    print("TRODN + OpenAI Agent Demo: Learning & Knowledge Extraction")
    print("=" * 70)

    # ===== RUN 1: Initial Execution & Learning =====
    print("\nRUN 1: Initial Execution (Learning Phase)")
    print("-" * 70)

    exp1, status1, output1 = await execute_agent_run(trodn, 1, "customer-123")
    print(f"Run 1 completed: {status1.value}")
    print(f"Output: {output1[:80]}...")

    if trodn.learning_coordinator:
        print("\nLearning cycle (extracting procedures from Run 1)...")
        learning_cycle = LearningCycle(
            metadata={
                "goal": "Learn from customer API retrieval experience",
                "task_type": "customer_data_retrieval",
            }
        )

        learned_cycle = await trodn.learn(learning_cycle)
        print(f"Learning cycle completed")
        print(f"  Cycle ID: {learned_cycle.id[:8]}...")
        print(f"  Status: {learned_cycle.status.value}")
        print(f"  Procedures extracted: {learned_cycle.metrics.procedures_extracted}")
        print(f"  Candidate procedures: {len(learned_cycle.candidate_procedure_ids)}")
    else:
        print("Learning not configured (missing OPENAI_API_KEY)")
        print("Set OPENAI_API_KEY in .env to enable learning")

    # ===== RUN 2: Validation with Procedure Application =====
    print("\nRUN 2: Independent Execution (Validation Phase)")
    print("-" * 70)

    # Retrieve candidate procedures for validation
    candidate_procedures = []
    if trodn.procedure_retriever:
        print("Retrieving candidate procedures for validation...")
        try:
            # Create a temporary experience just for retrieval (don't finish it yet)
            temp_exp = trodn.experience(
                "Fetch a customer profile from the partner API",
                agent_id="customer-operations-agent",
                task_type="customer_data_retrieval",
                context={"demo": "openai_agents", "customer_id": "customer-456", "run": 2},
            )
            
            # Retrieve using this context BEFORE finishing
            deliveries = temp_exp.recall(context={"validation": True})
            if deliveries:
                print(f"Found {len(deliveries)} candidate procedure(s)")
                candidate_procedures = list(deliveries)
            else:
                print("(No candidate procedures yet)")
            
            # Now finish it
            temp_exp.finish(OutcomeStatus.SUCCESS, summary="Used for retrieval only")
        except Exception as e:
            print(f"Could not retrieve candidates: {e}")

    # Execute Run 2 with candidate procedures
    exp2, status2, output2 = await execute_agent_run(
        trodn, 2, "customer-456", retrieved_procedures=candidate_procedures
    )
    print(f"\nRun 2 completed: {status2.value}")
    print(f"Output: {output2[:80]}...")
    if candidate_procedures:
        print(f"Procedures evaluated: {len(candidate_procedures)}")

    if trodn.learning_coordinator:
        print("\nLearning cycle (validating procedures from Run 1)...")
        learning_cycle = LearningCycle(
            metadata={
                "goal": "Validate procedures learned in Run 1",
                "task_type": "customer_data_retrieval",
            }
        )

        learned_cycle = await trodn.learn(learning_cycle)
        print(f"Validation completed")
        print(f"  Cycle ID: {learned_cycle.id[:8]}...")
        print(f"  Status: {learned_cycle.status.value}")
        print(f"  Versions validated: {learned_cycle.metrics.versions_validated}")
        print(f"  Promoted procedures: {len(learned_cycle.candidate_procedure_ids)}")

    # ===== RUN 3: Retrieval & Application of Promoted Procedures =====
    print("\nRUN 3: Later Execution (Application Phase)")
    print("-" * 70)

    promoted_procedures = []
    if trodn.procedure_retriever:
        print("Retrieving promoted procedures...")
        try:
            temp_exp3 = trodn.experience(
                "Fetch a customer profile from the partner API",
                agent_id="customer-operations-agent",
                task_type="customer_data_retrieval",
                context={"demo": "openai_agents", "customer_id": "customer-789", "run": 3},
            )
            
            # Retrieve BEFORE finishing
            deliveries = temp_exp3.recall(
                context={"task_type": "customer_data_retrieval"}
            )
            if deliveries:
                print(f"Found {len(deliveries)} promoted procedure(s)")
                for delivery in deliveries:
                    proc = delivery.retrieved_procedure.procedure if delivery.retrieved_procedure else None
                    if proc:
                        print(f"  - {proc.name} (v{proc.version}, status: {proc.latest_status})")
                promoted_procedures = list(deliveries)
            else:
                print("(No promoted procedures yet)")
            
            # Now finish it
            temp_exp3.finish(OutcomeStatus.SUCCESS, summary="Used for retrieval only")
        except Exception as e:
            print(f"Could not retrieve procedures: {e}")
    else:
        print("Retrieval not configured (missing embedding provider)")

    # Execute Run 3 with promoted procedures
    exp3, status3, output3 = await execute_agent_run(
        trodn, 3, "customer-789", retrieved_procedures=promoted_procedures
    )
    print(f"\nRun 3 completed: {status3.value}")
    print(f"Output: {output3[:80]}...")
    if promoted_procedures:
        print(f"Procedures applied: {len(promoted_procedures)}")

    # ===== Summary =====
    print("\n" + "=" * 70)
    print("SUMMARY: Complete Learning Lifecycle")
    print("=" * 70)

    print("\nExecution Summary:")
    print(f"  Run 1 (Learn):     Experience {exp1.experience.id[:8]}... - {status1.value}")
    print(f"  Run 2 (Validate):  Experience {exp2.experience.id[:8]}... - {status2.value}")
    print(f"  Run 3 (Apply):     Experience {exp3.experience.id[:8]}... - {status3.value}")

    print(f"\nDatabase: {DATABASE_PATH}")
    print(f"  Learning: {'Enabled' if trodn.learning_coordinator else 'Disabled'}")
    print(f"  Retrieval: {'Enabled' if trodn.procedure_retriever else 'Disabled'}")

    print("\nNext Steps:")
    print("  1. View results in UI dashboard")
    print("  2. Run this demo again to see procedure recognition")
    print("  3. Inspect database: sqlite3 examples/trodn.db")
    print("  4. Modify agent.py to trigger learning scenarios")

    trodn.close()


if __name__ == "__main__":
    asyncio.run(main())

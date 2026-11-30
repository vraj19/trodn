
import asyncio
from pathlib import Path

from dotenv import load_dotenv

from trodn import (
    TrodnConfig,
    create_local_trodn,
    OutcomeStatus,
    LearningCycle,
)

from agent import SimulatedBackend, build_agent, WorkflowState


env_file = Path(__file__).resolve().parents[2] / ".env"
if env_file.exists():
    load_dotenv(env_file)

DATABASE_PATH = Path(__file__).resolve().parent.parent / "trodn.db"


async def run_learning(trodn, goal: str):
    """Run a Trodn learning cycle."""

    return await trodn.learn(
        LearningCycle(
            metadata={
                "goal": goal,
                "task_type": "customer_service_resolution",
            }
        )
    )


async def run_agent(trodn, customer_request: str, customer_id: str):
    """Run one customer service workflow and record its outcome."""

    experience = trodn.experience(
        f"Handle customer service request: {customer_request}",
        agent_id="customer-service-agent",
        task_type="customer_service_resolution",
        context={
            "customer_id": customer_id,
            "request_type": "dispute_resolution",
            "customer_request": customer_request,
        },
    )

    # Retrieve procedures before graph execution.
    deliveries = experience.recall(
        context={
            "task_type": "customer_service_resolution",
        }
    )
    deliveries_list = list(deliveries)

    backend = SimulatedBackend()
    agent = build_agent(experience, backend)

    state: WorkflowState = {
        "customer_request": customer_request,
        "customer_id": customer_id,
        "intent": "",
        "required_action": "",
        "account_info": {},
        "transactions": {},
        "evaluation": "",
        "route": "",
        "execution_result": {},
        "applied_procedure_name": "",
        "selected_procedure_index": None,
        "verification": "",
        "final_status": "",
        "experience": experience,
        "backend": backend,
        "retrieved_procedures": deliveries_list,
        "applied_procedures": [],
    }

    try:
        result = await agent.run(state)

        outcome_status = (
            OutcomeStatus.SUCCESS
            if result["final_status"] in {"resolved", "escalated"}
            else OutcomeStatus.FAILURE
        )

        experience.finish(
            outcome_status,
            summary=result.get("verification", "Workflow completed"),
        )

        applied_procedures = result.get("applied_procedures", [])

        return (
            outcome_status,
            result,
            deliveries_list,
            len(applied_procedures),
        )

    except Exception:
        experience.finish(
            OutcomeStatus.FAILURE,
            summary="LangGraph execution failed",
        )
        raise


def print_run_result(
    label: str,
    status: OutcomeStatus,
    result: dict,
    deliveries: list,
    applied_count: int,
) -> None:
    print(f"\n{label}")
    print(f"Execution status: {status.value}")
    print(f"Route taken: {result.get('route', 'unknown')}")
    print(f"Final outcome: {result.get('final_status', 'unknown')}")

    execution = result.get("execution_result", {})
    print(f"Backend result: {execution.get('status', 'unknown')}")

    applied_procedures = result.get("applied_procedures", [])

    if applied_procedures:
        print("Applied procedures:")
        for name in applied_procedures:
            print(f"  - {name}")

    print(f"Procedures retrieved: {len(deliveries)}")
    print(f"Procedures applied: {applied_count}")


def print_learning_result(cycle) -> None:
    print(f"Procedures extracted: {cycle.metrics.procedures_extracted}")
    print(f"Versions validated: {cycle.metrics.versions_validated}")

    if cycle.candidate_procedure_ids:
        print(f"Candidate procedures: {cycle.candidate_procedure_ids}")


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
    """Demonstrate LangGraph conditional routing and Trodn learning."""

    if config is None:
        config = TrodnConfig(database_path=DATABASE_PATH)

    trodn = create_local_trodn(config)

    try:
        print("\n" + "=" * 70)
        print("TRODN + LangGraph Customer Service Demo")
        print("Multi-step workflow with conditional routing and learning.")
        print("=" * 70)

        # RUN 1: Execute the first customer dispute.
        print("\n[RUN 1] Execute first customer dispute")
        print("-" * 70)

        run1 = await run_agent(
            trodn,
            customer_request="I was charged twice for my order on Nov 28",
            customer_id="customer-001",
        )

        status1, result1, deliveries1, applied1 = run1

        print_run_result(
            "Run 1 result",
            status1,
            result1,
            deliveries1,
            applied1,
        )

        print("\nTrodn learning cycle")
        cycle1 = await run_learning(
            trodn,
            "Learn from customer dispute resolution",
        )
        print_learning_result(cycle1)

        # RUN 2: Try to retrieve and use a learned strategy.
        print("\n[RUN 2] Handle another customer dispute using available procedures")
        print("-" * 70)

        run2 = await run_agent(
            trodn,
            customer_request="Transaction on Nov 27 is showing wrong amount",
            customer_id="customer-002",
        )

        status2, result2, deliveries2, applied2 = run2

        print_run_result(
            "Run 2 result",
            status2,
            result2,
            deliveries2,
            applied2,
        )
        print_retrieved_procedures(deliveries2)

        print("\nTrodn learning cycle: evaluate application evidence")
        cycle2 = await run_learning(
            trodn,
            "Evaluate customer service procedures applied during Run 2",
        )
        print_learning_result(cycle2)

        # RUN 3: Handle an account verification request.
        print("\n[RUN 3] Handle account verification request")
        print("-" * 70)

        run3 = await run_agent(
            trodn,
            customer_request="I need help with account verification",
            customer_id="customer-003",
        )

        status3, result3, deliveries3, applied3 = run3

        print_run_result(
            "Run 3 result",
            status3,
            result3,
            deliveries3,
            applied3,
        )
        print_retrieved_procedures(deliveries3)

        print("\nTrodn learning cycle: evaluate further evidence")
        cycle3 = await run_learning(
            trodn,
            "Evaluate further customer service execution evidence",
        )
        print_learning_result(cycle3)

        # Summary.
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)

        print(f"\nDatabase: {DATABASE_PATH}")
        print(
            f"Learning: "
            f"{'Configured' if trodn.learning_coordinator else 'Unavailable'}"
        )
        print(
            f"Retrieval: "
            f"{'Configured' if trodn.procedure_retriever else 'Unavailable'}"
        )

        print("\nExecution summary:")

        for number, run in enumerate((run1, run2, run3), start=1):
            status, result, deliveries, applied = run

            print(
                f"  Run {number}: "
                f"status={status.value}, "
                f"route={result.get('route', 'unknown')}, "
                f"outcome={result.get('final_status', 'unknown')}, "
                f"retrieved={len(deliveries)}, "
                f"applied={applied}"
            )

        print("\nExplore the results in the Trodn UI:")
        print("  http://localhost:5173")
        print("  - Routing decisions and outcomes")
        print("  - Experience execution traces")
        print("  - Procedure lifecycle")
        print("  - Application and validation evidence")

    finally:
        trodn.close()


if __name__ == "__main__":
    asyncio.run(main())

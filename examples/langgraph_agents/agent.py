
import asyncio
import json
import os
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

from trodn.experience import ExperienceHandle
from trodn import EventType


class SimulatedBackend:
    """Simulates customer service backend with account and transaction data."""

    def __init__(self):
        self.refund_attempts = 0

    def fetch_account(self, customer_id: str) -> dict:
        return {
            "customer_id": customer_id,
            "name": "Demo Customer",
            "account_status": "active",
            "account_balance": 1500.00,
        }

    def fetch_transactions(self, customer_id: str) -> dict:
        return {
            "customer_id": customer_id,
            "recent_transactions": [
                {"date": "2024-11-28", "type": "purchase", "amount": -50.00},
                {"date": "2024-11-27", "type": "deposit", "amount": 500.00},
            ],
            "disputes": ["Transaction on 2024-11-28 for $50"],
        }

    def execute_refund(self, customer_id: str, amount: float) -> dict:
        return {
            "status": "success",
            "refund_amount": amount,
            "new_balance": 1550.00,
            "reference": "REFUND-123456",
        }

    async def attempt_refund(self, customer_id: str, amount: float) -> dict:
        """First attempt returns a transient 429; subsequent attempt succeeds."""
        self.refund_attempts += 1

        if self.refund_attempts == 1:
            return {
                "status": "failed",
                "error": "http_429",
                "retry_after": 0.5,
            }

        return {
            "status": "success",
            "refund_amount": amount,
            "new_balance": 1550.00,
            "reference": "REFUND-123456",
            "retry_count": self.refund_attempts - 1,
        }

    def escalate_to_human(self, customer_id: str, reason: str) -> dict:
        return {
            "status": "escalated",
            "ticket_id": "TICKET-789",
            "reason": reason,
            "assigned_to": "support_team",
        }


class WorkflowState(TypedDict):
    """State passed between LangGraph nodes."""

    customer_request: str
    customer_id: str

    intent: str
    required_action: str

    account_info: dict
    transactions: dict

    evaluation: str
    route: str

    execution_result: dict
    applied_procedure_name: str
    selected_procedure_index: int | None

    verification: str
    final_status: str

    experience: ExperienceHandle
    backend: SimulatedBackend
    retrieved_procedures: list
    applied_procedures: list


class CustomerServiceAgent:
    """LangGraph customer service workflow guided by Trodn procedures."""

    def __init__(
        self,
        llm: BaseChatModel,
        experience: ExperienceHandle,
        backend: SimulatedBackend,
    ):
        self.llm = llm
        self.experience = experience
        self.backend = backend
        self.graph = self._build_graph()

    @staticmethod
    def _response_text(response: Any) -> str:
        content = response.content

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            return "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )

        return str(content)

    @staticmethod
    def _parse_json(content: str) -> dict | None:
        """Parse a JSON object, returning None for invalid responses."""

        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return None

        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _procedure_details(delivery: Any) -> tuple[str, str]:
        retrieved = delivery.retrieved_procedure
        procedure = retrieved.procedure if retrieved else None

        if procedure is None:
            return "", ""

        return (
            procedure.name,
            getattr(procedure, "description", "") or "",
        )

    def _procedure_context(self, deliveries: list) -> str:
        if not deliveries:
            return "No previously learned procedures are available."

        sections = []

        for index, delivery in enumerate(deliveries, start=1):
            name, description = self._procedure_details(delivery)

            if not name:
                continue

            sections.append(
                f"Procedure index: {index}\n"
                f"Name: {name}\n"
                f"Description: {description}"
            )

        return "\n\n".join(sections) or (
            "No usable procedure descriptions are available."
        )

    def _record_event(
        self,
        state: WorkflowState,
        event_name: str,
        details: dict,
    ) -> None:
        state["experience"].record_event(
            event_name,
            event_type=EventType.ACTION,
            input=details.get("input", {}),
            output=details.get("output", {}),
            metadata={
                "integration": "langgraph",
                "phase": event_name.split("_")[0],
            },
        )

    def _mark_procedure_applied(
        self,
        state: WorkflowState,
        index: int | None,
    ) -> str:
        """Record application against the exact retrieved delivery."""

        if index is None:
            return ""

        deliveries = state["retrieved_procedures"]

        if index < 1 or index > len(deliveries):
            return ""

        delivery = deliveries[index - 1]
        name, _ = self._procedure_details(delivery)

        if not name:
            return ""

        delivery.mark_used()
        return name

    def _build_graph(self):
        graph = StateGraph(WorkflowState)

        graph.add_node("analyze", self._analyze_request)
        graph.add_node("gather", self._gather_information)
        graph.add_node("evaluate", self._evaluate_and_route)
        graph.add_node("resolve", self._execute_resolve)
        graph.add_node("recover", self._execute_recover)
        graph.add_node("escalate", self._execute_escalate)
        graph.add_node("verify", self._verify_outcome)

        graph.add_edge(START, "analyze")
        graph.add_edge("analyze", "gather")
        graph.add_edge("gather", "evaluate")

        graph.add_conditional_edges(
            "evaluate",
            self._route_decision,
            {
                "resolve": "resolve",
                "recover": "recover",
                "escalate": "escalate",
            },
        )

        graph.add_edge("resolve", "verify")
        graph.add_edge("recover", "verify")
        graph.add_edge("escalate", "verify")
        graph.add_edge("verify", END)

        return graph.compile()

    async def _analyze_request(self, state: WorkflowState) -> dict:
        prompt = f"""Analyze this customer request.

Customer request: {state["customer_request"]}
Customer ID: {state["customer_id"]}

Return JSON:
{{"intent": "...", "required_action": "..."}}
"""

        response = await self.llm.ainvoke(prompt)
        parsed = self._parse_json(self._response_text(response))

        if parsed is None:
            parsed = {
                "intent": "refund_request",
                "required_action": "Process dispute",
            }

        self._record_event(
            state,
            "analyze_request",
            {
                "input": {"request": state["customer_request"]},
                "output": parsed,
            },
        )

        return {
            "intent": parsed.get("intent", ""),
            "required_action": parsed.get("required_action", ""),
        }

    async def _gather_information(self, state: WorkflowState) -> dict:
        account = state["backend"].fetch_account(state["customer_id"])
        transactions = state["backend"].fetch_transactions(
            state["customer_id"]
        )

        self._record_event(
            state,
            "gather_information",
            {
                "input": {"customer_id": state["customer_id"]},
                "output": {
                    "account": account,
                    "transactions": transactions,
                },
            },
        )

        return {
            "account_info": account,
            "transactions": transactions,
        }

    async def _evaluate_and_route(self, state: WorkflowState) -> dict:
        procedure_context = self._procedure_context(
            state["retrieved_procedures"]
        )

        prompt = f"""Evaluate this customer service situation.

Customer request:
{state["customer_request"]}

Account:
{state["account_info"]}

Transactions:
{state["transactions"]}

Previously learned procedures:
{procedure_context}

Choose one route:
- resolve: perform a straightforward refund
- recover: handle a transient failure using a recovery strategy
- escalate: hand the case to a human

If a retrieved procedure is relevant, select its one-based index.
Only select a procedure if its guidance will actually be used by
the chosen route. Otherwise use null.

Return JSON only:
{{
    "route": "resolve",
    "procedure_index": null,
    "reason": "..."
}}
"""

        response = await self.llm.ainvoke(prompt)
        decision = self._parse_json(self._response_text(response))

        if decision is None:
            decision = {
                "route": "resolve",
                "procedure_index": None,
                "reason": "Fallback route",
            }

        route = decision.get("route")

        if route not in {"resolve", "recover", "escalate"}:
            route = "resolve"

        selected_index = decision.get("procedure_index")

        if (
            not isinstance(selected_index, int)
            or isinstance(selected_index, bool)
            or selected_index < 1
            or selected_index > len(state["retrieved_procedures"])
        ):
            selected_index = None

        # Only the recovery route consumes procedure guidance in this demo.
        if route != "recover":
            selected_index = None

        self._record_event(
            state,
            "evaluate_and_route",
            {
                "input": {
                    "procedures_available": len(
                        state["retrieved_procedures"]
                    ),
                },
                "output": {
                    "route": route,
                    "procedure_index": selected_index,
                    "reason": decision.get("reason", ""),
                },
            },
        )

        return {
            "evaluation": decision.get("reason", ""),
            "route": route,
            "selected_procedure_index": selected_index,
        }

    def _route_decision(self, state: WorkflowState) -> str:
        return state["route"]

    async def _execute_resolve(self, state: WorkflowState) -> dict:
        result = state["backend"].execute_refund(
            state["customer_id"],
            50.00,
        )

        self._record_event(
            state,
            "execute_resolve",
            {
                "input": {
                    "customer_id": state["customer_id"],
                    "action": "refund",
                },
                "output": result,
            },
        )

        return {
            "execution_result": result,
            "applied_procedure_name": "",
            "applied_procedures": list(state["applied_procedures"]),
        }

    async def _execute_recover(self, state: WorkflowState) -> dict:
        backend = state["backend"]

        index = state["selected_procedure_index"]
        procedure_name = ""
        procedure_guidance = ""

        if index is not None:
            delivery = state["retrieved_procedures"][index - 1]
            procedure_name, procedure_guidance = self._procedure_details(
                delivery
            )

        # First attempt.
        attempt_1 = await backend.attempt_refund(
            state["customer_id"],
            50.00,
        )

        self._record_event(
            state,
            "refund_attempt_1",
            {
                "input": {"customer_id": state["customer_id"]},
                "output": attempt_1,
            },
        )

        result = attempt_1
        applied_name = ""

        if attempt_1["status"] == "failed":
            retry_after = attempt_1.get("retry_after", 0.5)

            if (
                not isinstance(retry_after, (int, float))
                or isinstance(retry_after, bool)
                or retry_after < 0
            ):
                retry_after = 0.5

            should_retry = True
            wait_seconds = float(retry_after)
            valid_procedure_plan = False
            plan = None

            if procedure_name and procedure_guidance:
                prompt = f"""A refund attempt failed with a transient HTTP 429.

Retrieved procedure:
Name: {procedure_name}
Guidance: {procedure_guidance}

Server retry_after value: {retry_after} seconds.

Determine whether the retrieved procedure explicitly instructs
the agent to retry after a transient rate-limit failure.

Only set procedure_followed to true if the procedure's actual
guidance supports the retry action.

The retry must respect the server retry_after value.
Do not claim the procedure was followed if its guidance is
insufficient or unrelated.

Return JSON only:
{{
    "procedure_followed": false,
    "retry": true,
    "wait_seconds": {retry_after},
    "reason": "..."
}}
"""

                response = await self.llm.ainvoke(prompt)
                plan = self._parse_json(self._response_text(response))

                if plan is not None:
                    retry_value = plan.get("retry")
                    wait_value = plan.get("wait_seconds")
                    procedure_followed = plan.get("procedure_followed")

                    valid_plan = (
                        isinstance(retry_value, bool)
                        and isinstance(wait_value, (int, float))
                        and not isinstance(wait_value, bool)
                        and wait_value >= 0
                    )

                    if valid_plan:
                        should_retry = retry_value
                        wait_seconds = max(
                            float(retry_after),
                            float(wait_value),
                        )

                        valid_procedure_plan = (
                            procedure_followed is True
                            and retry_value is True
                        )

            # If the procedure-guided response is invalid, use the
            # baseline retry policy. Do not count it as procedure use.
            if not should_retry:
                self._record_event(
                    state,
                    "recovery_decision",
                    {
                        "input": {
                            "procedure": procedure_name or None,
                            "plan": plan,
                        },
                        "output": {
                            "retry": False,
                            "reason": "Recovery plan declined retry.",
                        },
                    },
                )

            else:
                self._record_event(
                    state,
                    "recovery_backoff",
                    {
                        "input": {
                            "server_retry_after": retry_after,
                            "procedure": procedure_name or None,
                        },
                        "output": {
                            "wait_seconds": wait_seconds,
                        },
                    },
                )

                await asyncio.sleep(wait_seconds)

                result = await backend.attempt_refund(
                    state["customer_id"],
                    50.00,
                )

                self._record_event(
                    state,
                    "refund_attempt_2",
                    {
                        "input": {"customer_id": state["customer_id"]},
                        "output": result,
                    },
                )

                # Record application only when the response explicitly
                # confirms that the retrieved guidance was followed.
                if valid_procedure_plan and procedure_name:
                    applied_name = self._mark_procedure_applied(
                        state,
                        index,
                    )

        self._record_event(
            state,
            "execute_recover",
            {
                "input": {
                    "customer_id": state["customer_id"],
                    "procedure": procedure_name or None,
                },
                "output": {
                    "result": result,
                    "applied_procedure": applied_name or None,
                },
            },
        )

        applied_procedures = list(state["applied_procedures"])

        if applied_name:
            applied_procedures.append(applied_name)

        return {
            "execution_result": result,
            "applied_procedure_name": applied_name,
            "applied_procedures": applied_procedures,
        }

    async def _execute_escalate(self, state: WorkflowState) -> dict:
        result = state["backend"].escalate_to_human(
            state["customer_id"],
            f"Complex case: {state['required_action']}",
        )

        self._record_event(
            state,
            "execute_escalate",
            {
                "input": {
                    "customer_id": state["customer_id"],
                    "reason": state["required_action"],
                },
                "output": result,
            },
        )

        return {
            "execution_result": result,
            "applied_procedure_name": "",
            "applied_procedures": list(state["applied_procedures"]),
        }

    async def _verify_outcome(self, state: WorkflowState) -> dict:
        execution_status = state["execution_result"].get("status")

        if execution_status == "success":
            final_status = "resolved"
        elif execution_status == "escalated":
            final_status = "escalated"
        else:
            final_status = "failed"

        summary = (
            f"Route: {state['route']}, "
            f"Status: {final_status}"
        )

        self._record_event(
            state,
            "verify_outcome",
            {
                "input": {
                    "execution_result": state["execution_result"],
                },
                "output": {
                    "final_status": final_status,
                    "summary": summary,
                },
            },
        )

        return {
            "verification": summary,
            "final_status": final_status,
        }

    async def run(self, state: WorkflowState) -> WorkflowState:
        return await self.graph.ainvoke(state)


def build_agent(
    experience: ExperienceHandle,
    backend: SimulatedBackend,
) -> CustomerServiceAgent:
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0.3,
    )

    return CustomerServiceAgent(llm, experience, backend)

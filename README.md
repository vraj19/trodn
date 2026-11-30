# Trodn

**Your agent runs tasks. Trodn learns.**

*A local-first, framework-agnostic procedural learning layer for AI agents.*

Trodn records execution evidence, diagnoses outcomes, extracts reusable procedures, retrieves relevant procedures for future runs, and tracks their validation and reliability over time.

Learned procedures remain available across future runs, sessions, and frameworks, allowing agents to build on experience rather than rediscover successful approaches.

## Trodn Console

Visualize agent experiences, learned procedures, and their validation and reliability.

**Procedure Library**

Browse discovered procedures, their descriptions, versions, and validation status.
![Trodn Console Overview](docs/images/console-overview.png)

---

**Procedure Application Reliability**

Track successful and failed applications, eligible runs, and the reliability of learned procedures over time.
![Procedure Reliability](docs/images/procedure-reliability.png)

## Repository Layout

- `packages/trodn-sdk`: Public SDK (`from trodn import ...`)
- `packages/trodn-core`: Core learning/retrieval pipeline
- `packages/trodn-integrations`: Provider integrations (LLM, embeddings)
- `apps/trodn_console/backend`: Backend for the Trodn console UI
- `apps/trodn_console/frontend`: Console frontend
- `examples/`: End-to-end framework demos

## Prerequisites

- Python 3.10+
- Node.js + npm (for console frontend)
- `uv` for Python workspace/dependency management
- `OPENAI_API_KEY` in `.env` when using OpenAI-backed learning/retrieval components

## Installation

Clone the repository:

```bash
git clone https://github.com/vraj19/trodn.git
cd trodn
```

From the repository root:

```bash
uv sync --all-extras
```

Set environment variables:

```bash
cp .env.example .env
# add OPENAI_API_KEY=...
```

## Quick Usage (SDK)

```python
import asyncio

from trodn import TrodnConfig, create_local_trodn, OutcomeStatus, LearningCycle

async def main():
    config = TrodnConfig(database_path="examples/trodn.db")
    trodn = create_local_trodn(config)

    experience = trodn.experience(
        "Handle customer request",
        agent_id="my-agent",
        task_type="customer_service_resolution",
        context={"customer_id": "customer-001"},
    )

    deliveries = experience.recall(context={"task_type": "customer_service_resolution"})

    # Retrieved procedures can be evaluated by your application.
    # Mark a delivery as used only when the agent actually applies
    # the retrieved procedure, not when it is merely retrieved or considered.

    experience.finish(OutcomeStatus.SUCCESS, summary="Resolved request")

    # optional learning cycle
    cycle = await trodn.learn(
        LearningCycle(
            metadata={"goal": "Learn from recent successful runs", "task_type": "customer_service_resolution"}
        )
    )

    trodn.close()

asyncio.run(main())
```

## Run Examples

OpenAI Agents demo:

```bash
uv run python examples/openai_agents/demo.py
```

LangGraph demo:

```bash
uv run python examples/langgraph_agents/demo.py
```

Example READMEs:

- [OpenAI Agents example](examples/openai_agents/README.md)
- [LangGraph example](examples/langgraph_agents/README.md)

## Console UI

Start backend:

```bash
TRODN_DB_PATH=examples/trodn.db uv run uvicorn apps.trodn_console.backend.app:app --port 8000
```

Start frontend (new terminal):

```bash
npm run console:dev
```

Open:

```text
http://localhost:5173
```


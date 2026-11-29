# Trodn + OpenAI Agents SDK Demo

This example demonstrates Trodn's learning lifecycle integrated with an OpenAI Agents SDK agent. Trodn records agent execution, extracts procedures from experiences, validates them, and applies them in future runs.

## What This Demonstrates

- Agent execution recording with full experience capture
- Experience management via ExperienceHandle for tool calls, inputs, outputs, and outcomes
- Learning cycles that extract reusable procedures from recorded experiences
- Procedure delivery and tracking (applied vs. withheld)
- Validation and promotion of procedures based on evidence
- Local SQLite persistence

## Scenario

A customer operations agent retrieves customer profiles from a simulated partner API across three phases:

1. **Run 1 (Learn)**: Agent executes task. Trodn records all events and runs a learning cycle to extract candidate procedures.

2. **Run 2 (Validate)**: Trodn retrieves candidate procedures and delivers them to the agent. A validation learning cycle promotes procedures based on evidence.

3. **Run 3 (Apply)**: Agent receives and applies promoted procedures with full tracking.

## Setup

Install dependencies from repository root:

```bash
uv sync --all-extras
```

## Run

```bash
uv run python examples/openai_agents/demo.py
```

The demo uses a hardcoded database path at `examples/trodn.db`.This shared database is used by all framework examples.

## View Results in UI

The UI requires both a backend (FastAPI) and frontend.

**Terminal 1 - Start the backend:**

```bash
TRODN_DB_PATH=examples/trodn.db uv run uvicorn apps.trodn_console.backend.app:app --port 8000
```

**Terminal 2 - Start the frontend:**

```bash
npm run console:dev
```

Open `http://localhost:5173` to explore experiences, learning cycles, procedures, and deliveries. The backend reads `TRODN_DB_PATH` to determine which database to query.

## Database Schema

- **experiences**: Recorded agent executions with task and outcome
- **execution_events**: Individual tool calls, inputs, outputs
- **learning_cycles**: Learning runs that extract and validate procedures
- **diagnoses**: Findings extracted from experiences
- **procedure_versions**: Candidate, validated, and promoted procedures
- **delivery_records**: Tracking of procedure application or withholding

## Extending the Demo

To trigger procedure extraction, modify `agent.py` to introduce a recoverable failure:

```python
if self.attempts == 1:
    return {"status_code": 429, "retry_after_seconds": 0.1}
```

This creates a scenario where Trodn extracts a "Retry on rate limit" procedure. Run 1 will encounter the failure, Run 2 will validate it, and Run 3 will apply the promoted procedure.

Inspect the database to verify:

```bash
sqlite3 examples/trodn.db
SELECT * FROM procedure_versions WHERE status = 'PROMOTED';
SELECT * FROM delivery_records;
```

## Architecture

```
OpenAI Agents SDK Agent
        |
        v
  Trodn ExperienceHandle
        |
        +---> record_event()  → Execution Events
        |
        +---> finish()  → Outcome
        |
        +---> recall()  → Procedure Retriever
        |
        v
   Learning Cycle
        |
   +----+-----+
   |          |
Diagnose  Extraction
   |          |
   v          v
Findings  Candidate Procedures
              |
              v
         Validation from
        Procedure Applications
              |
              v
         Status: PROMOTED
              |
              v
        Reused in Run 3
```

## Files

- **demo.py**: Three-phase orchestration with learning and retrieval
- **agent.py**: Customer operations agent and simulated partner API
- **.env.example**: Environment configuration template

## Next Steps

1. Run the demo: `uv run python examples/openai_agents/demo.py`
2. View in UI: `uv run python -m apps.ui --db-path examples/trodn.db`
3. Inspect database: `sqlite3 examples/trodn.db`
4. Add a failure scenario in `agent.py` to trigger learning
5. Run multiple times to observe procedure recognition across runs
6. Use as template for integrating Trodn with your own agents

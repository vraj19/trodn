# Trodn + OpenAI Agents SDK Demo

This example demonstrates how to integrate Trodn into an OpenAI Agents SDK agent. The agent executes tasks, Trodn records experiences, extracts reusable procedures, validates them, and applies them in future runs.

## What This Demonstrates

- **Experience recording**: Agent execution with full event capture
- **Procedure retrieval**: Agents retrieve candidate and validated procedures
- **Explicit application tracking**: Agent explicitly reports which procedures it follows
- **Learning cycles**: Extract procedures from success, validate with application evidence, promote with reliability
- **Three-phase workflow**: Learn → Validate → Reuse

## Scenario

A customer operations agent fetches customer profiles from a simulated partner API that returns HTTP 429 (rate limit) on first attempt.

**Run 1 (Learn)**: Agent fails without retry strategy. Trodn records the failure and extracts a "retry with backoff" procedure.

**Run 2 (Validate)**: Agent retrieves the candidate procedure, explicitly applies it, and succeeds. Trodn validates using application evidence.

**Run 3 (Reuse)**: Agent retrieves the validated procedure, applies it again, building reliability evidence.

## Setup

Install dependencies from repository root:

```bash
uv sync --all-extras
```

## Run

```bash
uv run python examples/openai_agents/demo.py
```

The demo uses a database at `examples/trodn.db`, shared by all framework examples.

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

Open `http://localhost:5173` to explore experiences, procedures, and validation status.

## How Integration Works

### 1. Initialize Trodn
```python
from trodn import TrodnConfig, create_local_trodn
config = TrodnConfig(database_path="./trodn.db")
trodn = create_local_trodn(config)
```

### 2. Create Experience and Retrieve Procedures
```python
experience = trodn.experience(
    "Description of agent task",
    agent_id="your-agent",
    task_type="your_task_type",
)

procedures = experience.recall(
    context={"task_type": "your_task_type"}
)
```

### 3. Record Events as Agent Executes
In your agent tools, record events:
```python
@tool
async def your_tool(ctx, ...):
    result = await do_work()
    ctx.context.experience.record_event(
        "event_name",
        event_type=EventType.ACTION,
        input={...},
        output=result,
    )
    return result
```

### 4. Mark Applied Procedures and Finish
```python
# Record which procedures the agent actually applied
for delivery in context.applied_procedures:
    delivery.mark_used()

# Finish with outcome
from trodn import OutcomeStatus
experience.finish(
    OutcomeStatus.SUCCESS,
    summary="What happened"
)
```

### 5. Run Learning Cycles
```python
from trodn import LearningCycle
cycle = await trodn.learn(
    LearningCycle(metadata={"goal": "...", "task_type": "..."})
)
```

## Key Files

- **demo.py**: Three-run orchestration with learning cycles after each run
- **agent.py**: Customer operations agent with three tools:
  - `fetch_customer_profile`: Calls partner API, records events
  - `wait_before_retry`: Explicit retry backoff, records delay
  - `report_procedure_applied`: Agent reports when it follows a procedure
- **DemoContext**: Developer-created context holding experience, API client, and procedure tracking

## Database Schema

- **experiences**: Agent execution records with task context and outcomes
- **execution_events**: Individual actions (tool calls, inputs, outputs)
- **learning_cycles**: Learning runs with extraction and validation results
- **procedure_versions**: Extracted procedures with CANDIDATE/UNDER_VALIDATION/PROMOTED status
- **delivery_records**: Tracking of procedure application

## What Developers Need to Know

**Three responsibilities:**
1. Initialize Trodn
2. Record events via `experience.record_event()` as your agent executes
3. Mark procedures applied via `delivery.mark_used()` and finish with outcome

**Everything else** (learning, extraction, validation, promotion) happens inside Trodn.

**No internal imports needed:**
```python
# Public SDK exports what developers need
from trodn import TrodnConfig, create_local_trodn, OutcomeStatus, LearningCycle, EventType
```

## Extending the Demo

The simulated API already enforces rate-limiting:
- First request: HTTP 429 with retry_after_seconds
- Subsequent requests (after wait): HTTP 200 success

To add your own scenario:
1. Modify `SimulatedPartnerAPI` to introduce a different failure
2. Create a new tool that records the event
3. Update agent instructions to handle the scenario
4. Run learning cycles to validate the procedure

## Next Steps

1. Run the demo: `uv run python examples/openai_agents/demo.py`
2. View results: Open `http://localhost:5173` after starting the UI
3. Inspect database: `sqlite3 examples/trodn.db "SELECT * FROM procedure_versions;"`
4. Use as template for your own agent integration

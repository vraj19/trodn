# Trodn + OpenAI Agents SDK Demo

This example demonstrates how to integrate Trodn into an OpenAI Agents SDK agent. The agent executes tasks, Trodn records experiences, extracts reusable procedures, validates them, and applies them in future runs.

## Scenario

A customer operations agent fetches customer profiles from a simulated partner API that returns HTTP 429 (rate limit) on first attempt.

**Run 1 (Learn)**: Agent executes the task successfully after handling the initial rate-limit response. Trodn records the experience and extracts a candidate procedure.

**Run 2 (Evaluate)**: AAgent retrieves the candidate procedure and explicitly applies it. Trodn records the application and resulting outcome as independent validation evidence.

**Run 3 (Reuse / Evidence)**: Agent retrieves the procedure again and applies it, adding more independent application evidence.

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

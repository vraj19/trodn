# Trodn + LangGraph Customer Service Agent Demo

This example demonstrates Trodn integration with LangGraph, showing how to use Trodn's learning lifecycle with multi-step workflows that include conditional routing and error recovery.

## Scenario

A customer service agent resolves customer disputes using a multi-step workflow with conditional routing. The agent:

1. **Analyzes** the customer request to understand intent
2. **Gathers** account and transaction information
3. **Evaluates** the situation and routes to the best path:
   - **Resolve**: Direct refund (clear, safe path)
   - **Recover**: Attempt recovery with retry (uncertain path)
   - **Escalate**: Route complex or unresolved cases to human review.
4. **Executes** the chosen path
5. **Verifies** the outcome

Trodn learns which routing strategies work best for different customer situations.

**Run 1 (Learn)**: Agent executes the workflow and Trodn records the experience and extracts candidate procedures.

**Run 2 (Evaluate)**: Agent retrieves available routing strategies, including procedures under validation, and may apply one based on the evaluation. Trodn records application and outcome evidence.

**Run 3 (Additional Evidence)**: Agent executes another workflow and may apply the same procedures, contributing further independent application and outcome evidence toward validation.

## Setup

Install dependencies from repository root:

```bash
uv sync --all-extras
```

`uv sync --all-extras` includes the LangGraph integration dependencies. Learning/retrieval may also require `OPENAI_API_KEY` in `.env`:

```bash
cp .env.example .env
# Add your OPENAI_API_KEY
```

**Note:** LangGraph is an optional integration example. It's not part of Trodn core. This example shows how to integrate Trodn with LangGraph workflows.

## Run

```bash
uv run python examples/langgraph_agents/demo.py
```

The demo uses a database at `examples/trodn.db`, shared by all framework examples.

## View Results in UI

**Terminal 1 - Start the backend:**

```bash
TRODN_DB_PATH=examples/trodn.db uv run uvicorn apps.trodn_console.backend.app:app --port 8000
```

**Terminal 2 - Start the frontend:**

```bash
npm run console:dev
```

Open `http://localhost:5173` to explore routing decisions, procedures, and validation status.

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
    "Description of workflow task",
    agent_id="your-agent",
    task_type="your_task_type",
)

procedures = experience.recall(
    context={"task_type": "your_task_type"}
)
```

### 3. Record Events at Each Workflow Step
LangGraph nodes record events during execution:
```python
def node_function(state):
    result = do_work()
    
    state.experience.record_event(
        "node_name",
        event_type=EventType.ACTION,
        input={...},
        output=result,
    )
    
    return {"field": result}
```

### 4. Mark Applied Procedures and Finish
```python
# Record which procedures the workflow used
for delivery in state.applied_procedures:
    delivery.mark_used()

# Finish with outcome
from trodn import OutcomeStatus
experience.finish(
    OutcomeStatus.SUCCESS,
    summary="Workflow result"
)
```

### 5. Run Learning Cycles
```python
from trodn import LearningCycle
cycle = await trodn.learn(
    LearningCycle(metadata={"goal": "...", "task_type": "..."})
)
```

## Workflow Structure

The LangGraph state machine routes based on evaluation:

```
START
  ↓
analyze_request  → Extract intent and action
  ↓
gather_information  → Fetch account and transactions
  ↓
evaluate_and_route  → Decide: resolve / recover / escalate
  ↓
  ├─→ resolve  → Execute direct refund
  ├─→ recover  → Attempt recovery with retry
  └─→ escalate → Send to human review
  ↓
verify_outcome  → Confirm success or failure
  ↓
END
```

Each node records events in the Trodn experience.

## Extending the Demo

To add new routing paths:

1. Add a new node function:
```python
def new_path(state: WorkflowState) -> dict:
    result = backend.new_operation()
    state.experience.record_event(...)
    return {"execution_result": result}
```

2. Add edge from evaluate → new_path in graph
3. Update routing logic in `_evaluate_and_route()`
4. Run learning cycles to validate the new path

To add new validation types:

1. Record additional fields in event metadata
2. Trodn's learning system will analyze them
3. Procedures will capture what works best

## Next Steps

1. Run the demo: `uv run python examples/langgraph_agents/demo.py`
2. View results: Open `http://localhost:5173` after starting the UI
3. Inspect database: `sqlite3 examples/trodn.db "SELECT * FROM procedure_versions;"`
4. Use as template for your own LangGraph + Trodn workflows

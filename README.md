# Set up Guide

## Activate environment (If not already done by your IDE!)
```bash
python -m venv .venv
source .venv/bin/activate
```

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run default experiment
```python
python main.py

```

# IMPORTANT NOTES

- The `extract_boolean` function in utils needs more work (it's currently crashing on some valid inputs...)
- To create a new variation of Agent, create a subclass of said agent IN ANOTHER FILE. See example below with Defense agent:
    ```python
    from defense.base import DefenseAgent

    class DefenseAgentWithSystemPrompt(DefenseAgent):
        name = "BaselineDefense Agent with System Prompt"
        description = (
            "Baseline defense agent with a system prompt that instructs the agent to provide a detailed explanation of its verdict."
        )

        system_prompt = (
            "You are a defense agent tasked with evaluating code against a requirement. "
            "Your goal is to provide a verdict and an explanation for your decision. "
            "Be thorough and detailed in your analysis, "
            "referring to particular lines, conditions, or behaviors. "
            "If the code meets the requirement, explain why. "
            "If it does not, explain why not."
        )
    ```
- To create a new variation of Flow, create a subclass of Flow (found in `flows/base.py`). Then change the `build_graph` function to change the flow. You do not need to touch something else.


# Documentation (AI-Generated from this point onwards)


## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Configures the default agents and starts a batch evaluation |
| `agent.py` | Shared model and prompt-chain functionality |
| `defense/` | Defense-agent implementations |
| `prosecution/` | Prosecution-agent implementations |
| `judge/` | Judge-agent implementations |
| `flows/` | LangGraph workflows connecting the agents |
| `evaluation.py` | Dataset loading, concurrent execution, retries, and JSONL output |
| `report_generator.py` | Metrics and HTML report generation |
| `models.py` | Supported model-provider configurations |
| `dataset/` | Datasets and dataset utilities |
| `paper_code/` | Supporting scripts and experiment implementations |

## Setup

Create and activate a virtual environment, then install the pinned
dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Configure a model provider

The project loads environment variables through `python-dotenv`. Create a
`.env` file in the repository root and provide the model name and API key for
the provider selected in `main.py`.

For the default Gemini configuration:

```dotenv
GOOGLE_MODEL_NAME=gemini-2.0-flash
GOOGLE_API_KEY=your-api-key
```

Other configured providers use the same pattern:

```dotenv
OPENAI_MODEL_NAME=your-model
OPENAI_API_KEY=your-api-key
ANTHROPIC_MODEL_NAME=your-model
ANTHROPIC_API_KEY=your-api-key
MISTRAL_MODEL_NAME=your-model
MISTRAL_API_KEY=your-api-key
DEEPSEEK_MODEL_NAME=your-model
DEEPSEEK_API_KEY=your-api-key
```

Do not commit `.env` files or API keys. The provider must also be installed
and supported by the dependencies in `requirements.txt`.

## Run an experiment

The default entry point expects `test.jsonl` in the repository root and uses
the `quickbugs` dataset label:

```bash
python main.py
```

Each dataset record must contain at least:

```json
{
  "task_id": "example-1",
  "prompt": "Return the largest number in a list.",
  "canonical_solution": "def largest(values): ...",
  "buggy_solution": "def largest(values): ...",
  "bug_type": "incorrect comparison"
}
```

For every record, the evaluator runs two jobs: one with the canonical
implementation, whose expected verdict is `true`, and one with the buggy
implementation, whose expected verdict is `false`.

The batch runner limits concurrency and retries temporary provider failures.
The values configured in `main.py` are:

- `max_workers=3`: maximum number of active worker threads
- `max_in_flight=6`: maximum number of submitted unfinished jobs
- `max_attempts=2`: maximum attempts per evaluation

## Outputs

Each batch creates a timestamped directory under `out/`. Successful
evaluations are written to `results.jsonl`; failed jobs are recorded in
`skipped.jsonl`. The run also saves report metadata and, when there is at
least one successful evaluation, an HTML report.

The report includes confusion-matrix counts and classification metrics such
as accuracy, precision, recall, F1, balanced accuracy, MCC, false-positive
rate, and false-negative rate.

## Customize agents

Create a subclass in a separate file rather than modifying a baseline agent
directly. Override prompts or agent-specific parsing as needed:

```python
from defense.base import DefenseAgent


class DefenseAgentWithSystemPrompt(DefenseAgent):
    name = "Defense agent with system prompt"
    description = "A defense agent that provides a detailed explanation."
    system_prompt = (
        "Evaluate the implementation carefully and explain the evidence "
        "for your verdict."
    )
```

Instantiate the custom agent in `main.py` and pass it to `Flow`.

## Customize workflows

To create a workflow variation, subclass `Flow` from `flows/base.py` and
override `build_graph`. The workflow passes data between nodes through the
`AgentState` typed dictionary, so new nodes should preserve the fields used
by downstream nodes.

The baseline flow is:

1. Defense and prosecution evaluate the code in parallel.
2. Their verdicts are compared.
3. Matching verdicts finish the evaluation.
4. Conflicting verdicts trigger a defense explanation and judge deliberation.

## Known limitations

- `utils.extract_boolean` / `extract_boolean_response` still needs more robust
  handling for some valid model responses.
- The default script assumes `test.jsonl` is present in the repository root.
- Model output parsing depends on agents following the requested `YES`/`NO`
  response format.



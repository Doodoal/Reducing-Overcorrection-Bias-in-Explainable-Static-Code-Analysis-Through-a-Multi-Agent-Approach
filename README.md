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
- To try a new prompting technique, add a `PromptSet` to the role's `prompts.py` (e.g. `defense/prompts.py`) and use it in an `Experiment` in `main.py`. See `defense/prompts.py` for the system-prompt example. Subclass an agent only if its behaviour changes, not just its wording.
- To create a new variation of Flow, create a subclass of Flow (found in `flows/base.py`). Then change the `build_graph` function to change the flow. You do not need to touch something else.
- The experiments to run are listed in `main.py` (`EXPERIMENTS`). Each one is a dataset + model + prompt set per role + flow; `grid(...)` builds every combination.


# Documentation (AI-Generated from this point onwards)


## Project structure

| Path | Purpose |
| --- | --- |
| `main.py` | Lists the experiments to run and starts them |
| `experiments.py` | `Experiment` configuration, `grid()` and `run_experiments()` |
| `experiment_report.py` | Report and hypothesis tests across all experiments of a study |
| `agent.py` | Shared agent base class: wraps a Google ADK `LlmAgent`, runner and per-run sessions |
| `defense/` | Defense agent (`base.py`) and its prompt sets (`prompts.py`) |
| `prosecution/` | Prosecution agent (`base.py`) and its prompt sets (`prompts.py`) |
| `judge/` | Judge agent (`base.py`) and its prompt sets (`prompts.py`) |
| `flows/` | Google ADK workflow graphs connecting the agents |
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

Do not commit `.env` files or API keys.

Gemini models run natively through Google ADK. The other providers go through
ADK's LiteLLM wrapper, which is not in `requirements.txt`; install it first
with `pip install litellm` if you use them.

## Run experiments

`main.py` lists the experiments in `EXPERIMENTS` and runs them all:

```bash
python main.py
```

An `Experiment` is one configuration of the study:

```python
from experiments import Experiment, grid, run_experiments
from defense import prompts as defense_prompts
from datasets import QUIXBUGS, HUMAN_EVAL
from models import GEMINI, OPENAI

EXPERIMENTS = [
    Experiment(name="baseline", dataset=QUIXBUGS, model=GEMINI),
    Experiment(name="defense-system-prompt", dataset=QUIXBUGS, model=GEMINI,
               defense=defense_prompts.WITH_SYSTEM_PROMPT),
    # One role can use a different model:
    Experiment(name="openai-judge", dataset=QUIXBUGS, model=GEMINI, judge_model=OPENAI),
]

# Or every combination; names come from the options that vary:
EXPERIMENTS = grid(
    datasets=[QUIXBUGS, HUMAN_EVAL],
    models=[GEMINI, OPENAI],
    defense=[defense_prompts.BASELINE, defense_prompts.WITH_SYSTEM_PROMPT],
)

run_experiments(EXPERIMENTS, max_workers=3, max_in_flight=6)
```

Experiments run one after the other; the evaluations inside each one run
concurrently. If an experiment fails (for example a missing API key), the
error is recorded and the next experiment still runs. `run_experiments`
returns the group folder.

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
Options given to `run_experiments` are passed to `TestDataSet.batch_run`:

- `max_workers`: maximum number of active worker threads
- `max_in_flight`: maximum number of submitted unfinished jobs
- `max_attempts`: maximum attempts per evaluation

Their defaults come from the `DEFAULT_MAX_WORKERS`, `DEFAULT_MAX_IN_FLIGHT`
and `MAX_ATTEMPTS` environment variables.

## Rate limits

Provider rate limits apply to the whole API key, so the batch handles them
together (`rate_limits.py`):

- **Short output.** Errors are printed as one line, e.g.
  `rate limit (GenerateRequestsPerMinutePerProjectPerModel-FreeTier, retry in 50s)`.
  The full message and traceback are kept in `skipped.jsonl`.
- **Shared pauses.** On a rate limit, every worker pauses at least as long as
  the provider asks, longer when limits keep coming (exponential backoff), and
  the number of evaluations running at once is halved. It grows back after
  successes in a row, more slowly near the level that caused the limit.
- **Retry later.** An evaluation that used all its attempts on temporary
  errors goes back to the end of the queue and is retried later, up to
  `MAX_DEFERRALS` times, before it is skipped.
- **Stop when it cannot recover.** A daily quota (named in Gemini's error), or
  `RATE_LIMIT_MAX_EPISODES` pauses in a row without a single success, stops
  the study: evaluations that did not run are listed in `skipped.jsonl`, the
  summary and reports are written, later experiments are marked "not run",
  and the process exits with the reason.

Settings (environment variables, e.g. in `.env`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAX_ATTEMPTS` | 3 | Attempts per evaluation, per round |
| `MAX_DEFERRALS` | 2 | Later rounds for an evaluation that kept failing |
| `DEFERRAL_DELAY` | 60 | Seconds before a deferred evaluation is retried |
| `RATE_LIMIT_BASE_DELAY` | 10 | First pause after a rate limit, in seconds (doubles each time) |
| `RATE_LIMIT_MAX_DELAY` | 180 | Longest pause, unless the provider asks for more |
| `RATE_LIMIT_MAX_EPISODES` | 8 | Pauses in a row without success before stopping |
| `RATE_LIMIT_RECOVERY_SUCCESSES` | 5 | Successes in a row before one more concurrent evaluation |
| `BASE_RETRY_DELAY`, `MAX_RETRY_DELAY` | 2, 30 | Backoff for other temporary errors (server errors, timeouts) |

## Outputs

`out/` has one folder per day, and each run gets a folder named
`<HH-MM>_<dataset>_<experiment name>` inside it. One `run_experiments` call creates:

```
out/2026-11-17/21-50_quixbugs_compare-defense-prompts/
    01_baseline/                  one folder per experiment
        experiment.json           its settings and status (done / failed + error)
        results.jsonl             successful evaluations, with each agent's
                                  conversation in defense/prosecution/judge_history
        skipped.jsonl             failed evaluations, with the error and traceback
        specs.json, summary.json  prompts, models, workflow graph, run times
        report.html               detailed report of this experiment
    02_defense-system-prompt/
    experiment_report.html        comparison of all experiments + hypothesis tests
    experiment_statistics.json    the same numbers, for your own analysis
    comparison.csv                one row per experiment (settings and metrics)
```

The experiment name is the experiment's own name for a single experiment, and
what varies between the experiments otherwise (`compare-defense-prompts`). Pass
`run_experiments(..., name="my-study")` to choose it yourself. A `batch_run` on
its own writes to `out/<YYYY-MM-DD>/<HH-MM>_<dataset>_<flow>/`.

## Experiment report and hypotheses

`experiment_report.html` is rebuilt after every experiment, so an interrupted
study still has a report. To rebuild it (e.g. with another alpha):

```bash
python experiment_report.py out/<YYYY-MM-DD>/<group folder> --alpha 0.05 --primary-test exact
```

FNR is the share of correct implementations flagged as buggy (over-correction);
FPR is the share of buggy implementations accepted as correct. The report tests:

| | Hypothesis | How |
| --- | --- | --- |
| H1 / H2 | The workflow lowers the FNR / FPR | In each experiment: workflow vs both single agents on the same items (one-sided paired McNemar, intersection-union), Holm-corrected across all experiments |
| H3 / H6 | Some flows have a lower FNR / FPR than others | Experiments that differ **only** in their flow |
| H4 / H7 | Some models have a lower FNR / FPR than others | Experiments that differ only in their model |
| H5 / H8 | Some prompt sets have a lower FNR / FPR than others | Experiments that differ only in one role's prompt set (or in all prompt sets at once) |

For H3-H8, evaluations are paired by item: two configurations are compared
with a two-sided McNemar test, more with Cochran's Q followed by pairwise
McNemar tests with Newcombe confidence intervals. All H3-H8 tests are
Holm-corrected together. A factor is **not testable** until the study has
experiments that change it while keeping the dataset and everything else
fixed, which is what `grid(...)` produces.

The report includes confusion-matrix counts and classification metrics such
as accuracy, precision, recall, F1, balanced accuracy, MCC, false-positive
rate, and false-negative rate.

## Customize agents

A prompting technique is a `PromptSet` (defined in `agent.py`): a name and
description for the report, the base prompt, and optionally a system prompt,
the defense's follow-up explain prompt, and the line after which the answer's
explanation starts. Add new ones to the role's `prompts.py`:

```python
# defense/prompts.py
DETAILED = PromptSet(
    name="Detailed defense",
    description="Asks the defense to reason before answering.",
    system_prompt="Evaluate the implementation carefully.",
    base_prompt=BASELINE.base_prompt,
    explain_prompt=BASELINE.explain_prompt,
)
```

Prompts are `str.format` templates filled from the flow state (`{requirement}`,
`{code}`, and for the judge the other agents' verdicts and explanations).

Subclass an agent only when its behaviour changes, for example an agent that
samples several answers and takes the majority, and pass the class to the
experiment with `defense_agent=...` (or `prosecution_agent`, `judge_agent`).

## Customize workflows

To create a workflow variation, subclass `Flow` from `flows/base.py` and
override `build_graph`, which returns a Google ADK `Workflow`. Nodes share
data through the ADK session state, whose fields are declared in `FlowState`
(`flows/base.py`). ADK checks every write against it, so a misspelled key or a
value of the wrong type fails loudly. Declare new fields in a `FlowState`
subclass and set `state_schema` on your flow.

Agent methods keep the shape `async def step(self, state) -> dict`: they read
the state and return the keys to update. Wrap them with `step(...)` from
`flows/base.py` to turn them into graph nodes; pass `router=` to emit a route
for conditional edges:

```python
from google.adk.workflow import JoinNode, Workflow
from flows.base import Flow, step, end_node, route_after_comparison
from utils import compare_verdicts


class MyFlow(Flow):
    def build_graph(self):
        defense = step(self.defense.evaluate, "defense_evaluation")
        prosecution = step(self.prosecution.evaluate, "prosecution_evaluation")
        compare = step(compare_verdicts, "verdicts_comparison", router=route_after_comparison)
        judge = step(self.judge.deliberate, "judge_deliberation")
        end = end_node()

        return Workflow(
            name="my_flow",
            state_schema=self.state_schema,
            edges=[
                ("START", (defense, prosecution), JoinNode(name="evaluations_done"), compare),
                (compare, {"agreement": end, "disagreement": judge}),
                (judge, end),
            ],
        )
```

Each agent keeps its own conversation per run (a private ADK session), so a
follow-up call such as `DefenseAgent.explain` sees that agent's earlier turns
and nothing from the other agents.

The baseline flow is:

1. Defense and prosecution evaluate the code in parallel.
2. Their verdicts are compared.
3. Matching verdicts finish the evaluation.
4. Conflicting verdicts trigger a defense explanation and judge deliberation.

## Known limitations

- `utils.extract_boolean_response` still needs more robust
  handling for some valid model responses.
- `datasets.py` loads `test.jsonl` from the repository root, so that file must exist.
- Model output parsing depends on agents following the requested `YES`/`NO`
  response format.



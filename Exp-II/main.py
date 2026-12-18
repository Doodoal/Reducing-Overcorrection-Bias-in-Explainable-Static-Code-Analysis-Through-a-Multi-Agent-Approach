"""Experiment II: the combination selected in Experiment I, evaluated on the test set.

The flow is run N_RUNS times on every test task (correct and buggy solution). Run 1 is
the pre-designated primary evaluation; runs 2 to N_RUNS measure prediction stability
(see protocol.md). Runs are evaluated one after the other, each with MAX_WORKERS flows
at a time, so run 1 is complete first. Agent replies are never cached: every run is an
independent execution with the same prompts, model and decoding settings.

Results: results/raw/run_XX/<model>/{results.jsonl, summary.json, failed.jsonl}. An
interrupted run resumes where it stopped. When every run is done, analysis.py writes
results/README.md (summary) and results/report.html (full analysis).

Run from the project root:
    python Exp-II/main.py
"""

from pathlib import Path

from utils import (
    ROOT,
    TEST_PATH,
    ParseFailureRegistry,
    RateLimitGuard,
    RateLimitPolicy,
    RunRegistry,
    flow_config,
    load_tasks,
    make_jobs,
    model_folder_name,
    run_combination,
    run_name,
)

from flow.agents.model import GEMINI

# ---------------------------------------------------------------- settings

MODELS = [GEMINI]
N_RUNS = 10  # run 1: primary evaluation; runs 2..N_RUNS: stability
N_TASKS: int | None = None  # None: every test task; else this many tasks sampled from test (for trial runs)
SAMPLE_SEED = 42
MAX_WORKERS = 50  # flows evaluated at the same time (lowered automatically on rate limits)
MAX_ATTEMPTS = 3  # attempts per flow (errors other than rate limits) before it is logged to failed.jsonl
PARSE_ATTEMPTS = 1  # attempts for a flow whose reply cannot be parsed: at temperature 0 a retry gets the same reply
RETRY_LOGGED_FAILURES = False  # on resume, re-ask flows failed.jsonl lists as failing to parse (only other errors are retried)
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RAW_DIR = RESULTS_DIR / "raw"  # raw/run_XX/<model>/{results.jsonl, summary.json, failed.jsonl}
RUN_ANALYSIS = True  # once every run is done, write the reports with analysis.py

# Rate limits: a rate-limited flow first waits on its own thread, RATE_LIMIT_MIN_WAIT
# seconds, then twice as long on each new rate limit (at most RATE_LIMIT_MAX_WAIT),
# while the other threads continue. After RATE_LIMIT_THREAD_RETRIES waits in a row,
# every thread pauses for RATE_LIMIT_PAUSE seconds (doubling on consecutive pauses);
# after RATE_LIMIT_MAX_PAUSES pauses in a row without a success, the run stops.
RATE_LIMIT_MIN_WAIT = 5.0
RATE_LIMIT_MAX_WAIT = 120.0
RATE_LIMIT_THREAD_RETRIES = 4
RATE_LIMIT_PAUSE = 60.0
RATE_LIMIT_MAX_PAUSES = 5

# A task whose replies cannot be parsed in this many runs is dropped: both its solutions
# are skipped by every later run (and by earlier runs when they are resumed). The analysis
# uses, for run 1, every task complete in run 1, and for the stability analyses, the
# tasks complete in every run.
PARSE_FAILURE_LIMIT = 3


def main() -> None:
    tasks = load_tasks(TEST_PATH, N_TASKS, SAMPLE_SEED)
    jobs = make_jobs(tasks)
    run_info = {
        "dataset": str(TEST_PATH.relative_to(ROOT)),
        "n_tasks": len(tasks),
        "n_tasks_setting": N_TASKS,
        "sample_seed": SAMPLE_SEED,
        "max_attempts": MAX_ATTEMPTS,
        "n_runs": N_RUNS,
    }

    for model in MODELS:
        config = flow_config(model)
        print(
            f"Model {model.provider}/{model.model_name}: {N_RUNS} runs x {len(jobs)} evaluations "
            f"({len(tasks)} tasks x 2 solutions) = {N_RUNS * len(jobs)} flows\n"
            f"Combination: defense {config.defense_prompt}, prosecution {config.prosecution_prompt}, "
            f"judge {config.judge_prompt}, {config.order}, {'aware' if config.awareness else 'unaware'}"
        )
        policy = RateLimitPolicy(
            min_wait=RATE_LIMIT_MIN_WAIT,
            max_wait=RATE_LIMIT_MAX_WAIT,
            thread_retries=RATE_LIMIT_THREAD_RETRIES,
            pause=RATE_LIMIT_PAUSE,
            max_pauses=RATE_LIMIT_MAX_PAUSES,
        )
        guard = RateLimitGuard(MAX_WORKERS, policy)  # one per model: rate limits are per API key
        registry = ParseFailureRegistry(RAW_DIR / "_registry" / model_folder_name(model) / "parse_failures.json",
                                        PARSE_FAILURE_LIMIT)
        for run in range(1, N_RUNS + 1):
            label = f"[{run_name(run)}]"
            print(f"{label} started")
            out_dir = RAW_DIR / run_name(run) / model_folder_name(model)
            summary = run_combination(config, jobs, out_dir, guard, MAX_WORKERS, MAX_ATTEMPTS,
                                      {**run_info, "run": run}, RunRegistry(registry, run), label,
                                      max_parse_attempts=PARSE_ATTEMPTS, retry_logged_failures=RETRY_LOGGED_FAILURES)
            print(
                f"{label} finished: completed {summary['evaluations_completed']}/{summary['evaluations_planned']}, "
                f"failed {summary['evaluations_failed']}, ignored {len(summary['ignored_jobs'])}, "
                f"accuracy {summary['accuracy']}"
            )

    if RUN_ANALYSIS:
        import analysis  # imported here: it loads pandas, statsmodels, matplotlib and plotly

        print("\nEvaluation finished; running the analysis")
        analysis.main(RESULTS_DIR)


if __name__ == "__main__":
    main()

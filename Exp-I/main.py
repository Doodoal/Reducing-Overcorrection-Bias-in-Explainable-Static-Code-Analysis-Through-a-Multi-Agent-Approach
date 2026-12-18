from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from utils import (
    DEV_PATH,
    ROOT,
    ParseFailureRegistry,
    RateLimitGuard,
    RateLimitPolicy,
    all_combinations,
    cached_model,
    combination_name,
    load_tasks,
    make_jobs,
    model_folder_name,
    run_combination,
)

from flow.agents.model import GEMINI

# ---------------------------------------------------------------- settings

MODELS = [GEMINI]
N_TASKS: int | None = None  # None: every dev task; else this many tasks sampled from dev
SAMPLE_SEED = 42  # fixed, so a resumed test run samples the same tasks
MAX_WORKERS = 32  # jobs run at the same time, over all combinations (lowered automatically on rate limits)
COMBINATION_WORKERS = 10  # combinations evaluated at the same time (they share the cache and MAX_WORKERS)
MAX_ATTEMPTS = 3  # attempts per job (errors other than rate limits) before it is logged to failed.jsonl
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RAW_DIR = RESULTS_DIR / "raw"  # raw/<combination>/<model>/{results.jsonl, summary.json, failed.jsonl}
# Reuse each agent's reply to the same conversation across combinations, so each
# agent prompt evaluates each task once and all judge configurations are compared on
# the same disagreements. Replies are saved in results/raw/_cache/<model>/responses.jsonl.
REUSE_AGENT_RESPONSES = True
RUN_ANALYSIS = True  # once every model is evaluated, write the report (results/README.md) with analysis.py

# Rate limits: a rate-limited job first waits on its own thread, RATE_LIMIT_MIN_WAIT
# seconds, then twice as long on each new rate limit (at most RATE_LIMIT_MAX_WAIT),
# while the other threads continue. After RATE_LIMIT_THREAD_RETRIES waits in a row,
# every thread pauses for RATE_LIMIT_PAUSE seconds (doubling on consecutive pauses);
# after RATE_LIMIT_MAX_PAUSES pauses in a row without a success, the run stops.
RATE_LIMIT_MIN_WAIT = 5.0
RATE_LIMIT_MAX_WAIT = 120.0
RATE_LIMIT_THREAD_RETRIES = 4
RATE_LIMIT_PAUSE = 60.0
RATE_LIMIT_MAX_PAUSES = 5

# A job whose replies cannot be parsed in this many combinations is skipped by every
# combination evaluated afterwards. The analysis drops every task with a missing result
# from all combinations, so every combination is compared on the same instances.
PARSE_FAILURE_LIMIT = 5


def main() -> None:
    tasks = load_tasks(DEV_PATH, N_TASKS, SAMPLE_SEED)
    jobs = make_jobs(tasks)
    run_info = {
        "dataset": str(DEV_PATH.relative_to(ROOT)),
        "n_tasks": len(tasks),
        "n_tasks_setting": N_TASKS,
        "sample_seed": SAMPLE_SEED,
        "max_attempts": MAX_ATTEMPTS,
    }

    for model in MODELS:
        run_model = model
        if REUSE_AGENT_RESPONSES:
            run_model = cached_model(model, RAW_DIR / "_cache" / model_folder_name(model) / "responses.jsonl")
        combinations = all_combinations(run_model)
        print(
            f"Model {model.provider}/{model.model_name}: {len(combinations)} combinations x "
            f"{len(jobs)} evaluations ({len(tasks)} tasks x 2 solutions) = {len(combinations) * len(jobs)} flows"
        )
        policy = RateLimitPolicy(
            min_wait=RATE_LIMIT_MIN_WAIT,
            max_wait=RATE_LIMIT_MAX_WAIT,
            thread_retries=RATE_LIMIT_THREAD_RETRIES,
            pause=RATE_LIMIT_PAUSE,
            max_pauses=RATE_LIMIT_MAX_PAUSES,
        )
        guard = RateLimitGuard(MAX_WORKERS, policy)  # one per model: rate limits are per API key
        registry = ParseFailureRegistry(
            RAW_DIR / "_cache" / model_folder_name(model) / "parse_failures.json", PARSE_FAILURE_LIMIT
        )

        def run_one(index: int, config) -> None:
            label = f"[{index}/{len(combinations)}]"
            name = combination_name(config)
            print(f"{label} started {name}")
            out_dir = RAW_DIR / name / model_folder_name(model)
            summary = run_combination(config, jobs, out_dir, guard, MAX_WORKERS, MAX_ATTEMPTS, run_info, registry, label)
            print(
                f"{label} finished {name}: completed {summary['evaluations_completed']}/{summary['evaluations_planned']}, "
                f"failed {summary['evaluations_failed']}, ignored {len(summary['ignored_jobs'])}, "
                f"accuracy {summary['accuracy']}"
            )

        with ThreadPoolExecutor(max_workers=COMBINATION_WORKERS) as executor:
            futures = [executor.submit(run_one, i, config) for i, config in enumerate(combinations, start=1)]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException as error:
                guard.stop(f"stopped after an error: {type(error).__name__}: {error}")
                executor.shutdown(wait=True, cancel_futures=True)
                raise

    if RUN_ANALYSIS:
        import analysis  # imported here: it loads pandas, statsmodels and matplotlib

        print("\nEvaluation finished; running the analysis")
        analysis.main(RESULTS_DIR)


if __name__ == "__main__":
    main()




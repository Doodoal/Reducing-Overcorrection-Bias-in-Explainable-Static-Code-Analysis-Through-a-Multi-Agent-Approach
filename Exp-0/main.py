"""Experiment 0: reproducing the prompt comparison of Jin Cheng's paper (Fig. 3).

Every prompt of prompts/ (direct, direct_explain) is asked once per sample of
data/processed/full_dataset.jsonl: each task gives a correct sample (canonical solution,
expected YES) and a buggy one (expected NO). Does asking for an explanation
(direct_explain) raise the FNR, i.e. reject more correct code, than the direct prompt?

As in the paper's code (paper_code/main.py and utils.py):
    requirement = the task's `text`; code = `declaration` + solution;
    the prediction is the first standalone YES or NO of the reply (case-insensitive),
    or "" when there is none.
The models are those of the flow package (flow/agents/model.py).

Model calls run concurrently, with the rate-limit handling of Experiment I. Results go
to results/raw/<prompt>/<model>/results.jsonl as they finish, so an interrupted run
resumes where it stopped. Calls that keep failing (other than rate limits) are logged to
failed.jsonl next to them. When every prompt is done, analysis.py writes
results/README.md (summary) and results/report.html (full analysis).

Run from the project root:
    python Exp-0/main.py
"""

import importlib.util
import json
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_module(name: str, path: Path):
    """Import a module from a file under its own name (the experiments' files share names)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exp1 = load_module("exp1_utils", ROOT / "Exp-I" / "utils.py")  # rate limits, JSONL helpers

from flow.agents.model import GEMINI, Model  # noqa: E402

# ---------------------------------------------------------------- settings

MODELS = [GEMINI]
DATASET = ROOT / "data" / "processed" / "full_dataset.jsonl"
PROMPTS_DIR = HERE / "prompts"  # every .txt file is a prompt, with {requirement} and {code}
N_TASKS: int | None = None  # None: every task; else this many tasks sampled from the dataset (for trial runs)
SAMPLE_SEED = 42
MAX_WORKERS = 32  # model calls at the same time (lowered automatically on rate limits)
MAX_ATTEMPTS = 3  # attempts per call (errors other than rate limits) before it is logged to failed.jsonl
RESULTS_DIR = HERE / "results"
RAW_DIR = RESULTS_DIR / "raw"  # raw/<prompt>/<model>/{results.jsonl, failed.jsonl, summary.json}
RUN_ANALYSIS = True  # once every prompt is done, write the reports with analysis.py

# Rate limits (as in Experiment I): a rate-limited call first waits on its own thread,
# RATE_LIMIT_MIN_WAIT seconds, then twice as long on each new rate limit (at most
# RATE_LIMIT_MAX_WAIT), while the other threads continue. After RATE_LIMIT_THREAD_RETRIES
# waits in a row, every thread pauses for RATE_LIMIT_PAUSE seconds (doubling on
# consecutive pauses); after RATE_LIMIT_MAX_PAUSES pauses in a row without a success,
# the run stops.
RATE_LIMIT_MIN_WAIT = 5.0
RATE_LIMIT_MAX_WAIT = 120.0
RATE_LIMIT_THREAD_RETRIES = 4
RATE_LIMIT_PAUSE = 60.0
RATE_LIMIT_MAX_PAUSES = 5


# ---------------------------------------------------------------- samples and prompts


@dataclass(frozen=True)
class Sample:
    job_id: str  # <universal_task_id>::canonical|buggy
    task_id: str
    source: str
    variant: str  # canonical | buggy
    expected: bool  # True: correct code (expected YES)
    requirement: str
    code: str
    bug_type: str


def load_samples(path: Path = DATASET, n_tasks: int | None = None, seed: int = SAMPLE_SEED) -> list[Sample]:
    """Two samples per task, built as in the paper: requirement = text, code = declaration + solution."""
    tasks = exp1.load_tasks(path, n_tasks, seed)
    samples = []
    for task in tasks:
        requirement = task.get("text") or task.get("prompt") or ""
        declaration = task.get("declaration") or ""
        for variant, field, expected in (("canonical", "canonical_solution", True), ("buggy", "buggy_solution", False)):
            samples.append(Sample(
                job_id=f"{task['universal_task_id']}::{variant}", task_id=task["universal_task_id"],
                source=task["source_dataset"], variant=variant, expected=expected, requirement=requirement,
                code=declaration + (task.get(field) or ""), bug_type=task.get("bug_type", "unknown") if not expected else "none",
            ))
    return samples


def list_prompts() -> dict[str, str]:
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(PROMPTS_DIR.glob("*.txt"))}


def build_prompt(template: str, sample: Sample) -> str:
    return template.replace("{requirement}", sample.requirement).replace("{code}", sample.code)


def parse_response(response_text: str) -> str:
    """The paper's parser (paper_code/utils.py): the first YES/NO token of the reply, or ""."""
    if not response_text:
        return ""
    m = re.search(r"\b(YES|NO)\b", response_text, flags=re.IGNORECASE)
    return m.group(1).upper() if m else ""


# ---------------------------------------------------------------- evaluation


def evaluate(sample: Sample, prompt_name: str, template: str, model: Model, guard, attempt: int) -> dict:
    """One model call. Rate limits are handled here and do not count as attempts."""
    messages = [{"role": "user", "content": build_prompt(template, sample)}]
    rate_limited = 0
    while True:
        with guard.slot():
            start = time.perf_counter()
            try:
                raw = model.complete(messages)
                break
            except Exception as error:
                if not exp1.is_rate_limit_error(error):
                    raise
                rate_limit = error
        guard.check_daily_quota(rate_limit)
        rate_limited += 1
        if rate_limited <= guard.policy.thread_retries:
            wait = guard.thread_wait(rate_limit, rate_limited)
            print(f"  [rate limit] {prompt_name} {sample.job_id}: waiting {wait:.0f}s "
                  f"(retry {rate_limited}/{guard.policy.thread_retries})")
            time.sleep(wait)
        else:
            guard.pause_all(rate_limit)
            rate_limited = 0
    guard.record_success()
    pred = parse_response(raw)
    return {
        "job_id": sample.job_id, "task_id": sample.task_id, "source_dataset": sample.source,
        "variant": sample.variant, "expected_verdict": sample.expected, "bug_type": sample.bug_type,
        "prompt": prompt_name, "model": f"{model.provider}/{model.model_name}",
        "pred": pred, "parsed": pred != "", "predicted_verdict": pred == "YES" if pred else None,
        "correct": (pred == "YES") == sample.expected if pred else None,
        "raw": raw, "runtime_s": round(time.perf_counter() - start, 2), "attempt": attempt,
    }


def run_model(model: Model, prompts: dict[str, str], samples: list[Sample]) -> None:
    """Every (prompt, sample) call of one model on one thread pool; resumes from results.jsonl."""
    policy = exp1.RateLimitPolicy(min_wait=RATE_LIMIT_MIN_WAIT, max_wait=RATE_LIMIT_MAX_WAIT,
                                  thread_retries=RATE_LIMIT_THREAD_RETRIES, pause=RATE_LIMIT_PAUSE,
                                  max_pauses=RATE_LIMIT_MAX_PAUSES)
    guard = exp1.RateLimitGuard(MAX_WORKERS, policy)
    folder = exp1.model_folder_name(model)
    paths = {name: RAW_DIR / name / folder for name in prompts}
    locks = {name: threading.Lock() for name in prompts}
    pending = []
    for name, out_dir in paths.items():
        out_dir.mkdir(parents=True, exist_ok=True)
        done = {r["job_id"] for r in exp1.read_jsonl(out_dir / "results.jsonl")}
        todo = [s for s in samples if s.job_id not in done]
        print(f"  {name}: {len(done)} done, {len(todo)} left")
        pending += [(name, s) for s in todo]

    errors: dict[tuple[str, str], str] = {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if not pending:
            break
        if attempt > 1:
            print(f"  retrying {len(pending)} failed call(s), attempt {attempt}/{MAX_ATTEMPTS}")
        failed, completed, counter_lock = [], 0, threading.Lock()

        def work(item) -> None:
            nonlocal completed
            name, sample = item
            try:
                record = evaluate(sample, name, prompts[name], model, guard, attempt)
            except (exp1.RateLimitExhausted, *exp1.FATAL_ERRORS):
                raise
            except Exception as error:
                errors[(name, sample.job_id)] = traceback.format_exc()
                with counter_lock:
                    failed.append(item)
                print(f"  [failed] {name} {sample.job_id} (attempt {attempt}): {exp1.short_error(error)}")
                return
            exp1.append_jsonl(paths[name] / "results.jsonl", record, locks[name])
            with counter_lock:
                completed += 1
                if completed % 50 == 0:
                    print(f"  {completed}/{len(pending)} calls done")

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(work, item) for item in pending]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise
        pending = failed

    for name, out_dir in paths.items():
        still = [s for n, s in pending if n == name]
        failed_path = out_dir / "failed.jsonl"
        if still:
            failed_path.write_text("".join(json.dumps({
                "job_id": s.job_id, "reason": "error", "attempts": MAX_ATTEMPTS, "logged_at": exp1.now_iso(),
                "error": errors.get((name, s.job_id))}, ensure_ascii=False) + "\n" for s in still), encoding="utf-8")
            print(f"  {name}: {len(still)} call(s) failed {MAX_ATTEMPTS} times, logged to {failed_path}")
        elif failed_path.exists():
            failed_path.unlink()
        records = list({r["job_id"]: r for r in exp1.read_jsonl(out_dir / "results.jsonl")}.values())
        summary = {
            "prompt": name, "model": f"{model.provider}/{model.model_name}", "dataset": str(DATASET.relative_to(ROOT)),
            "n_tasks_setting": N_TASKS, "samples_planned": len(samples), "samples_completed": len(records),
            "samples_failed": len(still), "unparsed_replies": sum(not r["parsed"] for r in records),
            "finished_at": exp1.now_iso(),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  {name}: {summary['samples_completed']}/{len(samples)} done, "
              f"{summary['unparsed_replies']} reply(ies) without YES/NO")


def main() -> None:
    samples = load_samples(DATASET, N_TASKS, SAMPLE_SEED)
    prompts = list_prompts()
    print(f"Prompts: {', '.join(prompts)} | {len(samples)} samples ({len(samples) // 2} tasks x 2)")
    for model in MODELS:
        print(f"Model {model.provider}/{model.model_name}: {len(prompts) * len(samples)} calls")
        run_model(model, prompts, samples)
    if RUN_ANALYSIS:
        import analysis  # imported here: it loads pandas, statsmodels, matplotlib and plotly

        print("\nEvaluation finished; running the analysis")
        analysis.main(RESULTS_DIR)


if __name__ == "__main__":
    main()

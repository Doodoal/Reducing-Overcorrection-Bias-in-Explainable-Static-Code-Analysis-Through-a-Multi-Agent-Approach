"""Batch evaluation of flows: prompt combinations, jobs, rate limits, retries, resuming.

Each evaluation (one solution of one task, under one combination of prompts and one
model) is a job. Jobs of one combination run on a thread pool; their results are
appended to results.jsonl as they finish, so an interrupted run resumes where it
stopped. Failed jobs are retried at the end of the combination, up to MAX_ATTEMPTS
attempts in total; jobs that still fail are logged to failed.jsonl.
"""

import dataclasses
import hashlib
import json
import random
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow.agents.agent import PROMPTS_DIR, ParsingError  # noqa: E402
from flow.agents.judge import ORDERS  # noqa: E402
from flow.agents.model import Model  # noqa: E402
from flow.flow import Flow, FlowConfig  # noqa: E402

DEV_PATH = ROOT / "data" / "processed" / "dev.jsonl"

# Errors that come from the code or the prompt files, not from the model: retrying
# cannot fix them, so they stop the run at once.
FATAL_ERRORS = (FileNotFoundError, KeyError, IndexError, TypeError, AttributeError, NameError, ImportError)

# Settings that hold a model's random seed; retries shift them so a bad reply is re-sampled.
SEED_SETTINGS = ("seed", "random_seed")


# ---------------------------------------------------------------- combinations


def list_prompts(agent: str) -> list[str]:
    """Prompt names of an agent: the .txt files of its main folder (subfolders excluded)."""
    return sorted(path.stem for path in (PROMPTS_DIR / agent).glob("*.txt"))


def all_combinations(model: Model) -> list[FlowConfig]:
    """Every defense prompt x prosecution prompt x judge prompt x order x awareness."""
    return [
        FlowConfig(
            model=model,
            defense_prompt=defense,
            prosecution_prompt=prosecution,
            judge_prompt=judge,
            order=order,
            awareness=awareness,
        )
        for defense, prosecution, judge, order, awareness in product(
            list_prompts("defense"), list_prompts("prosecution"), list_prompts("judge"), ORDERS, (False, True)
        )
    ]


def combination_name(config: FlowConfig) -> str:
    awareness = "aware" if config.awareness else "unaware"
    return (
        f"D-{config.defense_prompt}__P-{config.prosecution_prompt}"
        f"__J-{config.judge_prompt}__{config.order}__{awareness}"
    )


def model_folder_name(model: Model) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{model.provider}_{model.model_name}").strip("-")


# ---------------------------------------------------------------- response cache


class ResponseCache:
    """
    Model replies saved on disk, keyed by the model, its settings (seed excluded) and
    the whole conversation sent. Agents send the same conversation for the same task
    and prompt in every combination, so each agent prompt evaluates each task once,
    and every combination (in particular all eight judge configurations) sees the same
    agent verdicts. Judge conversations differ per configuration, so they are never
    shared.

    A reply that cannot be parsed is forgotten, so the retry of its job asks the model
    again (with a shifted seed) instead of getting the same reply back.
    """

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        self.replies: dict[str, str] = {}
        self.in_flight: dict[str, threading.Event] = {}
        for record in read_jsonl(path):
            if record.get("forgotten"):
                self.replies.pop(record["key"], None)
            else:
                self.replies[record["key"]] = record["reply"]
        path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(model: Model, messages: list[dict]) -> str:
        settings = {k: v for k, v in model.settings.items() if k not in SEED_SETTINGS}
        payload = json.dumps([model.provider, model.model_name, settings, messages], sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_or_call(self, model: Model, messages: list[dict], call) -> str:
        """
        The cached reply, or a new one. When several combinations run at once and ask for
        the same conversation, only one asks the model; the others wait for its reply, so
        every combination gets the same agent reply.
        """
        key = self.key(model, messages)
        while True:
            with self.lock:
                if key in self.replies:
                    return self.replies[key]
                event = self.in_flight.get(key)
                owner = event is None
                if owner:
                    event = self.in_flight[key] = threading.Event()
            if not owner:
                event.wait()
                continue  # cached now, or the call failed and this thread tries itself
            try:
                reply = call(messages)
                with self.lock:
                    self.replies[key] = reply
                append_jsonl(self.path, {"key": key, "reply": reply}, self.lock)
                return reply
            finally:
                with self.lock:
                    self.in_flight.pop(key, None)
                event.set()

    def forget(self, reply: str) -> None:
        with self.lock:
            keys = [key for key, cached in self.replies.items() if cached == reply]
            for key in keys:
                del self.replies[key]
        for key in keys:
            append_jsonl(self.path, {"key": key, "forgotten": True}, self.lock)


@dataclass(frozen=True)
class CachedModel(Model):
    """Same provider, name and settings as `inner`, whose replies it caches."""

    inner: Model | None = field(default=None, compare=False, repr=False)
    cache: ResponseCache | None = field(default=None, compare=False, repr=False)

    def complete(self, messages: list[dict]) -> str:
        return self.cache.get_or_call(self, messages, self.inner.complete)


def cached_model(model: Model, cache_path: Path) -> CachedModel:
    return CachedModel(
        model.provider, model.model_name, model.api_key, model.settings, inner=model, cache=ResponseCache(cache_path)
    )


def with_seed_offset(model: Model, offset: int) -> Model:
    """The same model with its seed shifted by `offset` (unchanged if it has no seed)."""
    if offset == 0:
        return model
    settings = {k: (v + offset if k in SEED_SETTINGS else v) for k, v in model.settings.items()}
    if isinstance(model, CachedModel):
        return dataclasses.replace(model, settings=settings, inner=with_seed_offset(model.inner, offset))
    return dataclasses.replace(model, settings=settings)


# ---------------------------------------------------------------- tasks and jobs


@dataclass
class Job:
    job_id: str
    requirement: str
    code: str
    expected_verdict: bool  # True for the canonical solution, False for the buggy one
    metadata: dict = field(default_factory=dict)


def load_tasks(path: Path = DEV_PATH, n_tasks: int | None = None, seed: int = 42) -> list[dict]:
    """All tasks of the file, or n_tasks of them sampled with `seed` (same sample on every run)."""
    with path.open(encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    if n_tasks is not None:
        tasks = random.Random(seed).sample(tasks, min(n_tasks, len(tasks)))
    return tasks


def make_jobs(tasks: list[dict]) -> list[Job]:
    """Two jobs per task: its canonical solution (expected YES) and its buggy one (expected NO)."""
    jobs = []
    for task in tasks:
        for solution, field_name, expected in (("canonical", "canonical_solution", True), ("buggy", "buggy_solution", False)):
            jobs.append(
                Job(
                    job_id=f"{task['universal_task_id']}::{solution}",
                    requirement=task["prompt"],
                    code=task[field_name],
                    expected_verdict=expected,
                    metadata={
                        "universal_task_id": task["universal_task_id"],
                        "source_dataset": task["source_dataset"],
                        "bug_type": task["bug_type"],
                        "failure_symptoms": task["failure_symptoms"],
                        "solution": solution,
                    },
                )
            )
    return jobs


# ---------------------------------------------------------------- rate limits


@dataclass(frozen=True)
class RateLimitPolicy:
    """
    How rate limits are handled (see RateLimitGuard).

    A job hitting a rate limit first backs off on its own thread: it waits min_wait,
    then 2 x min_wait, 4 x min_wait... (at least the delay the provider asks for, at
    most max_wait), while the other threads keep going. After thread_retries such
    waits in a row, the whole run pauses instead.
    """

    min_wait: float = 5.0  # first per-thread wait, seconds
    max_wait: float = 120.0  # longest per-thread wait, seconds
    thread_retries: int = 4  # per-thread waits in a row before pausing every thread
    pause: float = 60.0  # first system-wide pause, seconds; doubles on each consecutive pause
    max_pauses: int = 5  # consecutive system-wide pauses without a success before stopping the run
    recovery_successes: int = 5  # successes in a row before allowing one more concurrent job


class RateLimitExhausted(RuntimeError):
    """The provider keeps refusing requests (e.g. a daily quota is reached)."""


def is_api_error(error: Exception) -> bool:
    """An error raised by a provider's API (not, e.g., a reply that could not be parsed)."""
    if isinstance(error, ParsingError):
        return False
    module = type(error).__module__
    return module.startswith(("google", "openai", "httpx")) or isinstance(
        getattr(error, "status_code", getattr(error, "code", None)), int
    )


def is_rate_limit_error(error: Exception) -> bool:
    if not is_api_error(error):
        return False
    if getattr(error, "status_code", None) == 429 or getattr(error, "code", None) == 429:
        return True
    message = str(error).lower()
    return any(term in message for term in ("rate limit", "too many requests", "resource_exhausted", "resource exhausted"))


def is_daily_quota_error(error: Exception) -> bool:
    return is_rate_limit_error(error) and bool(re.search(r"per ?day", str(error), re.IGNORECASE))


def suggested_delay(error: Exception) -> float | None:
    """The delay the provider asks for (Retry-After header, or 'retry in 50.3s' in the message)."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        if headers.get("Retry-After") is not None:
            return max(0.0, float(headers["Retry-After"]))
    except (TypeError, ValueError, AttributeError):
        pass
    for pattern in (r"retry in\s+([\d.]+)\s*s", r"retryDelay['\"]?\s*[:=]\s*['\"]([\d.]+)s"):
        match = re.search(pattern, str(error), re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def short_error(error: Exception, limit: int = 160) -> str:
    text = f"{type(error).__name__}: " + " ".join(str(error).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class RateLimitGuard:
    """
    Shared by every job of a run, since rate limits apply to the whole API key.

    Limits how many jobs run at once, and runs the system-wide pauses of the
    RateLimitPolicy: a pause stops every thread and halves the number of jobs allowed
    to run at once, which grows back by one after a few successes in a row. A daily
    quota, or too many pauses in a row without a success, stops the run.
    """

    def __init__(self, max_concurrency: int, policy: RateLimitPolicy = RateLimitPolicy()):
        self.policy = policy
        self.max_concurrency = max(1, max_concurrency)
        self.concurrency = self.max_concurrency
        self._condition = threading.Condition()
        self._active = 0
        self._cooldown_until = 0.0
        self._pauses = 0
        self._successes = 0
        self.stop_reason: str | None = None

    @contextmanager
    def slot(self):
        """Wait for the end of any pause and for a free slot, then run one job."""
        with self._condition:
            while True:
                if self.stop_reason:
                    raise RateLimitExhausted(self.stop_reason)
                remaining = self._cooldown_until - time.monotonic()
                if remaining > 0:
                    self._condition.wait(remaining)
                elif self._active >= self.concurrency:
                    self._condition.wait(1.0)
                else:
                    self._active += 1
                    break
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def thread_wait(self, error: Exception, retry: int) -> float:
        """Seconds a thread waits before its `retry`-th retry after a rate limit."""
        backoff = min(self.policy.min_wait * 2 ** (retry - 1), self.policy.max_wait)
        return max(backoff, suggested_delay(error) or 0) * random.uniform(1.0, 1.15)

    def check_daily_quota(self, error: Exception) -> None:
        if is_daily_quota_error(error):
            with self._condition:
                self._stop(f"daily quota reached ({short_error(error)})")

    def record_success(self):
        with self._condition:
            self._pauses = 0
            self._successes += 1
            if self.concurrency < self.max_concurrency and self._successes >= self.policy.recovery_successes:
                self.concurrency += 1
                self._successes = 0
                print(f"[RATE LIMIT] Recovering: up to {self.concurrency} jobs at a time")
                self._condition.notify_all()

    def pause_all(self, error: Exception):
        """Pause every thread (unless a pause is already running)."""
        with self._condition:
            self._successes = 0
            now = time.monotonic()
            if now < self._cooldown_until:
                return  # another thread already started a pause
            self._pauses += 1
            if self._pauses > self.policy.max_pauses:
                self._stop(f"{self.policy.max_pauses} system-wide pauses in a row without a success ({short_error(error)})")
                return
            delay = max(self.policy.pause * 2 ** (self._pauses - 1), suggested_delay(error) or 0) * random.uniform(1.0, 1.15)
            self._cooldown_until = now + delay
            self.concurrency = max(1, self.concurrency // 2)
            print(
                f"[RATE LIMIT] Pausing every thread for {delay:.0f}s, then up to {self.concurrency} job(s) at a time "
                f"(pause {self._pauses}/{self.policy.max_pauses}) | {short_error(error)}"
            )
            self._condition.notify_all()

    def stop(self, reason: str):
        """Stop the run: every job waiting for a slot raises RateLimitExhausted."""
        with self._condition:
            self._stop(reason)

    def _stop(self, reason: str):
        if not self.stop_reason:
            self.stop_reason = reason
            print(f"[RATE LIMIT] Stopping the run: {reason}")
        self._condition.notify_all()


# ---------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path: Path, record: dict, lock: threading.Lock) -> None:
    with lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- parse failures


class ParseFailureRegistry:
    """
    The combinations in which each job failed because a reply could not be parsed,
    saved to a JSON file. A job that failed this way in `limit` combinations is
    ignored by every combination evaluated afterwards.
    """

    def __init__(self, path: Path, limit: int):
        self.path = path
        self.limit = limit
        self.lock = threading.Lock()
        self.failures: dict[str, list[str]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def record(self, job_id: str, combination: str) -> None:
        with self.lock:
            combinations = self.failures.setdefault(job_id, [])
            if combination in combinations:
                return
            combinations.append(combination)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.failures, indent=2), encoding="utf-8")
            newly_ignored = len(combinations) == self.limit
        if newly_ignored:
            print(f"[IGNORED] {job_id}: replies could not be parsed in {self.limit} combinations or runs; "
                  "skipped from now on")

    def is_ignored(self, job_id: str) -> bool:
        with self.lock:
            return len(self.failures.get(job_id, [])) >= self.limit


# ---------------------------------------------------------------- evaluation


def evaluate_job(job: Job, config: FlowConfig, guard: RateLimitGuard, attempt: int = 1) -> dict:
    """
    Run one flow. Rate limits are handled here (per-thread backoff, then a system-wide
    pause) and do not count as attempts. Any other error is raised at once, so the job
    is retried at the end of its combination; retries use a shifted seed.
    """
    if attempt > 1:
        config = dataclasses.replace(config, model=with_seed_offset(config.model, attempt - 1))
    rate_limited = 0
    while True:
        with guard.slot():
            start = time.perf_counter()
            try:
                result = Flow(job.requirement, job.code, job.expected_verdict, config, metadata=job.metadata).run()
                break
            except Exception as error:
                if not is_rate_limit_error(error):
                    raise
                rate_limit = error
        # Rate limited: wait outside the slot, so other jobs keep running.
        guard.check_daily_quota(rate_limit)
        rate_limited += 1
        if rate_limited <= guard.policy.thread_retries:
            wait = guard.thread_wait(rate_limit, rate_limited)
            print(f"  [rate limit] {job.job_id}: waiting {wait:.0f}s (retry {rate_limited}/{guard.policy.thread_retries})")
            time.sleep(wait)
        else:
            guard.pause_all(rate_limit)
            rate_limited = 0
    guard.record_success()
    record = {"job_id": job.job_id, **result.to_dict()}
    record["runtime_s"] = round(time.perf_counter() - start, 2)
    record["seed_offset"] = attempt - 1
    return record


def run_combination(
    config: FlowConfig,
    jobs: list[Job],
    out_dir: Path,
    guard: RateLimitGuard,
    max_workers: int,
    max_attempts: int,
    run_info: dict,
    registry: ParseFailureRegistry | None = None,
    label: str = "",
    max_parse_attempts: int | None = None,
    retry_logged_failures: bool = True,
) -> dict:
    """
    Evaluate every job of one combination, skipping those already in results.jsonl and
    those the registry ignores. `label` prefixes this combination's console lines.

    max_parse_attempts: attempts for a job whose reply cannot be parsed (default:
    max_attempts). With deterministic decoding a retry returns the same reply, so 1
    avoids useless calls; errors and rate limits keep their own retries.
    retry_logged_failures: when resuming, retry the jobs failed.jsonl already lists as
    failing to parse or ignored. If False they stay failed, and only jobs that failed
    with another error (network, server) are retried.
    """
    max_parse_attempts = max_parse_attempts or max_attempts
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    failed_path = out_dir / "failed.jsonl"
    lock = threading.Lock()
    started_at = now_iso()
    cache = config.model.cache if isinstance(config.model, CachedModel) else None

    name = combination_name(config)
    ignored: set[str] = set()

    def keep(job: Job) -> bool:
        if registry is not None and registry.is_ignored(job.job_id):
            ignored.add(job.job_id)
            return False
        return True

    done = {record["job_id"] for record in read_jsonl(results_path)}
    kept_failures = {} if retry_logged_failures else {
        r["job_id"]: r for r in read_jsonl(failed_path)
        if r.get("reason") in ("parsing", "ignored") and r["job_id"] not in done
    }
    pending = [job for job in jobs if job.job_id not in done and job.job_id not in kept_failures and keep(job)]
    errors: dict[str, str] = {}
    parse_failed: set[str] = set()
    given_up: list[Job] = []  # parse failures out of attempts before max_attempts
    if done or kept_failures:
        print(f"{label}  resuming: {len(done)} done, {len(kept_failures)} already failed, {len(pending)} left")

    for attempt in range(1, max_attempts + 1):
        pending = [job for job in pending if keep(job)]
        if not pending:
            break
        if attempt > 1:
            print(f"{label}  retrying {len(pending)} failed job(s), attempt {attempt}/{max_attempts}")
        failed: list[Job] = []
        completed = 0

        def work(job: Job) -> None:
            nonlocal completed
            if not keep(job):
                return
            try:
                record = evaluate_job(job, config, guard, attempt)
            except (RateLimitExhausted, *FATAL_ERRORS):
                raise
            except Exception as error:
                if isinstance(error, ParsingError):
                    if cache is not None:
                        cache.forget(error.response)  # re-sample it on the retry
                    parse_failed.add(job.job_id)
                else:
                    parse_failed.discard(job.job_id)
                errors[job.job_id] = traceback.format_exc()
                with lock:
                    if isinstance(error, ParsingError) and attempt >= max_parse_attempts:
                        given_up.append(job)
                    else:
                        failed.append(job)
                print(f"{label}  [failed] {job.job_id} (attempt {attempt}): {short_error(error)}")
                return
            record["attempt"] = attempt
            append_jsonl(results_path, record, lock)
            with lock:
                completed += 1
                if completed % 20 == 0:
                    print(f"{label}  {completed}/{len(pending)} done")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(work, job) for job in pending]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                executor.shutdown(wait=True, cancel_futures=True)
                raise
        pending = failed

    pending = pending + given_up
    # Jobs that still fail because of parsing count towards being ignored.
    if registry is not None:
        for job in pending:
            if job.job_id in parse_failed:
                registry.record(job.job_id, name)

    # failed.jsonl lists the jobs that are still missing after this run, and why.
    pending = [job for job in pending if job.job_id not in ignored]
    records = [
        {"job_id": job.job_id, "reason": "parsing" if job.job_id in parse_failed else "error",
         "attempts": max_parse_attempts if job.job_id in parse_failed else max_attempts,
         "logged_at": now_iso(), "error": errors.get(job.job_id)}
        for job in pending
    ] + [{"job_id": job_id, "reason": "ignored", "logged_at": now_iso()} for job_id in sorted(ignored)]
    logged = {r["job_id"] for r in records}
    records += [r for job_id, r in kept_failures.items() if job_id not in logged]
    if records:
        failed_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        if pending:
            print(f"{label}  {len(pending)} job(s) failed, logged to {failed_path}")
    elif failed_path.exists():
        failed_path.unlink()

    summary = summarize(config, jobs, read_jsonl(results_path), run_info, started_at)
    summary["ignored_jobs"] = sorted(ignored)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarize(config: FlowConfig, jobs: list[Job], records: list[dict], run_info: dict, started_at: str) -> dict:
    job_ids = {job.job_id for job in jobs}
    records = list({r["job_id"]: r for r in records if r["job_id"] in job_ids}.values())

    def counts(rows: list[dict]) -> dict:
        correct = sum(r["correct"] for r in rows)
        return {"evaluated": len(rows), "correct": correct, "incorrect": len(rows) - correct,
                "accuracy": round(correct / len(rows), 4) if rows else None}

    return {
        "combination": combination_name(config),
        "config": config.to_dict(),
        **run_info,
        "evaluations_planned": len(jobs),
        "evaluations_completed": len(records),
        "evaluations_failed": len(jobs) - len(records),
        **{k: v for k, v in counts(records).items() if k != "evaluated"},
        "canonical_solutions": counts([r for r in records if r["expected_verdict"]]),
        "buggy_solutions": counts([r for r in records if not r["expected_verdict"]]),
        "agreements": sum(r["agreement"] for r in records),
        "judge_invocations": sum(r["judge_invoked"] for r in records),
        "started_at": started_at,
        "finished_at": now_iso(),
    }

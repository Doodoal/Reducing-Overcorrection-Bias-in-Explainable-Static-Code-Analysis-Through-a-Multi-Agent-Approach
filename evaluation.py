import json
import os
import time
import random
import threading
import traceback
from collections import deque
from dotenv import load_dotenv

from pathlib import Path
from datetime import datetime
from concurrent.futures import (
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED
)

from report_generator import build_report
from rate_limits import (
    RateLimitExhausted,
    RateLimitGuard,
    is_rate_limit_error,
    short_error,
    suggested_delay,
)
from utils import run_dir


load_dotenv()  # Load environment variables from .env file
# =========================================================
# Retry configuration
# =========================================================

# State fields that are inputs of a run, not results.
RUN_INPUT_KEYS = {"run_id", "requirement", "code"}

MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", 3))  # Maximum number of attempts for each evaluation

BASE_RETRY_DELAY = int(os.getenv("BASE_RETRY_DELAY", 2))  # Seconds
MAX_RETRY_DELAY = int(os.getenv("MAX_RETRY_DELAY", 30))  # Seconds

DEFAULT_MAX_WORKERS = int(os.getenv("DEFAULT_MAX_WORKERS", 4))
DEFAULT_MAX_IN_FLIGHT = int(os.getenv("DEFAULT_MAX_IN_FLIGHT", 8))

# An evaluation that used all its attempts on temporary errors is put back
# at the end of the queue and retried later, up to this many times...
MAX_DEFERRALS = int(os.getenv("MAX_DEFERRALS", 2))
# ...and not before this many seconds have passed.
DEFERRAL_DELAY = float(os.getenv("DEFERRAL_DELAY", 60))



def is_retryable_error(error):
    """
    Identify errors that are likely to be temporary.

    Covers common provider errors:
    - Rate limits
    - Resource exhausted
    - Cooldown errors
    - Server errors
    - Timeouts
    - Temporary connection errors
    """

    message = str(error).lower()

    retryable_terms = [
        "rate limit",
        "ratelimit",
        "too many requests",
        "resource exhausted",
        "resource_exhausted",
        "quota exceeded",
        "quota_exceeded",
        "overloaded",
        "cooldown",
        "temporarily unavailable",
        "service unavailable",
        "internal server error",
        "bad gateway",
        "gateway timeout",
        "timeout",
        "timed out",
        "connection reset",
        "connection error",
        "connection refused",
        "server disconnected",
        "try again",
        "retry",
        "429",
        "500",
        "502",
        "503",
        "504"
    ]

    if any(term in message for term in retryable_terms):
        return True

    # Some SDK exceptions expose an HTTP status code.
    status_code = getattr(error, "status_code", None)

    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)

    if status_code in (408, 409, 425, 429, 500, 502, 503, 504):
        return True

    return False


def retry_delay(attempt, error):
    """
    Wait before retrying one evaluation after a temporary error that is not
    a rate limit (rate limits are handled for the whole batch by
    RateLimitGuard). Exponential backoff with jitter, e.g. with
    BASE_RETRY_DELAY = 2: about 2, 4, 8, 16 seconds.
    """

    retry_after = suggested_delay(error)

    if retry_after is not None:
        return min(retry_after, MAX_RETRY_DELAY)

    delay = min(
        BASE_RETRY_DELAY * (2 ** (attempt - 1)),
        MAX_RETRY_DELAY
    )

    # Jitter prevents all workers retrying simultaneously.
    return delay * random.uniform(0.8, 1.2)


class RetriesExhausted(RuntimeError):
    """Every attempt of an evaluation failed with a temporary error."""


# =========================================================
# TestCase
# =========================================================

class TestCase:

    def __init__(self, json_data: dict, dataset: str):

        self.dataset = dataset
        self.task_id = json_data["task_id"]
        self.requirement = json_data["prompt"]

        self.canonical_solution = json_data["canonical_solution"]
        self.buggy_solution = json_data["buggy_solution"]

        self.bug_type = json_data["bug_type"]

    def atomic_run(
        self,
        flow,
        expected_verdict: bool,
        code: str,
        thread_id: str,
        output_file: str,
        write_lock: threading.Lock,
        max_attempts: int = MAX_ATTEMPTS,
        guard: RateLimitGuard | None = None,
        job: dict | None = None
    ):
        """
        Execute one evaluation with retries.

        Successful evaluations are appended to results.jsonl. Raises
        RetriesExhausted when every attempt failed with a temporary error,
        the error itself when it is permanent, and RateLimitExhausted when
        the batch is being stopped.

        guard:
            Shared by the workers of a batch: waits out rate limits and
            limits concurrency. A private one is used when not given.

        job:
            Counters kept across retry rounds ("attempts", "runtime").
        """

        guard = guard or RateLimitGuard(max_concurrency=1)
        job = job if job is not None else {"attempts": 0, "runtime": 0.0}
        last_error = None

        # Wall-clock timer for this round, including waits.
        evaluation_start = time.perf_counter()

        try:
            for attempt in range(1, max_attempts + 1):

                try:
                    with guard.slot():
                        job["attempts"] += 1
                        attempt_start = time.perf_counter()

                        result = flow.run(
                            requirement=self.requirement,
                            code=code,
                            thread_id=thread_id
                        )

                    attempt_runtime = time.perf_counter() - attempt_start
                    guard.record_success()

                except RateLimitExhausted:
                    raise

                except Exception as error:

                    last_error = error

                    # Do not retry permanent errors.
                    if not is_retryable_error(error):
                        raise

                    if is_rate_limit_error(error):
                        # The guard pauses every worker; no extra wait here.
                        guard.record_rate_limit(error)
                        continue

                    if attempt < max_attempts:
                        delay = retry_delay(attempt, error)
                        print(
                            f"[RETRY] {thread_id} | "
                            f"Attempt {attempt}/{max_attempts} | "
                            f"Waiting {delay:.1f}s | {short_error(error)}"
                        )
                        time.sleep(delay)
                    continue

                total_runtime = job["runtime"] + time.perf_counter() - evaluation_start

                # Every state field is saved, except the run inputs
                # (already known) and the message lists, which are saved
                # as "<role>_history" for the run explorer.
                output = {
                    "test_id": f"{self.dataset}-{self.task_id}",
                    "evaluation_id": thread_id,
                    "bug_type": self.bug_type,
                    "expected_verdict": expected_verdict,

                    **{
                        key: value
                        for key, value in result.items()
                        if key not in RUN_INPUT_KEYS
                        and not key.endswith("_messages")
                    },

                    "defense_history": result.get("defense_messages", []),
                    "prosecution_history": result.get("prosecution_messages", []),
                    "judge_history": result.get("judge_messages", []),

                    # Attempts across every retry round.
                    "attempts": job["attempts"],

                    # Total time including retries, waits and deferrals.
                    "runtime_seconds": round(total_runtime, 3),

                    # Time of the final, successful flow.run call only.
                    "successful_attempt_runtime_seconds": round(
                        attempt_runtime, 3
                    )
                }

                # Protect concurrent writes to the JSONL file.
                with write_lock:
                    with open(output_file, "a", encoding="utf-8") as out:
                        out.write(
                            json.dumps(output, ensure_ascii=False) + "\n"
                        )

                return {
                    "success": True,
                    "evaluation_id": thread_id,
                    "attempts": job["attempts"],
                    "runtime_seconds": total_runtime
                }

        finally:
            job["runtime"] += time.perf_counter() - evaluation_start

        raise RetriesExhausted(
            f"Evaluation {thread_id} failed after "
            f"{max_attempts} attempts. Last error: {last_error}"
        ) from last_error

    def run(
        self,
        flow,
        output_file: str,
        write_lock: threading.Lock,
        max_attempts: int = MAX_ATTEMPTS
    ):
        """
        Create the two independent evaluation jobs for this test case.
        """

        return [
            {
                "test_case": self,
                "expected_verdict": True,
                "code": self.canonical_solution,
                "thread_id": f"{self.dataset}-{self.task_id}-good"
            },
            {
                "test_case": self,
                "expected_verdict": False,
                "code": self.buggy_solution,
                "thread_id": f"{self.dataset}-{self.task_id}-bad"
            }
        ]


# =========================================================
# TestDataSet
# =========================================================

class TestDataSet:

    def __init__(self, json_file_path: str, dataset: str):

        with open(json_file_path, "r", encoding="utf-8") as file:

            data = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        self.test_cases = [
            TestCase(json_data=test_case, dataset=dataset)
            for test_case in data
        ]

        self.dataset = dataset

    # -----------------------------------------------------
    # Save report metadata
    # -----------------------------------------------------

    def save_report_specs(
        self,
        flow,
        output_file: str,
        test_case_count: int
    ):

        def agent_specs(agent):

            if agent is None:
                return None

            return {
                "name": getattr(
                    agent,
                    "name",
                    agent.__class__.__name__
                ),

                "description": getattr(
                    agent,
                    "description",
                    "No description provided."
                ),

                "provider": getattr(
                    agent,
                    "model_provider",
                    "Not specified"
                ),

                "model": getattr(
                    agent,
                    "model_name",
                    None
                ),

                "system_prompt": getattr(
                    agent,
                    "system_prompt",
                    None
                ),

                "base_prompt": getattr(
                    agent,
                    "base_prompt",
                    None
                ),

                # Only some agents (the defense agent) have an explain prompt.
                "explain_prompt": getattr(
                    agent,
                    "explain_prompt",
                    None
                )
            }

        try:
            mermaid_graph = flow.draw_mermaid()

        except Exception as error:
            mermaid_graph = None
            print(f"Could not export workflow graph: {error}")

        specs = {

            "flow": {
                "name": getattr(
                    flow,
                    "name",
                    flow.__class__.__name__
                ),

                "description": getattr(
                    flow,
                    "description",
                    "No description provided."
                )
            },

            "dataset": self.dataset,

            "test_case_pairs": test_case_count,

            "total_evaluations": test_case_count * 2,

            "workflow_graph": mermaid_graph,

            "agents": {
                "defense": agent_specs(flow.defense),
                "prosecution": agent_specs(flow.prosecution),
                "judge": agent_specs(flow.judge)
            }
        }

        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with output_file.open("w", encoding="utf-8") as file:
            json.dump(
                specs,
                file,
                indent=4,
                ensure_ascii=False
            )

        return output_file

    # -----------------------------------------------------
    # Execute one evaluation job
    # -----------------------------------------------------

    def execute_job(
        self,
        job,
        flow,
        output_file,
        write_lock,
        max_attempts,
        guard
    ):
        """
        Run one job in a worker thread. Never raises: returns its outcome,
        "success", "deferrable" (temporary errors only), "failed" or
        "stopped" (the batch is stopping).
        """

        try:
            result = job["test_case"].atomic_run(
                flow=flow,
                expected_verdict=job["expected_verdict"],
                code=job["code"],
                thread_id=job["thread_id"],
                output_file=output_file,
                write_lock=write_lock,
                max_attempts=max_attempts,
                guard=guard,
                job=job
            )
            return {"status": "success", **result}

        except Exception as error:
            if isinstance(error, RateLimitExhausted):
                status = "stopped"
            elif isinstance(error, RetriesExhausted):
                status = "deferrable"
            else:
                status = "failed"

            return {
                "status": status,
                "error": error,
                "error_trace": traceback.format_exc()
            }

    def write_skipped(self, skipped_file, write_lock, job, error, error_trace=None):
        test_case = job["test_case"]
        cause = error.__cause__ or error

        skipped_record = {
            "test_id": f"{test_case.dataset}-{test_case.task_id}",
            "evaluation_id": job["thread_id"],
            "bug_type": test_case.bug_type,
            "expected_verdict": job["expected_verdict"],
            "implementation": (
                "canonical"
                if job["expected_verdict"]
                else "buggy"
            ),
            "attempts": job["attempts"],
            "deferrals": job["deferrals"],
            "error_type": type(cause).__name__,
            "error": str(error),
            "error_trace": error_trace,
            "runtime_seconds": round(job["runtime"], 3),
        }

        with write_lock:
            with open(skipped_file, "a", encoding="utf-8") as out:
                out.write(
                    json.dumps(skipped_record, ensure_ascii=False) + "\n"
                )

    # -----------------------------------------------------
    # Batch execution
    # -----------------------------------------------------

    def batch_run(
        self,
        flow,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
        max_attempts: int = MAX_ATTEMPTS,
        generate_report: bool = True,
        output_dir: str | Path | None = None,
        run_name: str | None = None,
        max_deferrals: int = MAX_DEFERRALS
    ):
        """
        Run all test cases concurrently.

        output_dir:
            Where to write the results. Defaults to a new directory
            out/<YYYY-MM-DD>/<HH-MM>_<dataset>_<run name or flow name>.

        run_name:
            Label of the run (e.g. the experiment name), saved in the summary.

        max_workers:
            Maximum number of active worker threads.

        max_in_flight:
            Maximum number of submitted but unfinished jobs.
            Keeps the number of queued futures bounded.

        max_attempts:
            Maximum number of attempts for each evaluation, per round.

        max_deferrals:
            How many times an evaluation whose attempts all failed with
            temporary errors goes back to the end of the queue to be
            retried later, before it is skipped.

        generate_report:
            Generate the HTML report if at least one evaluation succeeds.

        Rate limits are handled for the whole batch (see rate_limits.py).
        When they cannot be waited out (e.g. a daily quota), the batch stops:
        the unfinished evaluations are recorded in skipped.jsonl, the summary
        and report are still written, then RateLimitExhausted is raised.
        """

        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")

        if max_in_flight < max_workers:
            raise ValueError(
                "max_in_flight must be greater than or equal to max_workers."
            )

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        # Create a unique, descriptive output directory, e.g.
        # out/2026-11-17/21-50_quixbugs_baseline-flow
        if output_dir is None:
            output_dir = run_dir(self.dataset, run_name or flow.name)

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "results.jsonl"
        skipped_file = output_dir / "skipped.jsonl"
        specs_file = output_dir / "specs.json"
        summary_file = output_dir / "summary.json"

        # Create empty JSONL files so they exist even if no jobs succeed.
        output_file.touch()
        skipped_file.touch()

        # One lock protects both output files.
        write_lock = threading.Lock()

        # Save metadata before running evaluations.
        self.save_report_specs(
            flow=flow,
            output_file=str(specs_file),
            test_case_count=len(self.test_cases)
        )

        # Build the evaluation jobs, with counters kept across retry rounds.
        jobs = []

        for test_case in self.test_cases:

            jobs.extend(
                test_case.run(
                    flow=flow,
                    output_file=str(output_file),
                    write_lock=write_lock,
                    max_attempts=max_attempts
                )
            )

        for job in jobs:
            job.update(attempts=0, runtime=0.0, deferrals=0, not_before=0.0)

        total_jobs = len(jobs)

        print("=" * 60)
        print(f"Starting batch: {self.dataset}")
        print(f"Test cases: {len(self.test_cases)}")
        print(f"Evaluations: {total_jobs}")
        print(f"Workers: {max_workers}")
        print(f"Max in flight: {max_in_flight}")
        print(f"Max attempts per evaluation: {max_attempts} "
              f"(+ up to {max_deferrals} later rounds)")
        print("=" * 60)

        successful = 0
        skipped = 0
        completed = 0
        deferrals = 0

        # Sum of every evaluation's individual runtime.
        cumulative_runtime = 0.0

        # Wall-clock start of the whole batch (timestamp + monotonic timer).
        started_at = datetime.now().astimezone()
        batch_start = time.perf_counter()

        # Shared by every worker: rate-limit pauses and adaptive concurrency.
        guard = RateLimitGuard(max_concurrency=max_workers)

        # Jobs waiting to run. Deferred jobs go back to the end and wait
        # until their not_before time.
        queue = deque(jobs)
        pending = {}
        stopped_jobs = []

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="evaluation"
        ) as executor:

            def submit_ready_jobs():
                now = time.monotonic()
                while len(pending) < max_in_flight and not guard.stopped:
                    job = next((j for j in queue if j["not_before"] <= now), None)
                    if job is None:
                        return
                    queue.remove(job)
                    future = executor.submit(
                        self.execute_job,
                        job,
                        flow,
                        str(output_file),
                        write_lock,
                        max_attempts,
                        guard
                    )
                    pending[future] = job

            while pending or (queue and not guard.stopped):

                submit_ready_jobs()

                if not pending:
                    # Only deferred jobs are left, waiting for their time.
                    wake_up = min(job["not_before"] for job in queue)
                    time.sleep(max(0.1, wake_up - time.monotonic()))
                    continue

                done, _ = wait(
                    pending,
                    timeout=5,
                    return_when=FIRST_COMPLETED
                )

                for future in done:

                    job = pending.pop(future)
                    result = future.result()
                    status = result["status"]

                    if status == "stopped":
                        stopped_jobs.append(job)
                        continue

                    if status == "deferrable" and job["deferrals"] < max_deferrals:
                        job["deferrals"] += 1
                        job["not_before"] = time.monotonic() + DEFERRAL_DELAY
                        queue.append(job)
                        deferrals += 1
                        cause = result["error"].__cause__ or result["error"]
                        print(
                            f"[DEFERRED] {job['thread_id']} | retrying in "
                            f"{DEFERRAL_DELAY:.0f}s or later (round "
                            f"{job['deferrals'] + 1}/{max_deferrals + 1}) | "
                            f"{short_error(cause)}"
                        )
                        continue

                    completed += 1
                    cumulative_runtime += job["runtime"]

                    if status == "success":
                        successful += 1
                    else:
                        skipped += 1
                        self.write_skipped(
                            skipped_file, write_lock, job,
                            result["error"], result["error_trace"]
                        )
                        cause = result["error"].__cause__ or result["error"]
                        print(
                            f"[SKIPPED] {job['thread_id']} | "
                            f"{type(cause).__name__}: {short_error(cause)}"
                        )

                    waiting = len(queue)
                    print(
                        f"[PROGRESS] {completed}/{total_jobs} | "
                        f"Successful: {successful} | "
                        f"Skipped: {skipped}"
                        + (f" | Waiting to retry: {waiting}" if waiting else "")
                    )

        # When the batch stopped early, record what never finished.
        if guard.stopped:
            not_run = [*stopped_jobs, *queue]
            stop_error = RateLimitExhausted(guard.stop_reason)
            for job in not_run:
                self.write_skipped(skipped_file, write_lock, job, stop_error)
            skipped += len(not_run)
            print(
                f"[STOPPED] {len(not_run)} evaluation(s) not run, "
                f"recorded in {skipped_file}"
            )

        # Stop the clock before report generation so it isn't counted.
        total_runtime = time.perf_counter() - batch_start
        finished_at = datetime.now().astimezone()

        # Mean runtime of a single evaluation (not total / N,
        # because workers run concurrently).
        average_runtime = (
            cumulative_runtime / completed if completed else 0.0
        )

        # -------------------------------------------------
        # Final summary
        # -------------------------------------------------

        summary = {
            "run_name": run_name,

            "dataset": self.dataset,

            "test_case_count": len(self.test_cases),

            "total_evaluations": total_jobs,

            "successful_evaluations": successful,

            "skipped_evaluations": skipped,

            "max_workers": max_workers,

            "max_in_flight": max_in_flight,

            "max_attempts": max_attempts,

            "max_deferrals": max_deferrals,

            # Times an evaluation was put back in the queue to retry later.
            "deferrals": deferrals,

            # Set when rate limits stopped the batch early.
            "stopped_early": guard.stopped,
            "stop_reason": guard.stop_reason,

            "results_file": str(output_file),

            "skipped_file": str(skipped_file),

            # When the run happened (ISO 8601, with timezone).
            "started_at": started_at.isoformat(timespec="seconds"),
            "finished_at": finished_at.isoformat(timespec="seconds"),

            # Wall-clock time for the whole batch.
            "total_runtime_seconds": round(total_runtime, 3),

            # Mean time of one evaluation (successful and skipped).
            "average_runtime_seconds": round(average_runtime, 3),

            # Sum of all individual evaluation runtimes.
            "cumulative_evaluation_runtime_seconds": round(
                cumulative_runtime, 3
            )
        }

        with summary_file.open("w", encoding="utf-8") as file:
            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 60)
        print("BATCH COMPLETED")
        print("=" * 60)
        print(f"Total evaluations: {total_jobs}")
        print(f"Successful: {successful}")
        print(f"Skipped: {skipped}")

        if total_jobs:
            print(f"Success rate: {successful / total_jobs:.1%}")

        print(f"Total runtime: {total_runtime:.1f}s")
        print(f"Average runtime per evaluation: {average_runtime:.1f}s")

        print(f"\nResults: {output_file}")
        print(f"Skipped: {skipped_file}")
        print(f"Summary: {summary_file}")

        # -------------------------------------------------
        # Generate report
        # -------------------------------------------------

        if generate_report and successful > 0:

            report_file = output_dir / "report.html"

            build_report(
                results_file=str(output_file),
                specs_file=str(specs_file),
                output_file=str(report_file),
                summary_file=str(summary_file)
            )

            print(f"Report: {report_file}")

        elif generate_report:
            print(
                "Report not generated: "
                "no evaluations completed successfully."
            )

        if guard.stopped:
            raise RateLimitExhausted(
                f"Batch stopped early: {guard.stop_reason}. "
                f"Partial results are in {output_dir}"
            )

        return {
            "output_dir": str(output_dir),
            "results_file": str(output_file),
            "skipped_file": str(skipped_file),
            "summary_file": str(summary_file),
            "successful": successful,
            "skipped": skipped,
            "total": total_jobs,
            "started_at": started_at.isoformat(timespec="seconds"),
            "finished_at": finished_at.isoformat(timespec="seconds"),
            "total_runtime_seconds": total_runtime,
            "average_runtime_seconds": average_runtime
        }
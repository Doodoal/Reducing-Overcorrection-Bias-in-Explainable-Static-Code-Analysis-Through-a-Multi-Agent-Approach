import json
import os
import time
import random
import threading
import traceback
from dotenv import load_dotenv

from pathlib import Path
from datetime import datetime
from concurrent.futures import (
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED
)

from report_generator import build_report


load_dotenv()  # Load environment variables from .env file
# =========================================================
# Retry configuration
# =========================================================

MAX_ATTEMPTS = int(os.getenv("MAX_ATTEMPTS", 3))  # Maximum number of attempts for each evaluation

BASE_RETRY_DELAY = int(os.getenv("BASE_RETRY_DELAY", 2))  # Seconds
MAX_RETRY_DELAY = int(os.getenv("MAX_RETRY_DELAY", 30))  # Seconds

DEFAULT_MAX_WORKERS = int(os.getenv("DEFAULT_MAX_WORKERS", 4))
DEFAULT_MAX_IN_FLIGHT = int(os.getenv("DEFAULT_MAX_IN_FLIGHT", 8))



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


def get_retry_after(error):
    """
    Extract Retry-After when the provider exposes it.

    Returns None when no usable value is available.
    """

    response = getattr(error, "response", None)

    if response is None:
        return None

    headers = getattr(response, "headers", None)

    if not headers:
        return None

    retry_after = headers.get("Retry-After")

    if retry_after is None:
        return None

    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        return None


def retry_delay(attempt, error):
    """
    Exponential backoff with jitter.

    Example with BASE_RETRY_DELAY = 2:
        Attempt 1: approximately 2 seconds
        Attempt 2: approximately 4 seconds
        Attempt 3: approximately 8 seconds
        Attempt 4: approximately 16 seconds
    """

    retry_after = get_retry_after(error)

    if retry_after is not None:
        return min(retry_after, MAX_RETRY_DELAY)

    delay = min(
        BASE_RETRY_DELAY * (2 ** (attempt - 1)),
        MAX_RETRY_DELAY
    )

    # Jitter prevents all workers retrying simultaneously.
    return delay * random.uniform(0.8, 1.2)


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
        max_attempts: int = MAX_ATTEMPTS
    ):
        """
        Execute one evaluation with retries.

        Raises the final exception if all attempts fail.
        Successful evaluations are appended to results.jsonl.
        """

        last_error = None

        # Wall-clock timer for the whole evaluation,
        # including failed attempts and retry backoff waits.
        evaluation_start = time.perf_counter()

        for attempt in range(1, max_attempts + 1):

            # Timer for this single attempt.
            attempt_start = time.perf_counter()

            try:

                result = flow.run(
                    requirement=self.requirement,
                    code=code,
                    thread_id=thread_id
                )

                attempt_runtime = time.perf_counter() - attempt_start
                total_runtime = time.perf_counter() - evaluation_start

                output = {
                    "test_id": f"{self.dataset}-{self.task_id}",
                    "evaluation_id": thread_id,
                    "bug_type": self.bug_type,

                    "expected_verdict": expected_verdict,

                    "defense_verdict": result.get("defense_verdict"),
                    "prosecution_verdict": result.get("prosecution_verdict"),
                    "final_verdict": result.get("final_verdict"),

                    "agreement": result.get("agreement"),
                    "judge_needed": result.get("judge_needed"),
                    "winner": result.get("winner"),

                    "defense_result": result.get("defense_result"),
                    "prosecution_result": result.get("prosecution_result"),

                    "defense_explanation": result.get("defense_explanation"),
                    "prosecution_explanation": result.get("prosecution_explanation"),
                    "final_verdict_explanation": result.get(
                        "final_verdict_explanation"
                    ),

                    "defense_history": [
                        message.model_dump(mode="json")
                        for message in result.get("defense_messages", [])
                    ],

                    "prosecution_history": [
                        message.model_dump(mode="json")
                        for message in result.get("prosecution_messages", [])
                    ],

                    "attempts": attempt,

                    # Total time including retries and backoff waits.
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
                    "attempts": attempt,
                    "runtime_seconds": total_runtime
                }

            except Exception as error:

                last_error = error

                # Do not retry permanent errors.
                if not is_retryable_error(error):
                    raise

                # Stop after the configured number of attempts.
                if attempt >= max_attempts:
                    break

                delay = retry_delay(attempt, error)

                print(
                    f"[RETRY] {thread_id} | "
                    f"Attempt {attempt}/{max_attempts} | "
                    f"Waiting {delay:.1f}s | "
                    f"{str(error)[:200]}"
                )

                time.sleep(delay)

        raise RuntimeError(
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
            mermaid_graph = flow.graph.get_graph().draw_mermaid()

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
        skipped_file,
        write_lock,
        max_attempts
    ):

        test_case = job["test_case"]
        job_start = time.perf_counter()

        try:

            result = test_case.atomic_run(
                flow=flow,
                expected_verdict=job["expected_verdict"],
                code=job["code"],
                thread_id=job["thread_id"],
                output_file=output_file,
                write_lock=write_lock,
                max_attempts=max_attempts
            )

            return result

        except Exception as error:
            job_runtime = time.perf_counter() - job_start
            error_trace = traceback.format_exc()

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
                "attempts": max_attempts,
                "error_type": type(error).__name__,
                "error": str(error),
                "error_trace": error_trace,
                "runtime_seconds": round(job_runtime, 3),
            }

            with write_lock:
                with open(skipped_file, "a", encoding="utf-8") as out:
                    out.write(
                        json.dumps(skipped_record, ensure_ascii=False) + "\n"
                    )

            print(
                f"[SKIPPED] {job['thread_id']} | "
                f"{type(error).__name__}: {str(error)[:200]}"
            )

            return {
                "success": False,
                "evaluation_id": job["thread_id"],
                "error": str(error),
                "runtime_seconds": job_runtime
            }

    # -----------------------------------------------------
    # Batch execution
    # -----------------------------------------------------

    def batch_run(
        self,
        flow,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_in_flight: int = DEFAULT_MAX_IN_FLIGHT,
        max_attempts: int = MAX_ATTEMPTS,
        generate_report: bool = True
    ):
        """
        Run all test cases concurrently.

        max_workers:
            Maximum number of active worker threads.

        max_in_flight:
            Maximum number of submitted but unfinished jobs.
            Keeps the number of queued futures bounded.

        max_attempts:
            Maximum number of attempts for each evaluation.

        generate_report:
            Generate the HTML report if at least one evaluation succeeds.
        """

        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")

        if max_in_flight < max_workers:
            raise ValueError(
                "max_in_flight must be greater than or equal to max_workers."
            )

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        # Create a unique output directory.
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

        output_dir = Path("out") / timestamp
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

        # Build the evaluation jobs.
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

        total_jobs = len(jobs)

        print("=" * 60)
        print(f"Starting batch: {self.dataset}")
        print(f"Test cases: {len(self.test_cases)}")
        print(f"Evaluations: {total_jobs}")
        print(f"Workers: {max_workers}")
        print(f"Max in flight: {max_in_flight}")
        print(f"Max attempts per evaluation: {max_attempts}")
        print("=" * 60)

        successful = 0
        skipped = 0
        completed = 0

        # Sum of every evaluation's individual runtime.
        cumulative_runtime = 0.0

        # Wall-clock start of the whole batch (timestamp + monotonic timer).
        started_at = datetime.now().astimezone()
        batch_start = time.perf_counter()

        # Bounded submission prevents creating a huge queue of futures.
        job_iterator = iter(jobs)
        pending = {}

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="evaluation"
        ) as executor:

            def submit_next_job():

                try:
                    job = next(job_iterator)
                except StopIteration:
                    return False

                future = executor.submit(
                    self.execute_job,
                    job,
                    flow,
                    str(output_file),
                    str(skipped_file),
                    write_lock,
                    max_attempts
                )

                pending[future] = job["thread_id"]
                return True

            # Initially fill the bounded queue.
            while len(pending) < max_in_flight:
                if not submit_next_job():
                    break

            while pending:

                done, _ = wait(
                    pending,
                    return_when=FIRST_COMPLETED
                )

                for future in done:

                    evaluation_id = pending.pop(future)

                    try:
                        result = future.result()

                        cumulative_runtime += result.get(
                            "runtime_seconds", 0.0
                        )

                        if result["success"]:
                            successful += 1
                        else:
                            skipped += 1

                    except Exception as error:
                        # Defensive handling for unexpected worker failures.
                        skipped += 1

                        print(
                            f"[WORKER ERROR] {evaluation_id}: {error}"
                        )

                    completed += 1

                    print(
                        f"[PROGRESS] {completed}/{total_jobs} | "
                        f"Successful: {successful} | "
                        f"Skipped: {skipped}"
                    )

                    # Refill the queue as jobs finish.
                    submit_next_job()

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
            "dataset": self.dataset,

            "test_case_count": len(self.test_cases),

            "total_evaluations": total_jobs,

            "successful_evaluations": successful,

            "skipped_evaluations": skipped,

            "max_workers": max_workers,

            "max_in_flight": max_in_flight,

            "max_attempts": max_attempts,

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
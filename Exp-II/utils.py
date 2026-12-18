"""Batch evaluation for Experiment II: one prompt combination, repeated runs on the test set.

The batch machinery (thread pool, rate-limit handling, retries, resuming, parse-failure
tracking) is the one of Experiment I, loaded from Exp-I/utils.py. Nothing else is shared:
Experiment II evaluates the test set and keeps its own results. Agent replies are never
cached, so every run is an independent execution of the flow.
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_module(name: str, path: Path):
    """Import a module from a file under its own name (Exp-I's files share names with these ones)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


exp1 = load_module("exp1_utils", ROOT / "Exp-I" / "utils.py")

import config as combination  # noqa: E402  (Exp-II/config.py: the selected combination)
from flow.agents.model import Model  # noqa: E402
from flow.flow import FlowConfig  # noqa: E402

TEST_PATH = ROOT / "data" / "processed" / "test.jsonl"

# Re-exported from Exp-I.
Job = exp1.Job
ParseFailureRegistry = exp1.ParseFailureRegistry
RateLimitGuard = exp1.RateLimitGuard
RateLimitPolicy = exp1.RateLimitPolicy
load_tasks = exp1.load_tasks
make_jobs = exp1.make_jobs
model_folder_name = exp1.model_folder_name
read_jsonl = exp1.read_jsonl
run_combination = exp1.run_combination


def flow_config(model: Model) -> FlowConfig:
    """The combination selected in Experiment I (Exp-II/config.py)."""
    return FlowConfig(
        model=model,
        defense_prompt=combination.DEFENSE,
        prosecution_prompt=combination.PROSECUTION,
        judge_prompt=combination.JUDGE,
        order=combination.ORDER,
        awareness=combination.BIAS_AWARENESS,
    )


def run_name(run: int) -> str:
    return f"run_{run:02d}"


class RunRegistry:
    """
    The parse-failure registry seen from one run: a job that keeps failing to parse is
    counted once per run; once it failed in `limit` runs, its whole task (both solutions)
    is skipped by every run, earlier runs included when they are resumed.
    """

    def __init__(self, registry: ParseFailureRegistry, run: int):
        self.registry = registry
        self.run = run_name(run)

    def record(self, job_id: str, _combination: str) -> None:
        self.registry.record(job_id, self.run)

    def is_ignored(self, job_id: str) -> bool:
        """A task is dropped as a whole: once one of its solutions is ignored, so is the other."""
        task = job_id.split("::")[0]
        return any(self.registry.is_ignored(f"{task}::{solution}") for solution in ("canonical", "buggy"))

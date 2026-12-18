"""
Describe experiments as data and run them in one go.

An Experiment is one cell of the study: a dataset, the model(s), one prompt
set per role and a flow. run_experiments() runs a list of them, each in its
own folder under one group folder, and builds the experiment report
(experiment_report.py) comparing them, with the hypothesis tests.

    out/<YYYY-MM-DD>/<HH-MM>_<dataset>_<experiment name>/
        01_<experiment name>/   experiment.json, results.jsonl, report.html, ...
        02_<experiment name>/
        experiment_report.html, experiment_statistics.json, comparison.csv
"""
import itertools
import json
import traceback
from dataclasses import dataclass
from pathlib import Path

from agent import PromptSet
from defense import prompts as defense_prompts
from defense.base import DefenseAgent
from evaluation import TestDataSet
from flows.base import Flow
from judge import prompts as judge_prompts
from judge.base import JudgeAgent
from models import Model
from prosecution import prompts as prosecution_prompts
from prosecution.base import ProsecutionAgent
from experiment_report import build_experiment_report
from rate_limits import RateLimitExhausted
from utils import run_dir, slug


@dataclass
class Experiment:
    name: str
    dataset: TestDataSet
    # Model used by every role unless a role-specific model is given.
    model: Model

    defense: PromptSet = defense_prompts.BASELINE
    prosecution: PromptSet = prosecution_prompts.BASELINE
    judge: PromptSet = judge_prompts.BASELINE
    flow: type[Flow] = Flow

    defense_model: Model | None = None
    prosecution_model: Model | None = None
    judge_model: Model | None = None

    # Agent classes, to swap in an agent whose behaviour (not just wording)
    # differs, e.g. one that samples several answers and takes a majority.
    defense_agent: type[DefenseAgent] = DefenseAgent
    prosecution_agent: type[ProsecutionAgent] = ProsecutionAgent
    judge_agent: type[JudgeAgent] = JudgeAgent

    def model_for(self, role: str) -> Model:
        return getattr(self, f"{role}_model") or self.model

    def config(self) -> dict:
        """The settings saved in experiment.json (read by the experiment report)."""
        roles = ("defense", "prosecution", "judge")
        return {
            "name": self.name,
            "dataset": self.dataset.dataset,
            "flow": self.flow.name,
            "models": {role: self.model_for(role).name for role in roles},
            "providers": {role: self.model_for(role).provider for role in roles},
            "prompts": {role: getattr(self, role).name for role in roles},
            "agents": {role: getattr(self, f"{role}_agent").__name__ for role in roles},
        }

    def build_flow(self) -> Flow:
        return self.flow(
            defense=self.defense_agent(self.model_for("defense"), self.defense),
            prosecution=self.prosecution_agent(self.model_for("prosecution"), self.prosecution),
            judge=self.judge_agent(self.model_for("judge"), self.judge)
        )


def grid(
    datasets: list[TestDataSet],
    models: list[Model],
    defense: list[PromptSet] = (defense_prompts.BASELINE,),
    prosecution: list[PromptSet] = (prosecution_prompts.BASELINE,),
    judge: list[PromptSet] = (judge_prompts.BASELINE,),
    flows: list[type[Flow]] = (Flow,)
) -> list[Experiment]:
    """
    Every combination of the given options. Each experiment is named after
    the options that vary across the grid, e.g. "quixbugs_gemini-2.5-flash".
    """
    dimensions = {
        "dataset": (list(datasets), lambda d: d.dataset),
        "model": (list(models), lambda m: m.name),
        "defense": (list(defense), lambda p: p.name),
        "prosecution": (list(prosecution), lambda p: p.name),
        "judge": (list(judge), lambda p: p.name),
        "flow": (list(flows), lambda f: f.name),
    }
    varying = [key for key, (options, _) in dimensions.items() if len(options) > 1]

    experiments = []
    for combination in itertools.product(*(options for options, _ in dimensions.values())):
        values = dict(zip(dimensions, combination))
        name = "_".join(
            slug(dimensions[key][1](values[key])) for key in varying
        ) or "baseline"

        experiments.append(Experiment(
            name=name,
            dataset=values["dataset"],
            model=values["model"],
            defense=values["defense"],
            prosecution=values["prosecution"],
            judge=values["judge"],
            flow=values["flow"]
        ))
    return experiments


# ---------------------------------------------------------
# Running
# ---------------------------------------------------------

def dataset_label(experiments: list[Experiment]) -> str:
    """Dataset part of a group's folder name, e.g. "quixbugs" or "3-datasets"."""
    datasets = sorted({experiment.dataset.dataset for experiment in experiments})
    return "-and-".join(datasets) if len(datasets) <= 2 else f"{len(datasets)}-datasets"


def group_name(experiments: list[Experiment]) -> str:
    """
    Experiment part of a group's folder name: the experiment's own name, or
    what is being compared, e.g. "compare-defense-prompts".
    """
    if len(experiments) == 1:
        return experiments[0].name

    configs = [experiment.config() for experiment in experiments]
    factors = {
        "datasets": lambda c: c["dataset"],
        "flows": lambda c: c["flow"],
        "models": lambda c: tuple(c["models"].values()),
        **{f"{role}-prompts": (lambda c, role=role: c["prompts"][role]) for role in ("defense", "prosecution", "judge")},
    }
    varying = [name for name, get in factors.items() if len({get(c) for c in configs}) > 1]
    return "compare-" + "-".join(varying) if varying else f"{len(experiments)}-experiments"


def write_json(path: Path, data: dict):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def run_experiments(
    experiments: list[Experiment],
    name: str | None = None,
    output_root: str | Path | None = None,
    **batch_options
) -> Path:
    """
    Run the experiments one after the other (each one runs its evaluations
    concurrently). A failing experiment is recorded and the next one still
    runs. The experiment report is rebuilt after every experiment, so an
    interrupted study still leaves a report of what has finished.

    name:
        Experiment name used in the group folder name. Defaults to the
        experiment's name, or to what varies between the experiments.

    batch_options are passed to TestDataSet.batch_run (max_workers, ...).
    Returns the group folder.
    """
    names = [experiment.name for experiment in experiments]
    duplicates = {name for name in names if names.count(name) > 1}
    if duplicates:
        raise ValueError(f"Experiment names must be unique: {sorted(duplicates)}")

    if output_root is None:
        output_root = run_dir(dataset_label(experiments), name or group_name(experiments))
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    def folder(index, experiment):
        return output_root / f"{index:02d}_{slug(experiment.name)}"

    stop_reason = None
    for index, experiment in enumerate(experiments, start=1):
        print(f"\n### Experiment {index}/{len(experiments)}: {experiment.name}")
        output_dir = folder(index, experiment)
        output_dir.mkdir(parents=True, exist_ok=True)

        config = {**experiment.config(), "status": "running", "error": None}
        write_json(output_dir / "experiment.json", config)
        try:
            experiment.dataset.batch_run(
                flow=experiment.build_flow(),
                output_dir=output_dir,
                run_name=experiment.name,
                **batch_options
            )
            config["status"] = "done"
        except RateLimitExhausted as exception:
            # The quota is shared by every experiment: stop the whole study.
            config["status"] = "stopped"
            config["error"] = str(exception)
            stop_reason = str(exception)
        except Exception as exception:
            config["status"] = "failed"
            config["error"] = f"{type(exception).__name__}: {exception}"
            print(f"[EXPERIMENT FAILED] {experiment.name}\n{traceback.format_exc()}")
        write_json(output_dir / "experiment.json", config)

        if stop_reason:
            # List the experiments that will not run, so the report shows them.
            for later_index, later in enumerate(experiments[index:], start=index + 1):
                later_dir = folder(later_index, later)
                later_dir.mkdir(parents=True, exist_ok=True)
                write_json(later_dir / "experiment.json", {
                    **later.config(), "status": "not run",
                    "error": "Not run: the study stopped because of rate limits."
                })

        last = index == len(experiments) or stop_reason is not None
        try:
            build_experiment_report(output_root, verbose=last)
        except Exception:
            print(f"[REPORT FAILED]\n{traceback.format_exc()}")

        if stop_reason:
            # Terminate the process: waiting longer will not help (e.g. a
            # daily quota). Everything finished so far is saved and reported.
            raise SystemExit(
                f"\n[STOPPED] {stop_reason}\n"
                f"Study folder: {output_root}"
            )

    return output_root

"""
Report for a whole study: every experiment run by one run_experiments() call.

Reads the experiment folders on disk (experiment.json, results.jsonl,
summary.json), so it can be rebuilt at any time:

    python experiment_report.py out/<YYYY-MM-DD>/<experiment group folder>

Writes, in the group folder:
    experiment_report.html     comparison of all experiments + hypothesis tests
    experiment_statistics.json the same numbers, for further analysis
    comparison.csv             one row per experiment

Hypotheses (FNR = correct code flagged as buggy, i.e. over-correction;
FPR = buggy code accepted as correct):

    H1  The workflow has a lower FNR than both single agents.
    H2  The workflow has a lower FPR than both single agents.
    H3  Some flows have a lower FNR than others.
    H4  Some models have a lower FNR than others.
    H5  Some prompt sets have a lower FNR than others.
    H6  Some flows have a lower FPR than others.
    H7  Some models have a lower FPR than others.
    H8  Some prompt sets have a lower FPR than others.

H1/H2 are tested within each experiment (the workflow and the two agents
judged the same items). H3-H8 compare experiments that differ ONLY in the
factor being tested (same dataset and same other settings), pairing their
evaluations item by item.
"""
import argparse
import csv
import json
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

from report_generator import (
    HYPOTHESES,
    binomial_upper_tail,
    calculate_metrics,
    format_p,
    format_percentage,
    holm_correction,
    is_bool,
    load_json,
    load_jsonl,
    newcombe_paired_difference,
    percentage,
    run_statistical_analysis,
    safe_html,
    wilson_interval,
)

# Error rate -> class of the items it is measured on
# (FNR on correct implementations, FPR on buggy ones).
ERROR_RATES = {"FNR": True, "FPR": False}

FACTOR_LABELS = {
    "flow": "Flow",
    "model": "Model",
    "defense_prompts": "Defense prompt set",
    "prosecution_prompts": "Prosecution prompt set",
    "judge_prompts": "Judge prompt set",
    "prompts": "Prompt sets (defense / prosecution / judge)",
}

# Settings that define an experiment's configuration.
SETTINGS = ("dataset", "flow", "model", "defense_prompts", "prosecution_prompts", "judge_prompts")

# Hypothesis -> (error rate, plain name, factors tested). For prompt sets,
# each role is tested on its own, and all three together for experiments
# that change several roles' prompts at once.
FACTOR_HYPOTHESES = {
    "H3": ("FNR", "flows", ["flow"]),
    "H4": ("FNR", "models", ["model"]),
    "H5": ("FNR", "prompt sets", ["defense_prompts", "prosecution_prompts", "judge_prompts", "prompts"]),
    "H6": ("FPR", "flows", ["flow"]),
    "H7": ("FPR", "models", ["model"]),
    "H8": ("FPR", "prompt sets", ["defense_prompts", "prosecution_prompts", "judge_prompts", "prompts"]),
}

RATE_DESCRIPTIONS = {
    "FNR": "false negative rate (correct code flagged as buggy, i.e. over-correction)",
    "FPR": "false positive rate (buggy code accepted as correct)",
}


# ---------------------------------------------------------
# Loading
# ---------------------------------------------------------

def config_from_specs(directory: Path) -> dict | None:
    """Configuration of a run made before experiment.json existed."""
    specs_file = directory / "specs.json"
    if not specs_file.exists():
        return None
    specs = load_json(specs_file)
    summary_file = directory / "summary.json"
    summary = load_json(summary_file) if summary_file.exists() else {}
    agents = specs.get("agents", {})
    roles = ("defense", "prosecution", "judge")
    return {
        "name": summary.get("run_name") or directory.name,
        "dataset": specs.get("dataset"),
        "flow": specs.get("flow", {}).get("name"),
        "models": {role: (agents.get(role) or {}).get("model") for role in roles},
        "prompts": {role: (agents.get(role) or {}).get("name") for role in roles},
        "status": "done",
        "error": None,
    }


def factor_levels(config: dict) -> dict:
    models = config["models"]
    distinct_models = set(models.values())
    model = (
        next(iter(distinct_models)) if len(distinct_models) == 1
        else " / ".join(f"{role}: {name}" for role, name in models.items())
    )
    prompts = config["prompts"]
    return {
        "dataset": config["dataset"],
        "flow": config["flow"],
        "model": model,
        "defense_prompts": prompts["defense"],
        "prosecution_prompts": prompts["prosecution"],
        "judge_prompts": prompts["judge"],
        "prompts": " / ".join(str(prompts[role]) for role in ("defense", "prosecution", "judge")),
    }


def load_experiments(group_dir: Path) -> list[dict]:
    experiments = []
    for directory in sorted(path for path in group_dir.iterdir() if path.is_dir()):
        config_file = directory / "experiment.json"
        config = load_json(config_file) if config_file.exists() else config_from_specs(directory)
        if config is None:
            continue

        results_file = directory / "results.jsonl"
        summary_file = directory / "summary.json"
        experiments.append({
            "dir": directory,
            "name": config["name"],
            "config": config,
            "levels": factor_levels(config),
            "records": load_jsonl(results_file) if results_file.exists() else [],
            "summary": load_json(summary_file) if summary_file.exists() else {},
        })
    return experiments


# ---------------------------------------------------------
# Statistical tests between configurations
# ---------------------------------------------------------

def chi2_sf(x: float, df: int) -> float:
    """P(X >= x) for a chi-square distribution with an integer df (closed form)."""
    if x <= 0:
        return 1.0
    if df % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, df // 2):
            term *= (x / 2) / i
            total += term
        return min(1.0, math.exp(-x / 2) * total)

    root = math.sqrt(x)
    tail = 2 * (1 - NormalDist().cdf(root))
    term, total = root, 0.0
    for i in range(1, (df - 1) // 2 + 1):
        if i > 1:
            term *= x / (2 * i - 1)
        total += term
    return min(1.0, tail + math.sqrt(2 / math.pi) * math.exp(-x / 2) * total)


def mcnemar_two_sided(b: int, c: int) -> tuple[float, float]:
    """
    Two-sided exact and mid-p McNemar tests from the discordant counts
    (b: only the first configuration erred, c: only the second did).
    """
    n = b + c
    if n == 0:
        return 1.0, 1.0
    k = max(b, c)
    tail = binomial_upper_tail(k, n)
    point = math.comb(n, k) / 2 ** n
    return min(1.0, 2 * tail), min(1.0, 2 * (tail - 0.5 * point))


def cochran_q(rows: list[list[int]]) -> dict:
    """
    Cochran's Q test: do k configurations have the same error rate on the
    same items? rows[i][j] = 1 if configuration j erred on item i.
    """
    k = len(rows[0]) if rows else 0
    columns = [sum(row[j] for row in rows) for j in range(k)]
    row_totals = [sum(row) for row in rows]
    total = sum(row_totals)
    denominator = k * total - sum(r * r for r in row_totals)

    if k < 2 or denominator == 0:
        statistic, p_value = 0.0, 1.0
    else:
        statistic = (k - 1) * (k * sum(c * c for c in columns) - total ** 2) / denominator
        p_value = chi2_sf(statistic, k - 1)

    # Only items where the configurations disagree carry information. The
    # chi-square approximation is commonly trusted when (items) x k >= 24.
    informative = sum(0 < r < k for r in row_totals)
    return {
        "statistic": statistic,
        "df": k - 1,
        "p_value": p_value,
        "informative_items": informative,
        "small_sample": informative * k < 24,
    }


def paired_errors(experiments: list[dict], expected_class: bool) -> list[list[int]]:
    """
    Error indicators of the workflow (final verdict) on the items of the
    given class that every experiment evaluated, one row per item.
    """
    per_experiment = [
        {
            record["evaluation_id"]: int(record["final_verdict"] != expected_class)
            for record in experiment["records"]
            if record.get("expected_verdict") is expected_class
            and is_bool(record.get("final_verdict"))
        }
        for experiment in experiments
    ]
    common = sorted(set.intersection(*(set(errors) for errors in per_experiment)))
    return [[errors[item] for errors in per_experiment] for item in common]


def compare_configurations(experiments, factor, rate, primary_test, confidence):
    """Compare the error rate of configurations that differ only in `factor`."""
    expected_class = ERROR_RATES[rate]
    rows = paired_errors(experiments, expected_class)
    n = len(rows)
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)

    levels = []
    for j, experiment in enumerate(experiments):
        errors = sum(row[j] for row in rows)
        low, high = wilson_interval(errors, n, z) if n else (None, None)
        levels.append({
            "experiment": experiment["name"],
            "level": experiment["levels"][factor],
            "items": n,
            "errors": errors,
            "rate": percentage(errors, n),
            "ci_lower": low,
            "ci_upper": high,
        })

    pairwise = []
    for i, j in combinations(range(len(experiments)), 2):
        both = sum(row[i] and row[j] for row in rows)
        only_i = sum(row[i] and not row[j] for row in rows)
        only_j = sum(row[j] and not row[i] for row in rows)
        neither = n - both - only_i - only_j
        p_exact, p_mid = mcnemar_two_sided(only_i, only_j)
        # Difference = rate of i - rate of j (positive: j makes fewer errors).
        interval = newcombe_paired_difference(both, only_i, only_j, neither, confidence) if n else None
        pairwise.append({
            "a": levels[i]["level"],
            "b": levels[j]["level"],
            "rate_a": levels[i]["rate"],
            "rate_b": levels[j]["rate"],
            "only_a_erred": only_i,
            "only_b_erred": only_j,
            "difference": interval[0] if interval else None,
            "ci_lower": interval[1] if interval else None,
            "ci_upper": interval[2] if interval else None,
            "p_exact": p_exact,
            "p_mid": p_mid,
        })

    p_key = "p_exact" if primary_test == "exact" else "p_mid"
    adjusted = holm_correction({index: pair[p_key] for index, pair in enumerate(pairwise)})
    for index, pair in enumerate(pairwise):
        pair["adjusted_p"] = adjusted.get(index)

    if len(experiments) == 2:
        pair = pairwise[0]
        omnibus = {
            "test": f"McNemar ({'exact' if primary_test == 'exact' else 'mid-p'}, two-sided)",
            "statistic": None,
            "p_value": pair[p_key],
            "small_sample": False,
            "informative_items": pair["only_a_erred"] + pair["only_b_erred"],
        }
    else:
        omnibus = {"test": "Cochran's Q (chi-square approximation)", **cochran_q(rows)}

    rated = [level for level in levels if level["rate"] is not None]
    best = min(rated, key=lambda level: level["rate"]) if rated else None
    return {
        "factor": factor,
        "items": n,
        "levels": levels,
        "omnibus": omnibus,
        "pairwise": pairwise,
        "lowest": best["level"] if best else None,
    }


def strata(experiments: list[dict], factor: str) -> list[list[dict]]:
    """
    Groups of experiments that share every setting except `factor`, with at
    least two different values of it. Only such groups isolate the factor.
    """
    varied = (
        {"defense_prompts", "prosecution_prompts", "judge_prompts"}
        if factor == "prompts" else {factor}
    )
    fixed = [setting for setting in SETTINGS if setting not in varied]

    groups: dict[tuple, list[dict]] = {}
    for experiment in experiments:
        if not experiment["records"]:
            continue
        key = tuple(experiment["levels"][setting] for setting in fixed)
        groups.setdefault(key, []).append(experiment)

    result = []
    for members in groups.values():
        # One experiment per value; a repeated configuration is a replicate
        # and would break the item-by-item pairing.
        by_level = {}
        for experiment in members:
            by_level.setdefault(experiment["levels"][factor], experiment)
        if len(by_level) >= 2:
            result.append(list(by_level.values()))
    return result


# ---------------------------------------------------------
# Analysis
# ---------------------------------------------------------

def experiment_metrics(experiment: dict, confidence: float) -> dict:
    records = experiment["records"]
    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
    workflow = calculate_metrics(records, "final_verdict")
    counts = workflow["counts"]

    def rate_with_ci(errors, n):
        if not n:
            return {"rate": None, "ci_lower": None, "ci_upper": None, "n": 0}
        low, high = wilson_interval(errors, n, z)
        return {"rate": errors / n, "ci_lower": low, "ci_upper": high, "n": n}

    summary = experiment["summary"]
    return {
        "evaluations": summary.get("total_evaluations"),
        "successful": summary.get("successful_evaluations", len(records)),
        "skipped": summary.get("skipped_evaluations"),
        "accuracy": workflow["accuracy"],
        "precision": workflow["precision"],
        "recall": workflow["recall"],
        "f1": workflow["f1"],
        "balanced_accuracy": workflow["balanced_accuracy"],
        "mcc": workflow["mcc"],
        "fnr": rate_with_ci(counts["FN"], counts["FN"] + counts["TP"]),
        "fpr": rate_with_ci(counts["FP"], counts["FP"] + counts["TN"]),
        "defense_accuracy": calculate_metrics(records, "defense_verdict")["accuracy"],
        "prosecution_accuracy": calculate_metrics(records, "prosecution_verdict")["accuracy"],
        "judge_rate": (
            sum(record.get("judge_needed") is True for record in records) / len(records)
            if records else None
        ),
        "runtime_seconds": summary.get("total_runtime_seconds"),
    }


def analyse(experiments, alpha=0.05, primary_test="exact", confidence=0.95) -> dict:
    p_key = "iu_p_exact" if primary_test == "exact" else "iu_p_mid"

    # ----- H1 / H2: workflow vs both single agents, in each experiment
    within = {}
    for experiment in experiments:
        if not experiment["records"]:
            continue
        stats = run_statistical_analysis(
            experiment["records"], alpha=alpha, primary_test=primary_test, confidence=confidence
        )
        within[experiment["name"]] = stats

    family = {
        (name, hypothesis): stats["hypotheses"][title][p_key]
        for name, stats in within.items()
        for hypothesis, (title, *_rest) in zip(("H1", "H2"), HYPOTHESES)
    }
    adjusted = holm_correction(family)

    workflow_hypotheses = {}
    for hypothesis, (title, statement, versus_defense, versus_prosecution) in zip(("H1", "H2"), HYPOTHESES):
        rows = []
        for name, stats in within.items():
            result = stats["hypotheses"][title]
            defense = stats["comparisons"][versus_defense]
            prosecution = stats["comparisons"][versus_prosecution]
            adjusted_p = adjusted.get((name, hypothesis))
            if defense["paired"] == 0 or prosecution["paired"] == 0:
                status = "INCONCLUSIVE"
            elif adjusted_p is not None and adjusted_p < alpha and result["observed_improvement"]:
                status = "SUPPORTED"
            else:
                status = "NOT SUPPORTED"
            rows.append({
                "experiment": name,
                "items": defense["paired"],
                "workflow_rate": defense["workflow_error_rate"],
                "defense_rate": defense["baseline_error_rate"],
                "prosecution_rate": prosecution["baseline_error_rate"],
                "p_value": result[p_key],
                "adjusted_p": adjusted_p,
                "posterior": result["weakest_posterior"],
                "underpowered": result["underpowered"],
                "status": status,
            })
        supported = sum(row["status"] == "SUPPORTED" for row in rows)
        rate = "FNR" if hypothesis == "H1" else "FPR"
        workflow_hypotheses[hypothesis] = {
            "title": f"{hypothesis}: The workflow lowers the {rate}",
            "statement": statement,
            "rate": rate,
            "experiments": rows,
            "status": (
                "NOT TESTABLE" if not rows
                else "SUPPORTED" if supported
                else "NOT SUPPORTED"
            ),
            "summary": (
                "No experiment has results yet." if not rows
                else f"Supported in {supported} of {len(rows)} experiment(s)."
            ),
        }

    # ----- H3 - H8: configurations that differ in one factor
    factor_hypotheses = {}
    omnibus_family = {}
    for hypothesis, (rate, plural, factors) in FACTOR_HYPOTHESES.items():
        comparisons = []
        seen = set()
        for factor in factors:
            for group in strata(experiments, factor):
                members = frozenset(experiment["name"] for experiment in group)
                if members in seen:  # same comparison as a single-role factor
                    continue
                seen.add(members)
                comparison = compare_configurations(group, factor, rate, primary_test, confidence)
                fixed = {
                    setting: group[0]["levels"][setting]
                    for setting in SETTINGS
                    if setting != factor
                    and not (factor == "prompts" and setting.endswith("_prompts"))
                }
                comparison["fixed"] = fixed
                comparisons.append(comparison)
                omnibus_family[(hypothesis, len(comparisons) - 1)] = comparison["omnibus"]["p_value"]
        factor_hypotheses[hypothesis] = {
            "title": f"{hypothesis}: Some {plural} have a lower {rate} than others",
            "statement": (
                f"Among experiments that differ only in their {plural[:-1]}, the workflow's "
                f"{RATE_DESCRIPTIONS[rate]} is not the same for every {plural[:-1]}."
            ),
            "rate": rate,
            "comparisons": comparisons,
        }

    # Holm correction across every between-configuration test of H3-H8.
    adjusted_omnibus = holm_correction(omnibus_family)
    for hypothesis, result in factor_hypotheses.items():
        significant = []
        for index, comparison in enumerate(result["comparisons"]):
            adjusted_p = adjusted_omnibus.get((hypothesis, index))
            comparison["omnibus"]["adjusted_p"] = adjusted_p
            comparison["significant"] = adjusted_p is not None and adjusted_p < alpha
            if comparison["significant"]:
                significant.append(comparison)

        if not result["comparisons"]:
            result["status"] = "NOT TESTABLE"
            result["summary"] = (
                "No two experiments differ only in this factor. Add experiments that "
                "change it while keeping everything else fixed."
            )
        elif significant:
            result["status"] = "SUPPORTED"
            winners = {}
            for comparison in significant:
                key = (comparison["factor"], comparison["lowest"])
                winners[key] = winners.get(key, 0) + 1
            result["summary"] = (
                f"{len(significant)} of {len(result['comparisons'])} comparison(s) significant. " + " ".join(
                    f"{FACTOR_LABELS[factor]}: '{lowest}' has the lowest {result['rate']}"
                    + (f" (in {count} comparisons)." if count > 1 else ".")
                    for (factor, lowest), count in winners.items()
                )
            )
        else:
            result["status"] = "NOT SUPPORTED"
            result["summary"] = (
                f"{len(result['comparisons'])} comparison(s), none significant after correction."
            )

    return {
        "alpha": alpha,
        "primary_test": primary_test,
        "confidence": confidence,
        "experiments": [
            {
                "name": experiment["name"],
                "folder": experiment["dir"].name,
                "has_report": (experiment["dir"] / "report.html").exists(),
                "status": experiment["config"].get("status"),
                "error": experiment["config"].get("error"),
                "settings": {setting: experiment["levels"][setting] for setting in SETTINGS},
                "metrics": experiment_metrics(experiment, confidence),
            }
            for experiment in experiments
        ],
        "workflow_hypotheses": workflow_hypotheses,
        "factor_hypotheses": factor_hypotheses,
    }


# ---------------------------------------------------------
# Output: CSV, console, HTML
# ---------------------------------------------------------

COMPARISON_COLUMNS = [
    "experiment", "folder", "status", *SETTINGS,
    "evaluations", "successful", "skipped",
    "accuracy", "precision", "recall", "f1", "balanced_accuracy", "mcc",
    "fnr", "fnr_ci_lower", "fnr_ci_upper", "fpr", "fpr_ci_lower", "fpr_ci_upper",
    "defense_accuracy", "prosecution_accuracy", "judge_rate", "runtime_seconds", "error",
]


def comparison_rows(analysis: dict) -> list[dict]:
    rows = []
    for experiment in analysis["experiments"]:
        metrics = experiment["metrics"]
        row = {
            "experiment": experiment["name"],
            "folder": experiment["folder"],
            "status": experiment["status"],
            "error": experiment["error"],
            **experiment["settings"],
            **{key: value for key, value in metrics.items() if key not in ("fnr", "fpr")},
        }
        for rate in ("fnr", "fpr"):
            row[rate] = metrics[rate]["rate"]
            row[f"{rate}_ci_lower"] = metrics[rate]["ci_lower"]
            row[f"{rate}_ci_upper"] = metrics[rate]["ci_upper"]
        rows.append(row)
    return rows


def print_comparison(analysis: dict):
    def fmt(value):
        if value is None:
            return "-"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    rows = comparison_rows(analysis)
    columns = ["experiment", "successful", "evaluations", "accuracy", "fnr", "fpr", "f1", "mcc", "judge_rate"]
    table = [columns] + [[fmt(row.get(column)) for column in columns] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)
    for index, line in enumerate(table):
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)))
        if index == 0:
            print("  ".join("-" * width for width in widths))

    print("\nHypotheses:")
    for result in [*analysis["workflow_hypotheses"].values(), *analysis["factor_hypotheses"].values()]:
        print(f"  {result['title']}: {result['status']}. {result['summary']}")


STATUS_CSS = {
    "SUPPORTED": "supported",
    "NOT SUPPORTED": "not-supported",
    "INCONCLUSIVE": "inconclusive",
    "NOT TESTABLE": "inconclusive",
}


def rate_cell(value: dict) -> str:
    if value["rate"] is None:
        return '<td class="num">N/A</td>'
    width = max(1.0, value["rate"] * 100)
    return f"""<td class="num">
        <div class="rate">{format_percentage(value["rate"])}
            <span class="ci">[{format_percentage(value["ci_lower"])}, {format_percentage(value["ci_upper"])}]</span></div>
        <div class="bar"><span style="width:{width:.1f}%"></span></div>
    </td>"""


def format_difference(pair: dict) -> str:
    if pair["difference"] is None:
        return "N/A"
    return (
        f"{pair['difference'] * 100:+.1f} pp "
        f"<span class=\"ci\">[{pair['ci_lower'] * 100:+.1f}, {pair['ci_upper'] * 100:+.1f}]</span>"
    )


def build_experiment_table(analysis: dict) -> str:
    rows = []
    for index, experiment in enumerate(analysis["experiments"], start=1):
        metrics = experiment["metrics"]
        settings = experiment["settings"]
        report = Path(experiment["folder"]) / "report.html"
        name = safe_html(experiment["name"])
        link = f'<a href="{safe_html(report.as_posix())}">{name}</a>' if experiment["has_report"] else name
        error = f'<div class="error">{safe_html(experiment["error"])}</div>' if experiment["error"] else ""
        evaluations = (
            f'{metrics["successful"]}/{metrics["evaluations"]}'
            if metrics["evaluations"] is not None else "-"
        )
        rows.append(f"""
            <tr>
                <td class="num">{index}</td>
                <td>{link}{error}</td>
                <td>{safe_html(settings["dataset"])}</td>
                <td>{safe_html(settings["flow"])}</td>
                <td>{safe_html(settings["model"])}</td>
                <td class="prompts">{safe_html(settings["defense_prompts"])}<br>{safe_html(settings["prosecution_prompts"])}<br>{safe_html(settings["judge_prompts"])}</td>
                <td class="num">{evaluations}</td>
                <td class="num">{format_percentage(metrics["accuracy"])}</td>
                {rate_cell(metrics["fnr"])}
                {rate_cell(metrics["fpr"])}
                <td class="num">{format_percentage(metrics["f1"])}</td>
                <td class="num">{"N/A" if metrics["mcc"] is None else f'{metrics["mcc"]:.3f}'}</td>
                <td class="num">{format_percentage(metrics["judge_rate"])}</td>
            </tr>""")
    return f"""
        <table>
            <thead><tr>
                <th>#</th><th>Experiment</th><th>Dataset</th><th>Flow</th><th>Model</th>
                <th>Prompt sets<br><span class="sub">defense / prosecution / judge</span></th>
                <th>Evaluated</th><th>Accuracy</th><th>FNR [CI]</th><th>FPR [CI]</th>
                <th>F1</th><th>MCC</th><th>Judge rate</th>
            </tr></thead>
            <tbody>{"".join(rows)}</tbody>
        </table>"""


def build_card(result: dict) -> str:
    css = STATUS_CSS.get(result["status"], "inconclusive")
    return f"""
        <div class="card {css}">
            <h3>{safe_html(result["title"])}</h3>
            <strong class="status">{safe_html(result["status"])}</strong>
            <p>{safe_html(result["summary"])}</p>
        </div>"""


def build_workflow_section(result: dict) -> str:
    rate = result["rate"]
    rows = "".join(f"""
        <tr>
            <td>{safe_html(row["experiment"])}</td>
            <td class="num">{row["items"]}</td>
            <td class="num">{format_percentage(row["workflow_rate"])}</td>
            <td class="num">{format_percentage(row["defense_rate"])}</td>
            <td class="num">{format_percentage(row["prosecution_rate"])}</td>
            <td class="num">{format_p(row["p_value"])}</td>
            <td class="num">{format_p(row["adjusted_p"])}</td>
            <td class="num">{format_percentage(row["posterior"])}</td>
            <td><span class="pill {STATUS_CSS[row["status"]]}">{row["status"]}</span>{
                ' <span class="sub">(too few items to reach significance)</span>' if row["underpowered"] else ""}</td>
        </tr>""" for row in result["experiments"])
    if not rows:
        return f"<h3>{safe_html(result['title'])}</h3><p class='notice'>{safe_html(result['summary'])}</p>"
    return f"""
        <h3>{safe_html(result["title"])}</h3>
        <p class="statement">{safe_html(result["statement"])}</p>
        <table>
            <thead><tr>
                <th>Experiment</th><th>Items</th><th>Workflow {rate}</th><th>Defense {rate}</th>
                <th>Prosecution {rate}</th><th>p (IU)</th><th>p (Holm, all experiments)</th>
                <th>P(workflow better)</th><th>Result</th>
            </tr></thead>
            <tbody>{rows}</tbody>
        </table>"""


def build_factor_section(result: dict, analysis: dict) -> str:
    parts = [
        f'<h3>{safe_html(result["title"])} '
        f'<span class="pill {STATUS_CSS[result["status"]]}">{result["status"]}</span></h3>',
        f'<p class="statement">{safe_html(result["statement"])}</p>',
    ]
    if not result["comparisons"]:
        parts.append(f'<p class="notice">{safe_html(result["summary"])}</p>')
        return "\n".join(parts)

    rate = result["rate"]
    for comparison in result["comparisons"]:
        omnibus = comparison["omnibus"]
        fixed = ", ".join(
            f"{FACTOR_LABELS.get(key, key.capitalize())}: <strong>{safe_html(value)}</strong>"
            for key, value in comparison["fixed"].items()
        )
        levels = "".join(f"""
            <tr>
                <td>{safe_html(level["level"])}{' <span class="pill supported">lowest</span>' if level["level"] == comparison["lowest"] else ""}</td>
                <td>{safe_html(level["experiment"])}</td>
                <td class="num">{level["errors"]}/{level["items"]}</td>
                {rate_cell(level)}
            </tr>""" for level in comparison["levels"])
        pairs = "".join(f"""
            <tr>
                <td>{safe_html(pair["a"])} vs {safe_html(pair["b"])}</td>
                <td class="num">{format_percentage(pair["rate_a"])} vs {format_percentage(pair["rate_b"])}</td>
                <td class="num">{pair["only_a_erred"]} / {pair["only_b_erred"]}</td>
                <td class="num">{format_difference(pair)}</td>
                <td class="num">{format_p(pair["p_exact"] if analysis["primary_test"] == "exact" else pair["p_mid"])}</td>
                <td class="num">{format_p(pair["adjusted_p"])}</td>
            </tr>""" for pair in comparison["pairwise"])
        statistic = (
            f"Q = {omnibus['statistic']:.2f}, df = {omnibus['df']}, "
            if omnibus.get("statistic") is not None else ""
        )
        warning = (
            '<p class="notice">Few items where the configurations disagree: the chi-square '
            'approximation may be unreliable here. Rely on the exact pairwise tests below.</p>'
            if omnibus.get("small_sample") else ""
        )
        parts.append(f"""
            <div class="comparison {'significant' if comparison['significant'] else ''}">
                <h4>{safe_html(FACTOR_LABELS[comparison["factor"]])} compared, on {comparison["items"]} paired item(s)</h4>
                <p class="fixed">Fixed: {fixed}</p>
                <table>
                    <thead><tr><th>{safe_html(FACTOR_LABELS[comparison["factor"]])}</th><th>Experiment</th><th>Errors</th><th>{rate} [CI]</th></tr></thead>
                    <tbody>{levels}</tbody>
                </table>
                <p class="test">{safe_html(omnibus["test"])}: {statistic}p = <strong>{format_p(omnibus["p_value"])}</strong>,
                    Holm-adjusted across H3-H8: <strong>{format_p(omnibus["adjusted_p"])}</strong>
                    ({'significant' if comparison['significant'] else 'not significant'} at &alpha; = {analysis["alpha"]})</p>
                {warning}
                <table>
                    <thead><tr><th>Pair (A vs B)</th><th>{rate} A vs B</th><th>Only A erred / only B erred</th>
                        <th>A &minus; B [{analysis["confidence"]:.0%} CI]</th><th>p (two-sided)</th><th>p (Holm, within comparison)</th></tr></thead>
                    <tbody>{pairs}</tbody>
                </table>
            </div>""")
    return "\n".join(parts)


METHODS = """
<ul>
    <li><strong>Classes.</strong> A correct implementation is the positive class. FNR is the share of
        correct implementations the workflow flagged as buggy (over-correction); FPR is the share of
        buggy implementations it accepted. 95% intervals on single rates are Wilson score intervals.</li>
    <li><strong>H1/H2</strong> use the same test as each experiment's own report: one-sided paired McNemar
        tests of the workflow against each single agent on the same items, combined with an
        intersection-union test (the workflow must beat <em>both</em> agents, so the larger p-value counts).
        Here, Holm's correction runs across H1 and H2 in <em>all</em> experiments, so these p-values can be
        larger than in a single experiment's report.</li>
    <li><strong>H3-H8</strong> compare experiments that differ only in the tested factor: same dataset and
        same other settings. Their evaluations are paired by item (only items every compared experiment
        evaluated successfully are used). Two configurations: two-sided exact (or mid-p) McNemar test.
        More than two: Cochran's Q test, then pairwise McNemar tests. Differences come with Newcombe
        paired intervals; a positive A &minus; B means B makes fewer errors.</li>
    <li><strong>Multiple testing.</strong> The omnibus tests of H3-H8 form one family, Holm-corrected
        together. Pairwise tests are Holm-corrected within their comparison. A hypothesis is supported
        when at least one comparison is significant after correction.</li>
    <li><strong>Not testable</strong> means no two experiments differ in that factor alone: for example,
        comparing models needs experiments with different models and the same dataset, flow and prompts.</li>
</ul>
"""

STYLE = """
    * { box-sizing: border-box; }
    body { margin: 0; padding: 32px; background: #f4f6f9; color: #202938;
           font-family: Arial, Helvetica, sans-serif; }
    .container { max-width: 1400px; margin: auto; }
    h1 { margin: 0 0 8px; font-size: 32px; }
    h2 { margin: 0 0 18px; font-size: 22px; }
    h3 { margin: 26px 0 8px; }
    h4 { margin: 0 0 6px; }
    section, header { background: white; border-radius: 12px; padding: 26px 30px; margin-bottom: 24px; }
    header p, .statement, .fixed { color: #586579; line-height: 1.5; }
    .eyebrow { text-transform: uppercase; letter-spacing: .08em; font-size: 12px; color: #64748b; }
    .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
    .card { border-radius: 10px; padding: 16px 18px; border: 1px solid #e1e7ef; border-left-width: 6px; }
    .card h3 { margin: 0 0 8px; font-size: 15px; }
    .card p { margin: 8px 0 0; font-size: 13px; color: #475569; line-height: 1.45; }
    .supported { border-left-color: #16a34a; }
    .not-supported { border-left-color: #dc2626; }
    .inconclusive { border-left-color: #94a3b8; }
    .status { font-size: 13px; letter-spacing: .04em; }
    .pill { display: inline-block; font-size: 11px; font-weight: bold; padding: 2px 8px;
            border-radius: 999px; background: #e2e8f0; color: #334155; vertical-align: middle; }
    .pill.supported { background: #dcfce7; color: #166534; }
    .pill.not-supported { background: #fee2e2; color: #991b1b; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; margin: 10px 0 16px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #e5eaf1; text-align: left; vertical-align: top; }
    th { background: #f8fafc; font-size: 12px; color: #475569; }
    td.num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
    .ci, .sub { color: #64748b; font-size: 11px; font-weight: normal; }
    .prompts { font-size: 12px; color: #475569; }
    .rate { margin-bottom: 4px; }
    .bar { height: 5px; background: #eef2f7; border-radius: 3px; min-width: 90px; }
    .bar span { display: block; height: 100%; background: #6366f1; border-radius: 3px; }
    .comparison { border: 1px solid #e1e7ef; border-radius: 10px; padding: 16px 18px; margin: 12px 0; }
    .comparison.significant { border-color: #86efac; background: #f7fef9; }
    .test { font-size: 13px; }
    .notice { background: #fff7ed; border: 1px solid #fed7aa; color: #9a3412; border-radius: 8px;
              padding: 10px 12px; font-size: 13px; }
    .error { color: #b91c1c; font-size: 12px; margin-top: 4px; }
    a { color: #4338ca; }
    @media (max-width: 700px) { body { padding: 12px; } section, header { padding: 18px 16px; } }
"""


def build_html(group_dir: Path, analysis: dict) -> str:
    experiments = analysis["experiments"]
    cards = "".join(build_card(result) for result in [
        *analysis["workflow_hypotheses"].values(), *analysis["factor_hypotheses"].values()
    ])
    workflow_sections = "".join(build_workflow_section(r) for r in analysis["workflow_hypotheses"].values())
    factor_sections = "".join(build_factor_section(r, analysis) for r in analysis["factor_hypotheses"].values())
    datasets = sorted({str(e["settings"]["dataset"]) for e in experiments})
    test_label = "exact" if analysis["primary_test"] == "exact" else "mid-p"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Experiment Report - {safe_html(group_dir.name)}</title>
    <style>{STYLE}</style>
</head>
<body>
<div class="container">
    <header>
        <div class="eyebrow">Experiment report</div>
        <h1>{safe_html(group_dir.name)}</h1>
        <p>{len(experiments)} experiment(s) on {safe_html(", ".join(datasets))}.
           Decisions use {test_label} McNemar tests at &alpha; = {analysis["alpha"]},
           with {analysis["confidence"]:.0%} confidence intervals.
           Generated {datetime.now():%Y-%m-%d %H:%M}.</p>
    </header>

    <section>
        <h2>Hypotheses at a glance</h2>
        <div class="cards">{cards}</div>
    </section>

    <section>
        <h2>Experiments</h2>
        <p class="statement">Workflow (final verdict) metrics. Click an experiment for its own detailed report.</p>
        <div class="table-wrap">{build_experiment_table(analysis)}</div>
    </section>

    <section>
        <h2>Workflow vs single agents (H1, H2)</h2>
        <div class="table-wrap">{workflow_sections}</div>
    </section>

    <section>
        <h2>Comparisons between configurations (H3-H8)</h2>
        <div class="table-wrap">{factor_sections}</div>
    </section>

    <section>
        <h2>Methods</h2>
        {METHODS}
    </section>
</div>
</body>
</html>"""


def build_experiment_report(group_dir, alpha=0.05, primary_test="exact", confidence=0.95, verbose=True) -> Path:
    group_dir = Path(group_dir)
    experiments = load_experiments(group_dir)
    analysis = analyse(experiments, alpha=alpha, primary_test=primary_test, confidence=confidence)

    with (group_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=COMPARISON_COLUMNS)
        writer.writeheader()
        writer.writerows(comparison_rows(analysis))

    with (group_dir / "experiment_statistics.json").open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=2, ensure_ascii=False, default=str)

    report_file = group_dir / "experiment_report.html"
    report_file.write_text(build_html(group_dir, analysis), encoding="utf-8")

    if verbose:
        print_comparison(analysis)
        print(f"\nExperiment report: {report_file}")
    return report_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the report of a group of experiments.")
    parser.add_argument("group_dir", help="Folder created by run_experiments (contains one folder per experiment).")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--primary-test", choices=["exact", "mid_p"], default="exact")
    parser.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    build_experiment_report(args.group_dir, args.alpha, args.primary_test, args.confidence)

import argparse
import html
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import NormalDist, median


EVALUATORS = ("Defense", "Prosecution", "Workflow")

# (title, plain-language statement, comparison vs Defense, comparison vs Prosecution)
HYPOTHESES = [
    (
        "H1: Reduced over-correction",
        "The agentic workflow has a lower false negative rate (FNR) than both "
        "the Defense agent and the Prosecution agent. FNR is the share of "
        "correct implementations that were wrongly flagged as buggy.",
        "FNR: Workflow vs Defense",
        "FNR: Workflow vs Prosecution",
    ),
    (
        "H2: Reduced unsafe acceptance",
        "The agentic workflow has a lower false positive rate (FPR) than both "
        "the Defense agent and the Prosecution agent. FPR is the share of "
        "buggy implementations that were wrongly accepted as correct.",
        "FPR: Workflow vs Defense",
        "FPR: Workflow vs Prosecution",
    ),
]


# ---------------------------------------------------------
# File loading
# ---------------------------------------------------------

def load_jsonl(file_path):
    """Load a JSONL file, where each non-empty line is one JSON object."""
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {file_path}: {error}"
                ) from error

    return records


def load_json(file_path):
    """Load a regular JSON file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------
# General helpers
# ---------------------------------------------------------

def is_bool(value):
    """Return True only for actual Python booleans."""
    return isinstance(value, bool)


def is_number(value):
    """Return True for real numbers (booleans excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def percentage(numerator, denominator):
    if denominator == 0:
        return None
    return numerator / denominator


def format_percentage(value):
    if value is None:
        return "N/A"
    return f"{value:.1%}"


def format_number(value):
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def format_p(value):
    if value is None:
        return "N/A"
    if value < 0.0001:
        return "&lt;0.0001"
    return f"{value:.4f}"


def format_pp(value):
    """Format a proportion difference as signed percentage points."""
    if value is None:
        return "N/A"
    return f"{value * 100:+.1f} pp"


def format_ci(delta, lower, upper):
    if delta is None or lower is None or upper is None:
        return "N/A"
    return (
        f"{delta * 100:+.1f} pp "
        f"[{lower * 100:+.1f}, {upper * 100:+.1f}]"
    )


def format_duration(seconds):
    if seconds is None:
        return "Not recorded"

    seconds = float(seconds)

    if seconds < 60:
        return f"{seconds:.1f}s"

    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)

    if hours >= 1:
        return f"{int(hours)}h {int(minutes):02d}m {int(secs):02d}s"

    return f"{int(minutes)}m {int(secs):02d}s"


def parse_iso(value):
    if not value:
        return None

    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def format_datetime(value):
    if value is None:
        return "Not recorded"

    text = value.strftime("%a, %b %d, %Y at %H:%M:%S")
    zone = value.tzname()

    return f"{text} {zone}" if zone else text


def safe_html(value):
    if value is None:
        return "Not specified"
    return html.escape(str(value))


def json_for_script(value):
    """
    Serialize data safely for embedding inside a JavaScript script tag.
    """
    return (
        json.dumps(value, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


# ---------------------------------------------------------
# Confusion matrices and classification metrics
# ---------------------------------------------------------

def calculate_metrics(records, prediction_key):
    """
    Calculate classification metrics.

    True  = correct implementation (positive class)
    False = buggy implementation (negative class)

    TP: correct implementation predicted correct
    FN: correct implementation predicted buggy
    FP: buggy implementation predicted correct
    TN: buggy implementation predicted buggy
    """

    counts = {
        "TP": 0,
        "FP": 0,
        "TN": 0,
        "FN": 0
    }

    skipped = 0

    for record in records:
        expected = record.get("expected_verdict")
        predicted = record.get(prediction_key)

        if not is_bool(expected) or not is_bool(predicted):
            skipped += 1
            continue

        if expected is True and predicted is True:
            counts["TP"] += 1

        elif expected is True and predicted is False:
            counts["FN"] += 1

        elif expected is False and predicted is True:
            counts["FP"] += 1

        elif expected is False and predicted is False:
            counts["TN"] += 1

    tp = counts["TP"]
    fp = counts["FP"]
    tn = counts["TN"]
    fn = counts["FN"]

    total = tp + fp + tn + fn

    accuracy = percentage(tp + tn, total)
    precision = percentage(tp, tp + fp)
    recall = percentage(tp, tp + fn)
    specificity = percentage(tn, tn + fp)

    fnr = percentage(fn, fn + tp)
    fpr = percentage(fp, fp + tn)

    f1 = (
        percentage(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )

    balanced_accuracy = (
        (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None
    )

    denominator = math.sqrt(
        (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    )

    mcc = (
        ((tp * tn) - (fp * fn)) / denominator
        if denominator != 0
        else None
    )

    return {
        "counts": counts,
        "total": total,
        "skipped": skipped,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "fnr": fnr,
        "fpr": fpr,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc
    }


# ---------------------------------------------------------
# Statistical building blocks
# ---------------------------------------------------------

def binomial_upper_tail(successes, trials):
    """P(X >= successes) for X ~ Binomial(trials, 0.5)."""
    return sum(
        math.comb(trials, k)
        for k in range(successes, trials + 1)
    ) / (2 ** trials)


def exact_binomial_test_greater(successes, trials):
    """
    One-sided exact binomial test:

        H0: p = 0.5
        H1: p > 0.5

    Used for the exact McNemar test on discordant paired predictions.
    """

    if trials == 0:
        return None

    return binomial_upper_tail(successes, trials)


def mid_p_binomial_test_greater(successes, trials):
    """
    One-sided mid-p version of the exact binomial test.

    Counts only half of the probability of the observed outcome, which
    removes most of the exact test's conservativeness at small samples.
    """

    if trials == 0:
        return None

    point = math.comb(trials, successes) / (2 ** trials)

    return binomial_upper_tail(successes, trials) - 0.5 * point


def posterior_probability_improvement(improvements, regressions):
    """
    Bayesian probability that the workflow is genuinely better.

    Model: improvements, regressions and "no change" follow a multinomial
    distribution with a uniform Dirichlet(1, 1, 1) prior. The question
    "are improvements more likely than regressions?" only depends on the
    ratio improvements / (improvements + regressions), which has a
    Beta(improvements + 1, regressions + 1) posterior.

        P(Beta(a, b) > 0.5) = P(Binomial(a + b - 1, 0.5) <= a - 1)

    This is exact: no simulation is needed.
    """

    a = improvements + 1
    b = regressions + 1
    n = a + b - 1

    return sum(math.comb(n, k) for k in range(0, a)) / (2 ** n)


def wilson_interval(successes, n, z):
    """Wilson score interval for a single proportion."""

    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator

    half_width = (
        z
        * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        / denominator
    )

    return centre - half_width, centre + half_width


def newcombe_paired_difference(a, b, c, d, confidence=0.95):
    """
    Newcombe (1998, method 10) confidence interval for the difference
    between two proportions measured on the SAME cases.

    Contingency counts:
        a = both systems wrong
        b = baseline wrong, workflow right   (improvements)
        c = baseline right, workflow wrong   (regressions)
        d = both systems right

    Returns (difference, lower, upper) where

        difference = baseline error rate - workflow error rate

    so a positive value means the workflow makes fewer errors.
    """

    n = a + b + c + d

    if n == 0:
        return None

    z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)

    p1 = (a + b) / n      # baseline error rate
    p2 = (a + c) / n      # workflow error rate

    l1, u1 = wilson_interval(a + b, n, z)
    l2, u2 = wilson_interval(a + c, n, z)

    # Correlation correction between the two paired proportions.
    scale = (a + b) * (c + d) * (a + c) * (b + d)

    if scale == 0:
        phi = 0.0
    else:
        cross = a * d - b * c

        if cross > n / 2:
            cross -= n / 2
        elif cross >= 0:
            cross = 0

        phi = cross / math.sqrt(scale)

    delta = p1 - p2

    lower = delta - math.sqrt(max(
        0.0,
        (p1 - l1) ** 2
        + (u2 - p2) ** 2
        - 2 * phi * (p1 - l1) * (u2 - p2)
    ))

    upper = delta + math.sqrt(max(
        0.0,
        (u1 - p1) ** 2
        + (p2 - l2) ** 2
        - 2 * phi * (u1 - p1) * (p2 - l2)
    ))

    return delta, lower, upper


def holm_correction(p_values):
    """
    Apply Holm-Bonferroni correction.

    p_values: dict mapping a name to a p-value (or None).
    Returns a dict mapping names to adjusted p-values.
    """

    valid = [
        (name, p_value)
        for name, p_value in p_values.items()
        if p_value is not None
    ]

    valid.sort(key=lambda item: item[1])

    adjusted = {}
    number_of_tests = len(valid)
    previous_adjusted = 0.0

    for index, (name, p_value) in enumerate(valid):
        multiplier = number_of_tests - index
        corrected = min(1.0, p_value * multiplier)

        corrected = max(previous_adjusted, corrected)
        previous_adjusted = corrected

        adjusted[name] = corrected

    return adjusted


# ---------------------------------------------------------
# Paired comparison: workflow vs one baseline agent
# ---------------------------------------------------------

def mcnemar_comparison(
    records,
    baseline_key,
    workflow_key,
    expected_class,
    confidence=0.95
):
    """
    Compare workflow errors against baseline errors on paired examples.

    An improvement means:
        Baseline made an error, workflow did not.

    A regression means:
        Baseline did not make an error, workflow did.

    expected_class=True:
        Measures FNR improvement (correct implementations only).

    expected_class=False:
        Measures FPR improvement (buggy implementations only).

    Records of the right class whose baseline or workflow verdict is
    missing / not a boolean are NOT silently dropped: they are counted
    in "excluded" and shown in the report.
    """

    improvements = 0
    regressions = 0
    both_errors = 0
    neither_error = 0

    paired = 0
    excluded = 0

    baseline_errors = 0
    workflow_errors = 0

    for record in records:
        expected = record.get("expected_verdict")

        if expected is not expected_class:
            continue

        baseline = record.get(baseline_key)
        workflow = record.get(workflow_key)

        if not is_bool(baseline) or not is_bool(workflow):
            excluded += 1
            continue

        paired += 1

        baseline_error = baseline != expected
        workflow_error = workflow != expected

        baseline_errors += int(baseline_error)
        workflow_errors += int(workflow_error)

        if baseline_error and not workflow_error:
            improvements += 1

        elif not baseline_error and workflow_error:
            regressions += 1

        elif baseline_error and workflow_error:
            both_errors += 1

        else:
            neither_error += 1

    discordant = improvements + regressions

    p_exact = exact_binomial_test_greater(improvements, discordant)
    p_mid = mid_p_binomial_test_greater(improvements, discordant)

    # Smallest one-sided p-values these tests could ever produce,
    # reached when every discordant pair is an improvement.
    min_possible_p = 0.5 ** discordant if discordant > 0 else None
    min_possible_mid_p = (
        0.5 ** (discordant + 1) if discordant > 0 else None
    )

    interval = (
        newcombe_paired_difference(
            both_errors,
            improvements,
            regressions,
            neither_error,
            confidence
        )
        if paired > 0
        else None
    )

    if interval is None:
        reduction = ci_lower = ci_upper = None
    else:
        reduction, ci_lower, ci_upper = interval

    return {
        "paired": paired,
        "excluded": excluded,
        "baseline_errors": baseline_errors,
        "workflow_errors": workflow_errors,
        "baseline_error_rate": percentage(baseline_errors, paired),
        "workflow_error_rate": percentage(workflow_errors, paired),
        "improvements": improvements,
        "regressions": regressions,
        "both_errors": both_errors,
        "neither_error": neither_error,
        "discordant": discordant,
        "p_value": p_exact,
        "mid_p_value": p_mid,
        "min_possible_p": min_possible_p,
        "min_possible_mid_p": min_possible_mid_p,
        "reduction": reduction,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "posterior_probability": (
            posterior_probability_improvement(improvements, regressions)
            if paired > 0
            else None
        )
    }


# ---------------------------------------------------------
# Hypothesis testing
# ---------------------------------------------------------

def run_statistical_analysis(
    records,
    alpha=0.05,
    primary_test="exact",
    confidence=0.95
):
    """
    Test the two hypotheses.

    H1: the workflow reduces FNR versus BOTH single agents.
    H2: the workflow reduces FPR versus BOTH single agents.

    For each baseline the workflow is compared with a paired one-sided
    McNemar test (exact and mid-p versions). Because each hypothesis
    requires the workflow to beat both agents, the hypothesis-level
    p-value is the LARGER of the two comparison p-values
    (intersection-union test, which needs no correction within a
    hypothesis). Holm's correction is then applied across the two
    hypotheses only.

    primary_test:
        "exact"  -> decisions use the exact McNemar p-values (conservative)
        "mid_p"  -> decisions use the mid-p McNemar p-values (more powerful)
    """

    if primary_test not in ("exact", "mid_p"):
        raise ValueError("primary_test must be 'exact' or 'mid_p'.")

    p_key = "p_value" if primary_test == "exact" else "mid_p_value"
    min_key = (
        "min_possible_p" if primary_test == "exact"
        else "min_possible_mid_p"
    )

    comparisons = {}

    for _, _, versus_defense, versus_prosecution in HYPOTHESES:
        expected_class = versus_defense.startswith("FNR")

        comparisons[versus_defense] = mcnemar_comparison(
            records,
            baseline_key="defense_verdict",
            workflow_key="final_verdict",
            expected_class=expected_class,
            confidence=confidence
        )

        comparisons[versus_prosecution] = mcnemar_comparison(
            records,
            baseline_key="prosecution_verdict",
            workflow_key="final_verdict",
            expected_class=expected_class,
            confidence=confidence
        )

    for result in comparisons.values():
        result["observed_improvement"] = (
            result["workflow_errors"] < result["baseline_errors"]
        )

        # Even a perfect result (all discordant pairs are improvements)
        # could not reach significance at this alpha.
        result["underpowered"] = (
            result[min_key] is None or result[min_key] >= alpha
        )

    def intersection_union_p(first, second, key):
        p_first = comparisons[first][key]
        p_second = comparisons[second][key]

        if p_first is None or p_second is None:
            return None

        return max(p_first, p_second)

    hypotheses = {}

    for title, statement, first, second in HYPOTHESES:
        hypotheses[title] = {
            "statement": statement,
            "comparisons": [first, second],
            "iu_p_exact": intersection_union_p(first, second, "p_value"),
            "iu_p_mid": intersection_union_p(first, second, "mid_p_value")
        }

    # Holm correction across the two hypotheses only.
    adjusted_exact = holm_correction(
        {t: h["iu_p_exact"] for t, h in hypotheses.items()}
    )

    adjusted_mid = holm_correction(
        {t: h["iu_p_mid"] for t, h in hypotheses.items()}
    )

    for title, hypothesis in hypotheses.items():
        first, second = hypothesis["comparisons"]
        a = comparisons[first]
        b = comparisons[second]

        hypothesis["adj_p_exact"] = adjusted_exact.get(title)
        hypothesis["adj_p_mid"] = adjusted_mid.get(title)

        primary_adjusted = (
            hypothesis["adj_p_exact"] if primary_test == "exact"
            else hypothesis["adj_p_mid"]
        )

        hypothesis["primary_adjusted_p"] = primary_adjusted

        hypothesis["observed_improvement"] = (
            a["observed_improvement"] and b["observed_improvement"]
        )

        hypothesis["underpowered"] = a["underpowered"] or b["underpowered"]

        posteriors = [
            value for value in (
                a["posterior_probability"],
                b["posterior_probability"]
            )
            if value is not None
        ]

        hypothesis["weakest_posterior"] = (
            min(posteriors) if posteriors else None
        )

        if a["paired"] == 0 or b["paired"] == 0:
            hypothesis["status"] = "INCONCLUSIVE"

        elif (
            primary_adjusted is not None
            and primary_adjusted < alpha
            and hypothesis["observed_improvement"]
        ):
            hypothesis["status"] = "SUPPORTED"

        else:
            hypothesis["status"] = "NOT SUPPORTED"

    return {
        "comparisons": comparisons,
        "hypotheses": hypotheses,
        "alpha": alpha,
        "primary_test": primary_test,
        "confidence": confidence
    }


# ---------------------------------------------------------
# Judge statistics
# ---------------------------------------------------------

def determine_winner(record):
    """
    Work out which agent won a disagreement.

    - Agents disagree: the winner is the agent whose verdict matches the
      final verdict ("defense" or "prosecution").
    - Agents agree (or any of the three verdicts is missing / not a
      boolean): there is no winner, so None is returned.
    """
    defense = record.get("defense_verdict")
    prosecution = record.get("prosecution_verdict")
    final = record.get("final_verdict")

    if not (is_bool(defense) and is_bool(prosecution) and is_bool(final)):
        return None

    if defense == prosecution:
        return None

    return "defense" if final == defense else "prosecution"


def calculate_judge_statistics(records):
    total = len(records)

    judge_needed_count = sum(
        record.get("judge_needed") is True
        for record in records
    )

    judged_records = [
        record for record in records
        if record.get("judge_needed") is True
    ]

    # Cases where the two agents disagreed. The workflow can only differ
    # from a baseline on these cases (when the agents agree, the final
    # verdict is that shared verdict), so this bounds how many discordant
    # pairs the statistical tests can ever see.
    disagreements = sum(
        1 for record in records
        if is_bool(record.get("defense_verdict"))
        and is_bool(record.get("prosecution_verdict"))
        and record["defense_verdict"] != record["prosecution_verdict"]
    )

    # Winners come from the verdicts, not from a stored "winner" field.
    # Records without a winner (agents agreed) are not counted at all.
    winner_counts = {
        "Defense": 0,
        "Prosecution": 0
    }

    for record in records:
        winner = determine_winner(record)

        if winner == "defense":
            winner_counts["Defense"] += 1
        elif winner == "prosecution":
            winner_counts["Prosecution"] += 1

    decided = sum(winner_counts.values())

    winner_rates = {
        name: percentage(count, decided)
        for name, count in winner_counts.items()
    }

    return {
        "total": total,
        "judge_needed": judge_needed_count,
        "judge_rate": percentage(judge_needed_count, total),
        "disagreements": disagreements,
        "disagreement_rate": percentage(disagreements, total),
        "winner_counts": winner_counts,
        "winner_rates": winner_rates,
        "decided": decided,
        "judged_records": len(judged_records)
    }


# ---------------------------------------------------------
# Run information and runtimes
# ---------------------------------------------------------

def collect_run_info(results_path, summary):
    """
    Work out when the run happened.

    Preferred source: started_at / finished_at stored in summary.json.
    Fallbacks (for older runs): the timestamped output folder name,
    then the results file's modification time.
    """

    started = parse_iso(summary.get("started_at")) if summary else None
    finished = parse_iso(summary.get("finished_at")) if summary else None

    if started is not None:
        return {
            "started": started,
            "finished": finished,
            "source": "recorded in summary.json"
        }

    try:
        started = datetime.strptime(
            results_path.parent.name,
            "%Y-%m-%d_%H-%M-%S_%f"
        )

        return {
            "started": started,
            "finished": None,
            "source": "inferred from the output folder name"
        }

    except ValueError:
        pass

    modified = datetime.fromtimestamp(results_path.stat().st_mtime)

    return {
        "started": None,
        "finished": modified,
        "source": "inferred from the results file's last-modified time"
    }


def runtime_statistics(values):
    if not values:
        return None

    ordered = sorted(values)
    n = len(ordered)

    p95_index = max(0, math.ceil(0.95 * n) - 1)

    return {
        "n": n,
        "mean": sum(ordered) / n,
        "median": median(ordered),
        "p95": ordered[p95_index],
        "max": ordered[-1],
        "total": sum(ordered)
    }


def build_runtime_table(records):
    groups = [
        ("All recorded evaluations", lambda r: True),
        ("Judge not needed", lambda r: r.get("judge_needed") is False),
        ("Judge needed", lambda r: r.get("judge_needed") is True),
        ("Correct implementations", lambda r: r.get("expected_verdict") is True),
        ("Buggy implementations", lambda r: r.get("expected_verdict") is False),
    ]

    rows = []

    for label, predicate in groups:
        values = [
            record["runtime_seconds"]
            for record in records
            if is_number(record.get("runtime_seconds")) and predicate(record)
        ]

        stats = runtime_statistics(values)

        if stats is None:
            continue

        rows.append(f"""
            <tr>
                <td>{safe_html(label)}</td>
                <td>{stats["n"]}</td>
                <td>{format_duration(stats["mean"])}</td>
                <td>{format_duration(stats["median"])}</td>
                <td>{format_duration(stats["p95"])}</td>
                <td>{format_duration(stats["max"])}</td>
                <td>{format_duration(stats["total"])}</td>
            </tr>
        """)

    return "\n".join(rows)


def build_run_info_section(run_info, summary, records):
    summary = summary or {}

    total_runtime = summary.get("total_runtime_seconds")
    average_runtime = summary.get("average_runtime_seconds")
    cumulative = summary.get("cumulative_evaluation_runtime_seconds")

    parallelism = (
        cumulative / total_runtime
        if is_number(cumulative) and is_number(total_runtime)
        and total_runtime > 0
        else None
    )

    # Retry overhead from the per-line runtimes.
    retried = [
        record for record in records
        if is_number(record.get("attempts")) and record["attempts"] > 1
    ]

    retry_overhead = sum(
        record["runtime_seconds"] - record["successful_attempt_runtime_seconds"]
        for record in records
        if is_number(record.get("runtime_seconds"))
        and is_number(record.get("successful_attempt_runtime_seconds"))
    )

    cards = [
        ("Ran on", format_datetime(run_info["started"]
                                   or run_info["finished"])),
    ]

    if run_info["started"] is not None and run_info["finished"] is not None:
        cards.append(("Finished", format_datetime(run_info["finished"])))

    cards.extend([
        ("Total runtime (wall-clock)", format_duration(total_runtime)),
        ("Average runtime per evaluation", format_duration(average_runtime)),
        (
            "Summed evaluation time",
            format_duration(cumulative)
        ),
    ])

    if parallelism is not None:
        cards.append(("Effective parallelism", f"{parallelism:.1f}x"))

    if summary.get("max_workers") is not None:
        cards.append(("Worker threads", summary["max_workers"]))

    cards.append((
        "Evaluations needing retries",
        f"{len(retried)} of {len(records)}"
    ))

    cards.append((
        "Time lost to retries and backoff",
        format_duration(retry_overhead)
    ))

    if summary.get("skipped_evaluations") is not None:
        cards.append((
            "Skipped (failed) evaluations",
            summary["skipped_evaluations"]
        ))

    cards_html = "\n".join(
        f"""
            <div class="summary-card{' wide' if label in ('Ran on', 'Finished') else ''}">
                <span>{safe_html(label)}</span>
                <strong class="small-value">{safe_html(value)}</strong>
            </div>
        """
        for label, value in cards
    )

    runtime_rows = build_runtime_table(records)

    if runtime_rows:
        table_html = f"""
            <h3 style="margin-top: 24px;">Runtime per evaluation</h3>

            <div class="table-wrapper">
                <table class="data-table">
                    <thead>
                        <tr>
                            <th>Group</th>
                            <th>Evaluations</th>
                            <th>Mean</th>
                            <th>Median</th>
                            <th>95th percentile</th>
                            <th>Slowest</th>
                            <th>Total</th>
                        </tr>
                    </thead>

                    <tbody>
                        {runtime_rows}
                    </tbody>
                </table>
            </div>
        """
    else:
        table_html = """
            <p class="notice">
                Per-evaluation runtimes are not available: the results file
                has no runtime_seconds values (it was probably produced by an
                older version of the runner).
            </p>
        """

    return f"""
        <div class="summary-grid">
            {cards_html}
        </div>

        {table_html}

        <p class="footnote">
            Run date {safe_html(run_info["source"])}.
            An evaluation's runtime includes failed attempts and the waits
            between retries. Evaluations run concurrently, so the total
            wall-clock runtime is much shorter than the sum of the individual
            runtimes, and the average per evaluation is not total runtime
            divided by the number of evaluations. Evaluations where the
            judge was needed are expected to take longer, because they run
            an extra agent. Only successful evaluations appear in the table;
            skipped evaluations are counted above.
        </p>
    """


# ---------------------------------------------------------
# HTML sections
# ---------------------------------------------------------

def build_prompt_block(label, text):
    """One collapsible prompt (or a 'not recorded' line when it is empty)."""

    if text is None or not str(text).strip():
        return f"""
            <div class="prompt-block prompt-missing">
                <span>{safe_html(label)}</span> not recorded
            </div>
        """

    text = str(text)

    return f"""
        <details class="prompt-block">
            <summary>
                {safe_html(label)}
                <span class="prompt-size">{len(text):,} characters</span>
            </summary>
            <pre class="prompt-text">{html.escape(text)}</pre>
        </details>
    """


def build_prompt_blocks(role, agent):
    """
    Prompts of one agent, in reading order: system prompt, base prompt,
    then (defense agent) the explain prompt.
    """

    blocks = [
        build_prompt_block("System prompt", agent.get("system_prompt")),
        build_prompt_block("Base prompt", agent.get("base_prompt")),
    ]

    if role == "defense" or "explain_prompt" in agent:
        blocks.append(
            build_prompt_block("Explain prompt", agent.get("explain_prompt"))
        )

    return "\n".join(blocks)


def build_agent_cards(agents):
    cards = []

    for role in ("defense", "prosecution", "judge"):
        agent = agents.get(role)

        if not agent:
            continue

        cards.append(f"""
            <div class="agent-card">
                <h3>{safe_html(agent.get("name", role.title()))}</h3>
                <div class="agent-role">{safe_html(role.title())}</div>

                <p>{safe_html(agent.get("description"))}</p>

                <div class="agent-meta">
                    <span><strong>Provider:</strong>
                        {safe_html(agent.get("provider"))}
                    </span>
                    <span><strong>Model:</strong>
                        {safe_html(agent.get("model"))}
                    </span>
                </div>

                <div class="prompts">
                    {build_prompt_blocks(role, agent)}
                </div>
            </div>
        """)

    return "\n".join(cards)


def build_glance_agents(agents):
    """Compact agent chips (role, name, model) for the top-of-report box."""
    chips = []

    for role in ("defense", "prosecution", "judge"):
        agent = agents.get(role)

        if not agent:
            continue

        name = agent.get("name", role.title())
        model = agent.get("model")

        model_html = (
            f'<span class="chip-model">{safe_html(model)}</span>'
            if model else ""
        )

        chips.append(f"""
            <div class="agent-chip">
                <span class="chip-role">{safe_html(role.title())}</span>
                <strong>{safe_html(name)}</strong>
                {model_html}
            </div>
        """)

    return "\n".join(chips)


def build_confusion_matrix(name, metrics):
    counts = metrics["counts"]

    return f"""
        <div class="matrix-card">
            <h3>{safe_html(name)}</h3>

            <table class="confusion-matrix">
                <thead>
                    <tr>
                        <th></th>
                        <th>Predicted correct</th>
                        <th>Predicted buggy</th>
                    </tr>
                </thead>

                <tbody>
                    <tr>
                        <th>Actual correct</th>
                        <td class="matrix-tp">
                            <span>TP</span>
                            <strong>{counts["TP"]}</strong>
                        </td>
                        <td class="matrix-fn">
                            <span>FN</span>
                            <strong>{counts["FN"]}</strong>
                        </td>
                    </tr>

                    <tr>
                        <th>Actual buggy</th>
                        <td class="matrix-fp">
                            <span>FP</span>
                            <strong>{counts["FP"]}</strong>
                        </td>
                        <td class="matrix-tn">
                            <span>TN</span>
                            <strong>{counts["TN"]}</strong>
                        </td>
                    </tr>
                </tbody>
            </table>

            <p class="matrix-total">
                Evaluated: {metrics["total"]}
                &nbsp;|&nbsp;
                Skipped: {metrics["skipped"]}
            </p>
        </div>
    """


def build_metrics_table(all_metrics):
    rows = []

    metric_names = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("Specificity", "specificity"),
        ("FNR", "fnr"),
        ("FPR", "fpr"),
        ("F1 score", "f1"),
        ("Balanced accuracy", "balanced_accuracy"),
        ("Matthews correlation coefficient", "mcc")
    ]

    for display_name, key in metric_names:
        values = []

        for evaluator in EVALUATORS:
            value = all_metrics[evaluator][key]

            if key == "mcc":
                values.append(format_number(value))
            else:
                values.append(format_percentage(value))

        rows.append(f"""
            <tr>
                <td>{safe_html(display_name)}</td>
                <td>{values[0]}</td>
                <td>{values[1]}</td>
                <td>{values[2]}</td>
            </tr>
        """)

    return "\n".join(rows)


def build_statistical_table(statistics):
    rows = []

    for name, result in statistics["comparisons"].items():
        flag = " &#9888;" if result["underpowered"] else ""

        min_p = (
            result["min_possible_p"]
            if statistics["primary_test"] == "exact"
            else result["min_possible_mid_p"]
        )

        rows.append(f"""
            <tr>
                <td>{safe_html(name)}</td>
                <td>{result["paired"]}</td>
                <td>{result["excluded"]}</td>
                <td>{result["discordant"]}</td>
                <td>{result["improvements"]}</td>
                <td>{result["regressions"]}</td>
                <td>{format_percentage(result["baseline_error_rate"])}</td>
                <td>{format_percentage(result["workflow_error_rate"])}</td>
                <td>{format_ci(
                    result["reduction"],
                    result["ci_lower"],
                    result["ci_upper"]
                )}</td>
                <td>{format_p(result["p_value"])}</td>
                <td>{format_p(result["mid_p_value"])}</td>
                <td>{format_p(min_p)}{flag}</td>
                <td>{format_percentage(result["posterior_probability"])}</td>
            </tr>
        """)

    return "\n".join(rows)


HYPOTHESIS_CSS = {
    "SUPPORTED": "supported",
    "NOT SUPPORTED": "not-supported",
    "INCONCLUSIVE": "inconclusive"
}


def hypothesis_message(hypothesis):
    status = hypothesis["status"]

    if status == "SUPPORTED":
        return (
            "The workflow's lower error rate against both single agents "
            "is statistically significant."
        )

    if status == "INCONCLUSIVE":
        return (
            "There are no usable paired cases for at least one of the "
            "comparisons, so nothing can be concluded."
        )

    if hypothesis["underpowered"]:
        return (
            "Not significant, but at least one comparison has so few "
            "discordant cases that significance was out of reach even in the "
            "best case. This reflects too little data, not evidence that the "
            "workflow does not help."
        )

    return (
        "Not significant. The data do not show a reliable reduction in "
        "errors against both single agents; see the paired comparisons "
        "for which baseline is holding this back."
    )


def build_hypothesis_cards(statistics):
    cards = []

    primary_label = (
        "exact" if statistics["primary_test"] == "exact" else "mid-p"
    )

    for title, hypothesis in statistics["hypotheses"].items():
        css_class = HYPOTHESIS_CSS.get(hypothesis["status"], "inconclusive")

        cards.append(f"""
            <div class="hypothesis-card {css_class}">
                <h3>{safe_html(title)}</h3>
                <p class="hypothesis-statement">
                    {safe_html(hypothesis["statement"])}
                </p>

                <strong class="hypothesis-status">
                    {safe_html(hypothesis["status"])}
                </strong>

                <p class="hypothesis-message">
                    {safe_html(hypothesis_message(hypothesis))}
                </p>

                <div class="hypothesis-numbers">
                    <span>Decision p-value ({primary_label}, Holm-adjusted):
                        <strong>{format_p(hypothesis["primary_adjusted_p"])}</strong>
                    </span>
                    <span>Probability the workflow is truly better than
                        the weaker-evidence baseline:
                        <strong>{format_percentage(hypothesis["weakest_posterior"])}</strong>
                    </span>
                </div>
            </div>
        """)

    return "\n".join(cards)


def build_hypothesis_table(statistics):
    rows = []

    for title, hypothesis in statistics["hypotheses"].items():
        rows.append(f"""
            <tr>
                <td>{safe_html(title)}</td>
                <td>{format_p(hypothesis["iu_p_exact"])}</td>
                <td>{format_p(hypothesis["adj_p_exact"])}</td>
                <td>{format_p(hypothesis["iu_p_mid"])}</td>
                <td>{format_p(hypothesis["adj_p_mid"])}</td>
                <td>{format_percentage(hypothesis["weakest_posterior"])}</td>
                <td><strong>{safe_html(hypothesis["status"])}</strong></td>
            </tr>
        """)

    return "\n".join(rows)


def build_test_explanations(alpha, primary_test, confidence):
    """
    Plain-language explanations of every statistic in the report.

    Each entry: (title, what it is, what it tells you, what it does NOT tell you)
    """

    primary_label = (
        "exact McNemar test" if primary_test == "exact"
        else "mid-p McNemar test"
    )

    confidence_text = f"{confidence:.0%}"

    entries = [
        (
            "The idea: comparing on the same cases",
            "Each hypothesis compares the workflow with a single agent on "
            "the very same code samples. A sample only gives evidence when "
            "exactly one of the two is wrong: that is an improvement if the "
            "agent is wrong and the workflow is right, and a regression "
            "the other way round. Samples where both are right or both are "
            "wrong are ties. Samples that give evidence are called "
            "discordant cases.",
            "How many cases can actually separate the workflow from an "
            "agent. Because the workflow just repeats the shared answer "
            "when Defense and Prosecution agree, it can only differ from "
            "either of them on cases where they disagree. If the agents "
            "agree most of the time, there are very few discordant cases.",
            "It does not mean the tied cases were ignored: they count in "
            "'Paired cases' and in the error rates. They just cannot "
            "show which system is better."
        ),
        (
            "Exact McNemar test (one-sided)",
            "Looks only at discordant cases. If the workflow were no better "
            "than the agent, improvements and regressions would be equally "
            "likely, like a fair coin. The p-value is the chance of seeing "
            "at least as many improvements as observed, from luck alone. "
            "'Exact' means it is computed directly from the coin-flip "
            "distribution, so it is valid for any number of cases, however "
            "small.",
            f"A p-value below {alpha} means luck alone is an unlikely "
            "explanation for the improvements seen.",
            "The p-value is not the probability that the workflow is "
            "better. A large p-value does not show that there is no "
            "improvement: with only a few discordant cases, even a truly "
            "better workflow will usually produce a large p-value. It also "
            "says nothing about how big the improvement is."
        ),
        (
            "Mid-p McNemar test",
            "A variant of the exact test that counts only half of the "
            "probability of the exact result observed. This corrects the "
            "exact test's tendency to be overly cautious when there are "
            "few discordant cases.",
            "A more sensitive reading of the same data. When discordant "
            "cases are few, it is often the more appropriate p-value.",
            "It is not guaranteed to keep the false-alarm rate at or below "
            f"{alpha} in every small-sample situation: it can be slightly "
            "liberal. If the exact and mid-p results disagree, treat the "
            "finding as borderline. The decisions in this report use the "
            f"{primary_label}."
        ),
        (
            "Why both agents are tested together (intersection-union)",
            "Each hypothesis claims the workflow beats both Defense and "
            "Prosecution. To claim that, the workflow has to win both "
            "comparisons, so the hypothesis p-value is the larger (worse) "
            "of the two comparison p-values. A strong result against one "
            "agent cannot make up for a weak result against the other, and "
            "no extra correction is needed within a hypothesis.",
            "Whether the workflow reliably beat both single agents.",
            "A non-significant hypothesis is often caused by just one of "
            "the two comparisons. Check the paired comparisons table to see "
            "which. It also does not say the workflow beats the better "
            "agent by a large margin, only that it beats both."
        ),
        (
            "Holm correction (across H1 and H2)",
            "The report tests two hypotheses. Testing more than one "
            "increases the chance that at least one looks significant by "
            "luck. Holm's method adjusts the hypothesis p-values so that "
            "the chance of any false alarm across both stays at or below "
            f"{alpha}. The 'Holm-adjusted' columns are what the decision "
            "uses.",
            "Whether a hypothesis is still significant after accounting "
            "for the fact that two were tested.",
            "It makes the bar higher but does not change the data. It is "
            "not applied within a hypothesis, where the intersection-union "
            "approach already handles the two baselines."
        ),
        (
            "Error-rate reduction and its confidence interval",
            "Reduction = the agent's error rate minus the workflow's error "
            "rate, in percentage points (pp). A positive number means the "
            "workflow makes fewer mistakes. The bracketed range is a "
            f"{confidence_text} confidence interval (Newcombe's method for "
            "paired proportions): the range of reductions that are "
            "reasonably consistent with the data.",
            "How large the improvement is and how uncertain that estimate "
            "is. If the interval includes zero, the data are compatible "
            "with no difference, or even a small deterioration.",
            "A wide interval does not mean something went wrong; it means "
            "there is little data. The ends of the interval are not "
            "best-case and worst-case guarantees. The interval is "
            "two-sided, so it is a little stricter than the one-sided "
            "tests."
        ),
        (
            "Probability that the workflow is better (Bayesian)",
            "Starts from a neutral assumption that improvements and "
            "regressions are equally plausible, then updates it with the "
            "observed counts. The result is the probability that, on cases "
            "where the two systems differ, the workflow really is more "
            "often right than the single agent. For example, 69% means "
            "about a 7-in-10 chance that the workflow is better.",
            "A direct and intuitive degree of belief that works at any "
            "sample size, including very small ones.",
            "It is not a significance test and ignores the "
            f"{alpha} threshold. With few discordant cases it depends "
            "heavily on the neutral starting assumption (with no "
            "discordant cases it is always 50%). A probability such as "
            "90% is encouraging but is weaker evidence than a "
            "significant test result."
        ),
        (
            "Minimum possible p-value and the warning marker",
            "The smallest p-value that could be obtained with the number "
            "of discordant cases available, which happens if every "
            "discordant case is an improvement.",
            f"If this value is not below {alpha} (marked with a warning "
            "sign), no outcome could have been statistically significant. "
            "The experiment was too small for that comparison.",
            "It does not say the workflow is not better. It says the "
            "experiment cannot show it either way. The fix is more test "
            "cases."
        ),
        (
            "Decision labels",
            "SUPPORTED: the Holm-adjusted hypothesis p-value is below "
            f"{alpha} and the workflow has fewer errors than both agents. "
            "NOT SUPPORTED: that bar was not reached. INCONCLUSIVE: there "
            "were no usable cases.",
            "Whether the data meet the pre-set standard of evidence.",
            "NOT SUPPORTED is not the same as 'shown to be false', and "
            "SUPPORTED is not the same as 'large effect'. Results only "
            "apply to this dataset, these models and these prompts."
        ),
    ]

    cards = []

    for title, what, tells, not_tells in entries:
        cards.append(f"""
            <div class="explain-card">
                <h3>{safe_html(title)}</h3>
                <p><strong>What it is.</strong> {safe_html(what)}</p>
                <p class="tells"><strong>What it tells you.</strong>
                    {safe_html(tells)}</p>
                <p class="not-tells"><strong>What it does not tell you.</strong>
                    {safe_html(not_tells)}</p>
            </div>
        """)

    return "\n".join(cards)


# ---------------------------------------------------------
# Main report generation
# ---------------------------------------------------------

def build_report(
    results_file: str,
    specs_file: str,
    output_file: str | None = None,
    alpha: float = 0.05,
    summary_file: str | None = None,
    primary_test: str = "exact",
    confidence: float = 0.95
):
    """
    Generate an HTML report from results.jsonl, specs.json and
    (optionally) summary.json.

    No Flow or Agent objects are required.

    summary_file:
        Defaults to summary.json beside results.jsonl, when it exists.
        It provides the run date and total / average runtimes.

    primary_test:
        "exact" (default, conservative) or "mid_p" (more powerful).
    """

    results_path = Path(results_file)
    specs_path = Path(specs_file)

    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    if not specs_path.exists():
        raise FileNotFoundError(f"Specs file not found: {specs_path}")

    records = load_jsonl(results_path)
    specs = load_json(specs_path)

    if not records:
        raise ValueError("The results file contains no evaluation records.")

    # Run summary (run date and runtimes)
    if summary_file is None:
        candidate = results_path.parent / "summary.json"
        summary_path = candidate if candidate.exists() else None
    else:
        summary_path = Path(summary_file)

        if not summary_path.exists():
            print(f"Summary file not found, ignoring: {summary_path}")
            summary_path = None

    summary = load_json(summary_path) if summary_path else {}

    run_info = collect_run_info(results_path, summary)

    # Flow metadata
    flow_specs = specs.get("flow", {})

    flow_name = flow_specs.get("name", "Unnamed workflow")
    flow_description = flow_specs.get(
        "description",
        "No description provided."
    )

    # Agent metadata
    agents = specs.get("agents", {})

    # Workflow graph
    workflow_graph = specs.get("workflow_graph")

    if workflow_graph and not isinstance(workflow_graph, str):
        workflow_graph = str(workflow_graph)

    if workflow_graph:
        # Escape for HTML text content. Mermaid reads the decoded text.
        graph_html = f"""
            <div class="mermaid">
                {html.escape(workflow_graph)}
            </div>
        """
    else:
        graph_html = """
            <p class="notice">
                Workflow graph is unavailable.
                Check the workflow_graph field in specs.json.
            </p>
        """

    # Classification metrics
    all_metrics = {
        "Defense": calculate_metrics(records, "defense_verdict"),
        "Prosecution": calculate_metrics(records, "prosecution_verdict"),
        "Workflow": calculate_metrics(records, "final_verdict")
    }

    # Statistical tests
    statistics = run_statistical_analysis(
        records,
        alpha=alpha,
        primary_test=primary_test,
        confidence=confidence
    )

    # Judge statistics
    judge_stats = calculate_judge_statistics(records)

    # Confusion matrices
    confusion_html = "\n".join([
        build_confusion_matrix(name, all_metrics[name])
        for name in EVALUATORS
    ])

    # Tables and cards
    metrics_table_html = build_metrics_table(all_metrics)
    statistical_table_html = build_statistical_table(statistics)
    hypothesis_html = build_hypothesis_cards(statistics)
    hypothesis_table_html = build_hypothesis_table(statistics)
    explanations_html = build_test_explanations(
        alpha,
        primary_test,
        confidence
    )
    agent_cards_html = build_agent_cards(agents)
    glance_agents_html = build_glance_agents(agents)
    run_info_html = build_run_info_section(run_info, summary, records)

    primary_label = (
        "exact McNemar" if primary_test == "exact" else "mid-p McNemar"
    )

    confidence_text = f"{confidence:.0%}"

    # Dataset metadata
    dataset_name = specs.get("dataset", "Not specified")
    test_case_pairs = specs.get("test_case_pairs", "Not specified")
    total_evaluations = specs.get("total_evaluations", len(records))

    # Header run line
    ran_on = format_datetime(run_info["started"] or run_info["finished"])
    total_runtime_text = format_duration(summary.get("total_runtime_seconds"))
    generated_on = format_datetime(datetime.now().astimezone())

    glance_items = [
        ("Ran on", ran_on),
        ("Total runtime", total_runtime_text),
        ("Dataset", safe_html(dataset_name)),
        ("Test-case pairs", safe_html(test_case_pairs)),
        (
            "Evaluations recorded",
            f"{len(records)} of {safe_html(total_evaluations)}"
        ),
    ]

    glance_items_html = "\n".join(
        f"""
            <div class="glance-item">
                <span>{safe_html(label)}</span>
                <strong>{value}</strong>
            </div>
        """
        for label, value in glance_items
    )

    # -----------------------------------------------------
    # Chart data: one chart PER METRIC, comparing the agents
    # -----------------------------------------------------

    # (key, label, lower_is_better, format)
    metric_specs = [
        ("fnr", "False Negative Rate (FNR)", True, "percent"),
        ("fpr", "False Positive Rate (FPR)", True, "percent"),
        ("accuracy", "Accuracy", False, "percent"),
        ("precision", "Precision", False, "percent"),
        ("recall", "Recall", False, "percent"),
        ("specificity", "Specificity", False, "percent"),
        ("f1", "F1 score", False, "percent"),
        ("balanced_accuracy", "Balanced accuracy", False, "percent"),
        ("mcc", "Matthews correlation coefficient", False, "number"),
    ]

    chart_data = {
        "labels": list(EVALUATORS),

        "metrics": [
            {
                "key": key,
                "label": label,
                "lowerIsBetter": lower_is_better,
                "format": fmt,
                "values": [
                    all_metrics[name][key]
                    for name in EVALUATORS
                ]
            }
            for key, label, lower_is_better, fmt in metric_specs
        ],

        "judge_winners": judge_stats["winner_counts"],

        "judge_needed": judge_stats["judge_needed"],
        "judge_not_needed": (
            judge_stats["total"] - judge_stats["judge_needed"]
        )
    }

    chart_json = json_for_script(chart_data)

    # Judge statistics
    judge_rate = format_percentage(judge_stats["judge_rate"])
    disagreement_rate = format_percentage(judge_stats["disagreement_rate"])

    judge_summary_html = f"""
        <div class="summary-grid">
            <div class="summary-card">
                <span>Evaluations</span>
                <strong>{judge_stats["total"]}</strong>
            </div>

            <div class="summary-card">
                <span>Defense and Prosecution disagreed</span>
                <strong>{judge_stats["disagreements"]}
                    ({disagreement_rate})</strong>
            </div>

            <div class="summary-card">
                <span>Judge required</span>
                <strong>{judge_stats["judge_needed"]}</strong>
            </div>

            <div class="summary-card">
                <span>Judge invocation rate</span>
                <strong>{judge_rate}</strong>
            </div>
        </div>

        <div class="summary-grid">
            <div class="summary-card">
                <span>Defense wins</span>
                <strong>{judge_stats["winner_counts"]["Defense"]}
                    ({format_percentage(judge_stats["winner_rates"]["Defense"])})</strong>
            </div>

            <div class="summary-card">
                <span>Prosecution wins</span>
                <strong>{judge_stats["winner_counts"]["Prosecution"]}
                    ({format_percentage(judge_stats["winner_rates"]["Prosecution"])})</strong>
            </div>
        </div>
    """

    # HTML document
    report_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">

    <title>{safe_html(flow_name)} - Evaluation Report</title>

    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <script type="module">
        import mermaid from
            'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';

        mermaid.initialize({{
            startOnLoad: false,
            theme: 'default',
            securityLevel: 'strict'
        }});

        window.addEventListener('DOMContentLoaded', async () => {{
            try {{
                await mermaid.run({{
                    querySelector: '.mermaid'
                }});
            }} catch (error) {{
                console.error('Mermaid rendering failed:', error);
                const container = document.querySelector('.mermaid');
                if (container) {{
                    container.textContent =
                        'Unable to render workflow graph. Check the Mermaid source.';
                }}
            }}
        }});
    </script>

    <style>
        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            padding: 32px;
            background: #f4f6f9;
            color: #202938;
            font-family: Arial, Helvetica, sans-serif;
        }}

        .container {{
            max-width: 1400px;
            margin: auto;
        }}

        h1 {{
            margin-bottom: 8px;
            font-size: 32px;
        }}

        h2 {{
            margin-top: 0;
            margin-bottom: 22px;
            font-size: 22px;
        }}

        h3 {{
            margin-top: 0;
        }}

        .flow-header {{
            padding: 30px;
            background: white;
            border-radius: 12px;
            margin-bottom: 24px;
        }}

        .flow-header p {{
            color: #586579;
            line-height: 1.6;
            margin-bottom: 0;
        }}

        .eyebrow {{
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 12px;
            color: #64748b;
            margin-bottom: 6px;
        }}

        .chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 16px;
        }}

        .agent-chip {{
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 170px;
            padding: 10px 14px;
            background: #f8fafc;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .chip-role {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748b;
        }}

        .chip-model {{
            font-size: 12px;
            color: #64748b;
        }}

        .glance-grid {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px 36px;
            margin-top: 20px;
            padding-top: 18px;
            border-top: 1px solid #e2e8f0;
        }}

        .glance-item span {{
            display: block;
            font-size: 12px;
            color: #64748b;
            margin-bottom: 2px;
        }}

        .glance-item strong {{
            font-size: 14px;
        }}

        .flow-title {{
            margin-bottom: 6px;
        }}

        .flow-description {{
            color: #586579;
            line-height: 1.6;
            margin-top: 0;
        }}

        .section {{
            padding: 26px;
            background: white;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        }}

        .agent-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
            gap: 18px;
        }}

        .agent-card {{
            min-width: 0;
            padding: 20px;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .agent-card p {{
            line-height: 1.5;
            color: #586579;
        }}

        .agent-role {{
            color: #64748b;
            font-size: 13px;
            margin-top: -10px;
            margin-bottom: 12px;
        }}

        .agent-meta {{
            display: flex;
            flex-direction: column;
            gap: 8px;
            font-size: 13px;
            color: #475569;
        }}

        .prompts {{
            margin-top: 16px;
            padding-top: 14px;
            border-top: 1px solid #e2e8f0;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }}

        .prompt-block {{
            border: 1px solid #e1e7ef;
            border-radius: 8px;
            background: #f8fafc;
            font-size: 13px;
        }}

        .prompt-block summary {{
            cursor: pointer;
            padding: 9px 12px;
            font-weight: bold;
            color: #334155;
        }}

        .prompt-size {{
            margin-left: 8px;
            font-weight: normal;
            font-size: 12px;
            color: #64748b;
        }}

        .prompt-text {{
            margin: 0;
            padding: 12px;
            max-height: 360px;
            overflow: auto;
            white-space: pre-wrap;
            word-break: break-word;
            border-top: 1px solid #e1e7ef;
            background: white;
            font-family: Consolas, Menlo, monospace;
            font-size: 12px;
            line-height: 1.55;
            color: #1e293b;
        }}

        .prompt-missing {{
            padding: 9px 12px;
            color: #64748b;
        }}

        .prompt-missing span {{
            font-weight: bold;
            color: #334155;
        }}

        .graph-container {{
            overflow-x: auto;
            padding: 15px;
            text-align: center;
        }}

        .mermaid {{
            min-width: 500px;
        }}

        .notice {{
            color: #64748b;
            padding: 15px;
            background: #f8fafc;
            border-radius: 8px;
        }}

        .chart-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 24px;
        }}

        .chart-card {{
            min-width: 0;
            padding: 18px;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .chart-card h3 {{
            margin-bottom: 4px;
            font-size: 16px;
        }}

        .chart-card canvas {{
            max-height: 280px;
        }}

        .chart-sub {{
            display: block;
            color: #64748b;
            font-size: 12px;
            margin-bottom: 12px;
        }}

        .chart-sub strong {{
            color: #202938;
        }}

        .legend {{
            display: flex;
            flex-wrap: wrap;
            gap: 18px;
            margin-bottom: 18px;
            font-size: 13px;
            color: #475569;
        }}

        .legend-item {{
            display: flex;
            align-items: center;
            gap: 6px;
        }}

        .legend-swatch {{
            width: 14px;
            height: 14px;
            border-radius: 3px;
        }}

        .matrix-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 18px;
        }}

        .matrix-card {{
            padding: 18px;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .confusion-matrix {{
            width: 100%;
            border-collapse: collapse;
            text-align: center;
        }}

        .confusion-matrix th,
        .confusion-matrix td {{
            border: 1px solid #dbe2ea;
            padding: 12px 8px;
            font-size: 13px;
        }}

        .confusion-matrix th {{
            background: #f8fafc;
        }}

        .confusion-matrix td {{
            min-width: 70px;
        }}

        .confusion-matrix td span,
        .confusion-matrix td strong {{
            display: block;
        }}

        .confusion-matrix td span {{
            font-size: 11px;
            margin-bottom: 5px;
            color: #475569;
        }}

        .confusion-matrix td strong {{
            font-size: 22px;
        }}

        .matrix-tp {{
            background: #dcfce7;
        }}

        .matrix-tn {{
            background: #dbeafe;
        }}

        .matrix-fp {{
            background: #fee2e2;
        }}

        .matrix-fn {{
            background: #ffedd5;
        }}

        .matrix-total {{
            color: #64748b;
            font-size: 12px;
            margin-bottom: 0;
        }}

        table.data-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}

        .data-table th,
        .data-table td {{
            text-align: left;
            padding: 12px;
            border-bottom: 1px solid #e2e8f0;
        }}

        .data-table th {{
            background: #f8fafc;
        }}

        .table-wrapper {{
            overflow-x: auto;
        }}

        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px;
            margin-bottom: 18px;
        }}

        .summary-card {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 8px;
            padding: 18px;
            background: #f8fafc;
            border-radius: 10px;
        }}

        .summary-card.wide {{
            grid-column: span 2;
        }}

        .summary-card span {{
            display: block;
            color: #64748b;
            font-size: 13px;
        }}

        .summary-card strong {{
            font-size: 24px;
        }}

        .summary-card strong.small-value {{
            font-size: 16px;
            line-height: 1.4;
        }}

        .hypothesis-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
            gap: 16px;
        }}

        .hypothesis-card {{
            padding: 20px;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .hypothesis-statement {{
            color: #475569;
            font-size: 14px;
            line-height: 1.5;
        }}

        .hypothesis-status {{
            display: inline-block;
            font-size: 14px;
            letter-spacing: 0.04em;
        }}

        .hypothesis-message {{
            font-size: 14px;
            line-height: 1.5;
        }}

        .hypothesis-numbers {{
            display: flex;
            flex-direction: column;
            gap: 6px;
            font-size: 13px;
            color: #475569;
        }}

        .hypothesis-card.supported {{
            background: #ecfdf5;
            border-color: #a7f3d0;
        }}

        .hypothesis-card.not-supported {{
            background: #fff7ed;
            border-color: #fed7aa;
        }}

        .hypothesis-card.inconclusive {{
            background: #f1f5f9;
        }}

        .explain-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
            gap: 18px;
        }}

        .explain-card {{
            padding: 20px;
            border: 1px solid #e1e7ef;
            border-radius: 10px;
        }}

        .explain-card h3 {{
            font-size: 16px;
        }}

        .explain-card p {{
            font-size: 14px;
            line-height: 1.55;
            color: #334155;
            margin: 10px 0;
        }}

        .explain-card p.tells {{
            padding-left: 10px;
            border-left: 3px solid #86efac;
        }}

        .explain-card p.not-tells {{
            padding-left: 10px;
            border-left: 3px solid #fdba74;
        }}

        .callout {{
            padding: 16px 18px;
            background: #f1f5f9;
            border-radius: 10px;
            font-size: 14px;
            line-height: 1.6;
            color: #334155;
            margin-bottom: 20px;
        }}

        .callout ul {{
            margin: 8px 0 0;
            padding-left: 20px;
        }}

        .footnote {{
            color: #64748b;
            font-size: 13px;
            line-height: 1.6;
        }}

        @media (max-width: 600px) {{
            body {{
                padding: 12px;
            }}

            .section {{
                padding: 18px;
            }}

            .summary-card.wide {{
                grid-column: span 1;
            }}

            h1 {{
                font-size: 25px;
            }}
        }}
    </style>
</head>

<body>
<div class="container">

    <header class="flow-header">
        <div class="eyebrow">Run at a glance</div>
        <h1>{safe_html(flow_name)}</h1>

        <div class="chip-row">
            {glance_agents_html}
        </div>

        <div class="glance-grid">
            {glance_items_html}
        </div>
    </header>

    <section class="section">
        <h2>Run Information and Runtime</h2>
        {run_info_html}
    </section>

    <section class="section">
        <h2>Workflow Architecture</h2>

        <h3 class="flow-title">{safe_html(flow_name)}</h3>
        <p class="flow-description">{safe_html(flow_description)}</p>

        <div class="graph-container">
            {graph_html}
        </div>
    </section>

    <section class="section">
        <h2>Agents</h2>
        <div class="agent-grid">
            {agent_cards_html}
        </div>

        <p class="footnote">
            Prompts are shown exactly as recorded in specs.json, in the order
            they are applied: system prompt, then base prompt, then (Defense
            agent only) the explain prompt. Click a prompt to expand it.
        </p>
    </section>

    <section class="section">
        <h2>Agent Comparison by Metric</h2>

        <div class="legend" id="agentLegend"></div>

        <div class="chart-grid" id="metricCharts"></div>

        <p class="footnote">
            Each chart compares the three evaluators on one metric.
            The best evaluator for that metric is shown in full color
            (ties are all highlighted). Lower is better for FNR and FPR;
            higher is better for every other metric.
        </p>
    </section>

    <section class="section">
        <h2>Confusion Matrices</h2>

        <p class="footnote">
            True represents a correct implementation.
            False represents a buggy implementation.
            Rows represent actual classes and columns represent predictions.
        </p>

        <div class="matrix-grid">
            {confusion_html}
        </div>
    </section>

    <section class="section">
        <h2>Detailed Metrics</h2>

        <div class="table-wrapper">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Defense</th>
                        <th>Prosecution</th>
                        <th>Workflow</th>
                    </tr>
                </thead>

                <tbody>
                    {metrics_table_html}
                </tbody>
            </table>
        </div>
    </section>

    <section class="section">
        <h2>Judge Statistics</h2>

        {judge_summary_html}

        <div class="chart-card">
            <h3>Judge Decisions</h3>
            <canvas id="judgeChart"></canvas>
        </div>

        <p class="footnote">
            The winner of a disagreement is the agent whose verdict matches
            the final verdict. When Defense and Prosecution agree there is
            no winner, so those evaluations are left out of the win counts
            and win rates. Win percentages are calculated among the
            {judge_stats["decided"]} evaluations where the agents disagreed.
        </p>
    </section>

    <section class="section">
        <h2>Statistical Analysis</h2>

        <div class="callout">
            <strong>In short.</strong>
            Each hypothesis asks whether the full workflow (Defense and
            Prosecution, plus the judge when they disagree) makes fewer
            mistakes than <em>each</em> single agent. The same code samples
            are given to every system, so results are compared sample by
            sample. Decisions use the {primary_label} test at a significance
            level of {alpha}, with Holm's correction across the two
            hypotheses. With small datasets, read the effect sizes,
            intervals and probabilities alongside the p-values, and see
            "Understanding the Statistics" below for what each number does
            and does not mean.
        </div>

        <div class="hypothesis-grid">
            {hypothesis_html}
        </div>

        <h3 style="margin-top: 28px;">Hypothesis-level tests</h3>

        <div class="table-wrapper">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Hypothesis</th>
                        <th>Exact p (both baselines)</th>
                        <th>Exact p, Holm-adjusted</th>
                        <th>Mid-p (both baselines)</th>
                        <th>Mid-p, Holm-adjusted</th>
                        <th>Probability workflow is better (weakest baseline)</th>
                        <th>Decision</th>
                    </tr>
                </thead>

                <tbody>
                    {hypothesis_table_html}
                </tbody>
            </table>
        </div>

        <p class="footnote">
            "Both baselines" means the larger of the two comparison p-values,
            because the workflow has to beat both agents. The decision uses
            the {primary_label} column.
        </p>

        <h3 style="margin-top: 28px;">Paired comparisons</h3>

        <div class="table-wrapper">
            <table class="data-table">
                <thead>
                    <tr>
                        <th>Comparison</th>
                        <th>Paired cases</th>
                        <th>Excluded (invalid verdict)</th>
                        <th>Discordant cases</th>
                        <th>Improvements</th>
                        <th>Regressions</th>
                        <th>Agent error rate</th>
                        <th>Workflow error rate</th>
                        <th>Reduction [{confidence_text} CI]</th>
                        <th>Exact p</th>
                        <th>Mid-p</th>
                        <th>Min. possible p</th>
                        <th>Probability workflow is better</th>
                    </tr>
                </thead>

                <tbody>
                    {statistical_table_html}
                </tbody>
            </table>
        </div>

        <p class="footnote">
            Improvement: the single agent was wrong and the workflow was
            right. Regression: the agent was right and the workflow was
            wrong. Reduction is the agent's error rate minus the workflow's,
            so positive values favor the workflow. A warning sign next to
            the minimum possible p-value means that, with this many
            discordant cases, no outcome could have reached significance.
            The workflow can only differ from a single agent where Defense
            and Prosecution disagree (see Judge Statistics), so discordant
            cases are naturally few when the agents mostly agree.
        </p>
    </section>

    <section class="section">
        <h2>Understanding the Statistics</h2>

        <div class="callout">
            <strong>Three things to remember.</strong>
            <ul>
                <li>
                    "Not significant" does not mean "no effect". With small
                    datasets it often means the experiment was too small to
                    tell.
                </li>
                <li>
                    "Significant" does not mean "large effect". Look at the
                    reduction and its interval for the size of the effect.
                </li>
                <li>
                    Results describe this dataset, these models and these
                    prompts. They do not automatically carry over to other
                    code, tasks or models.
                </li>
            </ul>
        </div>

        <div class="explain-grid">
            {explanations_html}
        </div>
    </section>

    <footer class="footnote">
        Generated on {safe_html(generated_on)} from results.jsonl, specs.json
        and summary.json. No Flow or Agent objects are required to generate
        this report.
    </footer>

</div>

<script>
    const reportData = {chart_json};

    // One consistent color per evaluator across every chart.
    const AGENT_COLORS = ['#3b82f6', '#f97316', '#10b981'];

    // Legend
    const legend = document.getElementById('agentLegend');

    reportData.labels.forEach((label, index) => {{
        const item = document.createElement('span');
        item.className = 'legend-item';

        const swatch = document.createElement('span');
        swatch.className = 'legend-swatch';
        swatch.style.background = AGENT_COLORS[index];

        item.appendChild(swatch);
        item.appendChild(document.createTextNode(label));
        legend.appendChild(item);
    }});

    function formatValue(value, format) {{
        if (value === null || value === undefined) {{
            return 'N/A';
        }}

        return format === 'percent'
            ? (value * 100).toFixed(1) + '%'
            : value.toFixed(3);
    }}

    // Draws each bar's value above (or below, if negative) the bar.
    function valueLabelPlugin(format) {{
        return {{
            id: 'valueLabels',

            afterDatasetsDraw(chart) {{
                const ctx = chart.ctx;
                const meta = chart.getDatasetMeta(0);
                const values = chart.data.datasets[0].data;

                ctx.save();
                ctx.font = 'bold 12px Arial';
                ctx.textAlign = 'center';
                ctx.fillStyle = '#202938';

                meta.data.forEach((bar, index) => {{
                    const value = values[index];

                    if (value === null) {{
                        ctx.textBaseline = 'bottom';
                        ctx.fillText(
                            'N/A',
                            bar.x,
                            chart.scales.y.getPixelForValue(0) - 4
                        );
                        return;
                    }}

                    const above = value >= 0;
                    ctx.textBaseline = above ? 'bottom' : 'top';

                    ctx.fillText(
                        formatValue(value, format),
                        bar.x,
                        above ? bar.y - 4 : bar.y + 4
                    );
                }});

                ctx.restore();
            }}
        }};
    }}

    // One chart per metric: x = evaluator, y = metric value.
    const metricContainer = document.getElementById('metricCharts');

    reportData.metrics.forEach(metric => {{
        const values = metric.values;
        const valid = values.filter(v => v !== null);

        // Find the best evaluator(s) for this metric.
        let bestValue = null;

        if (valid.length > 0) {{
            bestValue = metric.lowerIsBetter
                ? Math.min(...valid)
                : Math.max(...valid);
        }}

        const isBest = values.map(
            v => v !== null && Math.abs(v - bestValue) < 1e-12
        );

        const bestNames = reportData.labels.filter((_, i) => isBest[i]);

        // Card
        const card = document.createElement('div');
        card.className = 'chart-card';

        const title = document.createElement('h3');
        title.textContent = metric.label;

        const sub = document.createElement('span');
        sub.className = 'chart-sub';

        const direction = metric.lowerIsBetter
            ? 'lower is better'
            : 'higher is better';

        // Everyone tied (or only one valid value): no meaningful "best".
        const everyoneTied = bestNames.length === reportData.labels.length;

        sub.innerHTML = direction + ' &middot; ' + (
            bestNames.length === 0 || everyoneTied
                ? (everyoneTied ? 'all tied' : 'no data')
                : 'best: <strong>' + bestNames.join(', ') + '</strong>'
        );

        const canvas = document.createElement('canvas');

        card.appendChild(title);
        card.appendChild(sub);
        card.appendChild(canvas);
        metricContainer.appendChild(card);

        // Axis range
        let yMin = 0;
        let yMax = 1;

        if (metric.format === 'number') {{
            yMin = -1;
            yMax = 1;
        }} else if (valid.length > 0) {{
            // Zoom the axis so small error rates stay readable.
            yMax = Math.min(1, Math.max(0.1, Math.max(...valid) * 1.3));
        }}

        new Chart(canvas, {{
            type: 'bar',

            data: {{
                labels: reportData.labels,

                datasets: [{{
                    data: values,

                    // Best bars in full color, the rest faded.
                    backgroundColor: AGENT_COLORS.map(
                        (color, i) => isBest[i] ? color : color + '66'
                    ),

                    borderColor: AGENT_COLORS,
                    borderWidth: isBest.map(best => best ? 3 : 1),
                    borderRadius: 4
                }}]
            }},

            options: {{
                responsive: true,

                // Room above/below the plot for the value labels.
                layout: {{
                    padding: {{ top: 28, bottom: 8 }}
                }},

                plugins: {{
                    legend: {{ display: false }},
                    tooltip: {{
                        callbacks: {{
                            label: context =>
                                formatValue(context.parsed.y, metric.format)
                        }}
                    }}
                }},

                scales: {{
                    y: {{
                        min: yMin,
                        max: yMax,
                        ticks: {{
                            callback: value =>
                                metric.format === 'percent'
                                    ? Math.round(value * 100) + '%'
                                    : value
                        }}
                    }}
                }}
            }},

            plugins: [valueLabelPlugin(metric.format)]
        }});
    }});

    // Judge invocation chart
    new Chart(document.getElementById('judgeChart'), {{
        type: 'doughnut',

        data: {{
            labels: ['Judge required', 'Judge not required'],

            datasets: [{{
                data: [
                    reportData.judge_needed,
                    reportData.judge_not_needed
                ]
            }}]
        }},

        options: {{
            responsive: true
        }}
    }});
</script>

</body>
</html>
"""

    # Determine output path
    if output_file is None:
        output_file = results_path.parent / "report.html"
    else:
        output_file = Path(output_file)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", encoding="utf-8") as file:
        file.write(report_html)

    print(f"Report generated successfully: {output_file}")

    return output_file


# ---------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate an agentic workflow evaluation report."
    )

    parser.add_argument(
        "--results",
        required=True,
        help="Path to results.jsonl"
    )

    parser.add_argument(
        "--specs",
        required=True,
        help="Path to specs.json"
    )

    parser.add_argument(
        "--summary",
        default=None,
        help="Path to summary.json. Defaults to summary.json beside "
             "results.jsonl when it exists."
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output HTML path. Defaults to report.html beside results.jsonl."
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Statistical significance threshold. Default: 0.05"
    )

    parser.add_argument(
        "--primary-test",
        choices=["exact", "mid_p"],
        default="exact",
        help="p-value used for hypothesis decisions: 'exact' (conservative, "
             "default) or 'mid_p' (more powerful at small samples)."
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for intervals. Default: 0.95"
    )

    args = parser.parse_args()

    if not 0 < args.alpha < 1:
        parser.error("--alpha must be between 0 and 1.")

    if not 0 < args.confidence < 1:
        parser.error("--confidence must be between 0 and 1.")

    build_report(
        results_file=args.results,
        specs_file=args.specs,
        output_file=args.output,
        alpha=args.alpha,
        summary_file=args.summary,
        primary_test=args.primary_test,
        confidence=args.confidence
    )
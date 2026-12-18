"""Analysis of Experiment II (protocol.md). Writes, in the results folder:
    report.html  every analysis, with interactive charts (self-contained)
    README.md    the core summary, linking to report.html

Positive class: correct code (expected verdict YES).
    TP: correct code accepted    FN: correct code rejected
    TN: buggy code rejected      FP: buggy code accepted
Systems: the defense agent and the prosecution agent (agents A and B of the protocol),
and the flow (final verdict, the judge deciding when the agents disagree).

Run 1 is the primary evaluation (all tasks complete in run 1). The stability analyses use
the tasks complete in every run, so every run is compared on the same instances.

Run from the project root, after (or during) python Exp-II/main.py:
    python Exp-II/analysis.py [results_dir]
"""

import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "Exp-I"))  # for Exp-I's charts module (appended: Exp-II's own modules come first)

from utils import load_module  # noqa: E402

A = load_module("exp1_analysis", ROOT / "Exp-I" / "analysis.py")  # shared statistics, formatting, HTML rendering
charts = A.charts

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

RESULTS_DIR = HERE / "results"
ALPHA = 0.05
SYSTEMS = {"Defense": "defense", "Prosecution": "prosecution", "Flow": "flow"}
SYSTEM_COLORS = {"Defense": "#257de0", "Prosecution": "#f47230", "Flow": "#00b894"}  # categorical slots 1-3
SUBSETS = (("Overall", None), ("Correct code", True), ("Buggy code", False))

pct, signed_pct, pval, p_is, holm, markdown_table, classification, cochran_q = (
    A.pct, A.signed_pct, A.pval, A.p_is, A.holm, A.markdown_table, A.classification, A.cochran_q)


# ================================================================ loading


def load_runs(results_dir: Path) -> dict[str, dict[int, pd.DataFrame]]:
    """{model: {run: one row per evaluation}} from raw/run_XX/<model>/results.jsonl."""
    runs: dict[str, dict[int, pd.DataFrame]] = {}
    for path in sorted((results_dir / "raw").glob("run_*/*/results.jsonl")):
        run, model = int(path.parent.parent.name.split("_")[1]), path.parent.name
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        df = pd.DataFrame(rows).drop_duplicates("job_id", keep="last")
        df = pd.DataFrame({
            "job_id": df["job_id"],
            "task_id": df["job_id"].str.split("::").str[0],
            "expected": df["expected_verdict"].astype(bool),
            "defense": df["defense_verdict"].astype(bool),
            "prosecution": df["prosecution_verdict"].astype(bool),
            "flow": df["final_verdict"].astype(bool),
            "judge_invoked": df["judge_invoked"].astype(bool),
            "judge": df["judge_verdict"],
        })
        for system in SYSTEMS.values():
            df[f"{system}_correct"] = df[system] == df["expected"]
        df["judge_correct"] = df["judge_invoked"] & (df["judge"] == df["expected"])
        runs.setdefault(model, {})[run] = df.set_index("job_id")
    return runs


def complete_tasks(df: pd.DataFrame) -> set[str]:
    """Tasks whose two evaluations (correct and buggy solution) both have a result."""
    counts = df.groupby("task_id").size()
    return set(counts[counts == 2].index)


def failure_reasons(results_dir: Path, model: str) -> dict[str, set[str]]:
    reasons: dict[str, set[str]] = {}
    for path in (results_dir / "raw").glob(f"run_*/{model}/failed.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                reasons.setdefault(record["job_id"].split("::")[0], set()).add(record.get("reason", "error"))
    return reasons


# ================================================================ statistics


def wilson(k: int, n: int) -> tuple[float, float]:
    return proportion_confint(k, n, alpha=ALPHA, method="wilson") if n else (np.nan, np.nan)


def rate(k: int, n: int) -> dict:
    low, high = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else np.nan, "low": low, "high": high}


def fmt_rate(r: dict) -> str:
    """'0.1234 [0.0800, 0.1800] (12/97)'"""
    if not r["n"]:
        return "– (0/0)"
    return f"{pct(r['rate'])} [{pct(r['low'])}, {pct(r['high'])}] ({r['k']}/{r['n']})"


def subset(df: pd.DataFrame, expected: bool | None) -> pd.DataFrame:
    return df if expected is None else df[df["expected"] == expected]


# ---------------------------------------------------------------- A. classification metrics


def system_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, column in SYSTEMS.items():
        m = classification(df[column], df["expected"])
        rows.append({"System": name, **m, "FNR CI": wilson(m["FN"], m["FN"] + m["TP"]),
                     "FPR CI": wilson(m["FP"], m["FP"] + m["TN"])})
    return pd.DataFrame(rows)


def metrics_table(metrics: pd.DataFrame) -> str:
    return markdown_table(pd.DataFrame({
        "System": metrics["System"], "n": metrics["n"], "TP": metrics["TP"], "FN": metrics["FN"],
        "FP": metrics["FP"], "TN": metrics["TN"],
        "FNR": metrics["FNR"].map(pct), "FNR 95% CI (Wilson)": metrics["FNR CI"].map(lambda c: f"[{pct(c[0])}, {pct(c[1])}]"),
        "FPR": metrics["FPR"].map(pct), "FPR 95% CI (Wilson)": metrics["FPR CI"].map(lambda c: f"[{pct(c[0])}, {pct(c[1])}]"),
        "Accuracy": metrics["Accuracy"].map(pct), "Precision": metrics["Precision"].map(pct),
        "Recall/TPR": metrics["Recall/TPR"].map(pct), "Specificity/TNR": metrics["Specificity/TNR"].map(pct),
        "Balanced accuracy": metrics["Balanced accuracy"].map(pct),
    }))


# ---------------------------------------------------------------- B. primary hypotheses


def primary_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    H1-H4: the flow has a lower FNR (correct-code instances) / FPR (buggy-code instances)
    than each agent. Exact one-sided McNemar: b = agent wrong and flow correct, c = agent
    correct and flow wrong; H1 is b > c. Holm-Bonferroni across the four tests.
    """
    rows = []
    for metric, expected in (("FNR", True), ("FPR", False)):
        d = subset(df, expected)
        flow_ok = d["flow_correct"].to_numpy(bool)
        for agent in ("Defense", "Prosecution"):
            agent_ok = d[f"{SYSTEMS[agent]}_correct"].to_numpy(bool)
            b, c = int((~agent_ok & flow_ok).sum()), int((agent_ok & ~flow_ok).sum())
            p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
            flow_rate, agent_rate = 1 - flow_ok.mean(), 1 - agent_ok.mean()
            rows.append({"Hypothesis": f"Flow has a lower {metric} than the {agent.lower()} agent",
                         "metric": metric, "agent": agent, "n": len(d), "flow": flow_rate, "agent_rate": agent_rate,
                         "delta": flow_rate - agent_rate, "b": b, "c": c, "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"].tolist())
    table["supported"] = table["p (Holm)"] < ALPHA
    return table


def primary_table(t: pd.DataFrame) -> str:
    return markdown_table(pd.DataFrame({
        "Hypothesis": t["Hypothesis"], "n": t["n"],
        "Agent": t["agent_rate"].map(pct), "Flow": t["flow"].map(pct), "Δ (flow − agent)": t["delta"].map(signed_pct),
        "b (agent wrong, flow right)": t["b"], "c (agent right, flow wrong)": t["c"],
        "p (one-sided)": t["p"].map(pval), "p (Holm)": t["p (Holm)"].map(pval),
        "Verdict (α = 0.05)": t["supported"].map({True: "Supported", False: "Not supported"}),
    }))


# ---------------------------------------------------------------- C. disagreement and judge


def judge_metrics(df: pd.DataFrame, expected: bool | None) -> dict:
    d = subset(df, expected)
    disagree = d["defense"] != d["prosecution"]
    eligible = disagree & (d["defense_correct"] != d["prosecution_correct"])
    both_wrong = ~d["defense_correct"] & ~d["prosecution_correct"]
    e, dis = d[eligible], d[disagree]
    correction = rate(int(e["flow_correct"].sum()), len(e))
    test = binomtest(correction["k"], correction["n"], 0.5) if correction["n"] else None
    return {
        "Disagreement rate": rate(int(disagree.sum()), len(d)),
        "Judge invocation rate": rate(int(d["judge_invoked"].sum()), len(d)),
        "Judge adjudication accuracy": rate(int(e["judge_correct"].sum()), len(e)),
        "Judge correction rate": correction,
        "Judge regression rate": rate(int((~e["flow_correct"]).sum()), len(e)),
        "Judge disagreement accuracy": rate(int(dis["flow_correct"].sum()), len(dis)),
        "Joint error rate": rate(int(both_wrong.sum()), len(d)),
        "Flow error rate on disagreements": rate(int((~dis["flow_correct"]).sum()), len(dis)),
        "p": test.pvalue if test else np.nan,
    }


def judge_table(by_subset: dict[str, dict]) -> str:
    names = [k for k in next(iter(by_subset.values())) if k != "p"]
    return markdown_table(pd.DataFrame({"Metric": names, **{s: [fmt_rate(m[k]) for k in names] for s, m in by_subset.items()}}))


def correction_tests(by_subset: dict[str, dict]) -> pd.DataFrame:
    """Exact two-sided binomial test of the correction rate against 0.5, Holm across the tested groups."""
    rows = [{"Group": s, "Eligible": m["Judge correction rate"]["n"], "Corrections": m["Judge correction rate"]["k"],
             "Correction": m["Judge correction rate"], "Regression rate": m["Judge regression rate"]["rate"], "p": m["p"]}
            for s, m in by_subset.items()]
    t = pd.DataFrame(rows)
    tested = t["p"].notna()
    t["p (Holm)"] = np.nan
    if tested.any():
        t.loc[tested, "p (Holm)"] = holm(t.loc[tested, "p"].tolist())
    return t


def correction_table(t: pd.DataFrame, first: str) -> str:
    return markdown_table(pd.DataFrame({
        first: t["Group"], "Eligible disagreements": t["Eligible"],
        "Correction rate [95% CI]": t["Correction"].map(lambda r: f"{pct(r['rate'])} [{pct(r['low'])}, {pct(r['high'])}]"),
        "Regression rate": t["Regression rate"].map(pct),
        "p (binomial vs 0.5)": t["p"].map(pval), "p (Holm)": t["p (Holm)"].map(pval),
        "Verdict (α = 0.05)": [
            "–" if pd.isna(p) else ("Corrects more than it regresses" if c["rate"] > 0.5 else "Regresses more than it corrects")
            if p < ALPHA else "No difference from 0.5" for p, c in zip(t["p (Holm)"], t["Correction"])],
    }))


# ---------------------------------------------------------------- D. stability across runs


def prediction_matrix(runs: dict[int, pd.DataFrame], column: str, jobs: list[str]) -> pd.DataFrame:
    """Instances x runs."""
    return pd.DataFrame({run: df.loc[jobs, column] for run, df in sorted(runs.items())})


def consistency(runs: dict[int, pd.DataFrame], jobs: list[str], expected: pd.Series) -> pd.DataFrame:
    rows = []
    for name, column in SYSTEMS.items():
        m = prediction_matrix(runs, column, jobs).astype(int)
        same = m.nunique(axis=1) == 1
        p_i = m.mean(axis=1)
        row = {"System": name, "n": len(m), "Consistent": int(same.sum()), "Consistency": same.mean(),
               "Flip rate": 1 - same.mean(), "p_i": p_i}
        for label, value in (("correct code", True), ("buggy code", False)):
            part = same[expected.loc[jobs] == value]
            row[f"Consistency ({label})"] = part.mean() if len(part) else np.nan
        row["Always correct"], row["Never correct"] = int((p_i == 1).sum()), int((p_i == 0).sum())
        row["Mixed"] = int(((p_i > 0) & (p_i < 1)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def judge_consistency(runs: dict[int, pd.DataFrame], jobs: list[str]) -> dict:
    invoked = prediction_matrix(runs, "judge_invoked", jobs)
    decisions = prediction_matrix(runs, "judge", jobs).where(invoked)
    times = invoked.sum(axis=1)
    eligible = times >= 1
    same = decisions[eligible].apply(lambda r: r.dropna().nunique() == 1, axis=1)
    repeated = times >= 2
    same_repeated = decisions[repeated].apply(lambda r: r.dropna().nunique() == 1, axis=1)
    return {"eligible": int(eligible.sum()), "consistent": int(same.sum()),
            "consistency": same.mean() if len(same) else np.nan,
            "repeated": int(repeated.sum()), "consistent_repeated": int(same_repeated.sum()),
            "consistency_repeated": same_repeated.mean() if len(same_repeated) else np.nan,
            "invoked_every_run": int((times == invoked.shape[1]).sum())}


def per_run_metrics(runs: dict[int, pd.DataFrame], jobs: list[str]) -> pd.DataFrame:
    rows = []
    for run, df in sorted(runs.items()):
        d = df.loc[jobs]
        for name, column in SYSTEMS.items():
            rows.append({"Run": run, "System": name, **classification(d[column], d["expected"])})
    return pd.DataFrame(rows)


def run_variability(per_run: pd.DataFrame, metrics=("FNR", "FPR")) -> pd.DataFrame:
    rows = []
    for name in SYSTEMS:
        part = per_run[per_run["System"] == name]
        for metric in metrics:
            values = part[metric]
            rows.append({"System": name, "Metric": metric, "Run 1": part.loc[part["Run"] == 1, metric].squeeze(),
                         "Mean": values.mean(), "SD": values.std(ddof=1) if len(values) > 1 else np.nan,
                         "Min": values.min(), "Max": values.max()})
    return pd.DataFrame(rows)


def run_tests(runs: dict[int, pd.DataFrame], jobs: list[str], expected: pd.Series) -> list[dict]:
    """
    Cochran's Q per system and subset: does the probability of a correct prediction differ
    across runs? If so, exact two-sided McNemar between every pair of runs, Holm within.
    """
    results = []
    for name, column in SYSTEMS.items():
        correct = prediction_matrix(runs, f"{column}_correct", jobs)
        for label, metric, value in (("Correct code", "FNR", True), ("Buggy code", "FPR", False)):
            m = correct[expected.loc[jobs] == value]
            q, dof, p = cochran_q(m.astype(int).to_numpy()) if m.shape[1] > 1 and len(m) else (np.nan, 0, np.nan)
            pairs = []
            if not pd.isna(p) and p < ALPHA:
                for a, b in combinations(m.columns, 2):
                    x, y, pp = A.mcnemar_exact(m[a].to_numpy(bool), m[b].to_numpy(bool))
                    pairs.append({"A": a, "B": b, "A only correct": x, "B only correct": y, "p": pp,
                                  "diff": (1 - m[a].mean()) - (1 - m[b].mean())})
                for pair, adjusted in zip(pairs, holm([x["p"] for x in pairs])):
                    pair["p (Holm)"] = adjusted
            results.append({"System": name, "Subset": label, "Metric": metric, "n": len(m), "q": q, "df": dof, "p": p,
                            "pairs": pairs})
    return results


# ================================================================ charts


def chart_primary(metrics: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=["FNR (correct code rejected)", "FPR (buggy code accepted)"])
    limit = 0.05
    for col, (metric, errors, others) in enumerate((("FNR", "FN", "TP"), ("FPR", "FP", "TN")), start=1):
        low = metrics[f"{metric} CI"].map(lambda c: c[0])
        high = metrics[f"{metric} CI"].map(lambda c: c[1])
        limit = max(limit, float(np.nanmax(high)) * 1.08)
        custom = np.stack([metrics["System"], metrics[metric].map(pct), low.map(pct), high.map(pct),
                           metrics[errors].astype(str) + " / " + (metrics[errors] + metrics[others]).astype(str)], axis=-1)
        fig.add_trace(go.Scatter(
            x=metrics[metric], y=metrics["System"], mode="markers", customdata=custom,
            marker={**charts.MARKER, "color": [SYSTEM_COLORS[s] for s in metrics["System"]]},
            error_x={"type": "data", "array": (high - metrics[metric]).to_numpy(),
                     "arrayminus": (metrics[metric] - low).to_numpy(), "thickness": 1.5, "width": 0, "color": charts.AXIS},
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{metric} %{{customdata[1]}} [%{{customdata[2]}}, "
                          "%{customdata[3]}] (Wilson 95%)<br>%{customdata[4]}<extra></extra>",
        ), row=1, col=col)
    fig.update_xaxes(range=[-0.005, limit])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    charts.style(fig, "Run 1: FNR and FPR of each agent and of the flow (Wilson 95% CI)", 300, legend=False)
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": charts.INK})
    return fig


def chart_per_run(per_run: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["FNR (correct code rejected)", "FPR (buggy code accepted)"])
    for col, metric in enumerate(("FNR", "FPR"), start=1):
        for name in SYSTEMS:
            part = per_run[per_run["System"] == name]
            fig.add_trace(go.Scatter(
                x=part["Run"], y=part[metric], mode="lines+markers", name=name, legendgroup=name, showlegend=col == 1,
                line={"color": SYSTEM_COLORS[name], "width": 2}, marker={**charts.MARKER, "color": SYSTEM_COLORS[name]},
                hovertemplate=f"<b>{name}</b> · run %{{x}}<br>{metric} %{{y:.4f}}<extra></extra>",
            ), row=1, col=col)
        fig.update_xaxes(title="Run", dtick=1, row=1, col=col)
        fig.update_yaxes(rangemode="tozero", row=1, col=col)
    charts.style(fig, "FNR and FPR of every run (same instances in every run)", 420)
    fig.update_layout(legend={"y": 1.12}, margin={"t": 115})
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": charts.INK})
    return fig


def chart_p_i(stability: pd.DataFrame, n_runs: int) -> go.Figure:
    fig = go.Figure()
    labels = [f"{k}/{n_runs}" for k in range(n_runs + 1)]
    largest = 1
    for _, row in stability.iterrows():
        counts = (row["p_i"] * n_runs).round().astype(int).value_counts().reindex(range(n_runs + 1), fill_value=0)
        largest = max(largest, int(counts.max()))
        fig.add_trace(go.Bar(
            x=labels, y=counts.to_numpy(), name=row["System"],
            marker={"color": SYSTEM_COLORS[row["System"]], "line": {"width": 0}},
            hovertemplate=f"<b>{row['System']}</b><br>'correct' in %{{x}} runs: %{{y}} instances<extra></extra>",
        ))
    charts.style(fig, f"Per-instance number of runs predicting 'correct' (p_i × {n_runs})", 420)
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_xaxes(title=f"Runs predicting 'correct' (0/{n_runs} or {n_runs}/{n_runs}: always the same prediction)",
                     type="category")
    fig.update_yaxes(title="Instances (log scale)", type="log", range=[np.log10(0.7), np.log10(largest * 1.5)])
    return fig


def chart_judge_runs(per_run_judge: pd.DataFrame) -> go.Figure:
    t = per_run_judge
    fig = go.Figure(go.Scatter(
        x=t["Run"], y=t["rate"], mode="lines+markers", line={"color": charts.SERIES[0], "width": 2},
        marker={**charts.MARKER, "color": charts.SERIES[0]},
        error_y={"type": "data", "array": (t["high"] - t["rate"]).to_numpy(), "arrayminus": (t["rate"] - t["low"]).to_numpy(),
                 "thickness": 1.5, "width": 0, "color": charts.SERIES[0]},
        customdata=np.stack([t["k"], t["n"], t["low"].map(pct), t["high"].map(pct)], axis=-1),
        hovertemplate="Run %{x}<br>Adjudication accuracy %{y:.4f} [%{customdata[2]}, %{customdata[3]}]"
                      "<br>%{customdata[0]} / %{customdata[1]} eligible disagreements<extra></extra>",
    ))
    fig.add_hline(y=0.5, line={"color": charts.AXIS, "dash": "dash", "width": 1})
    charts.style(fig, "Judge adjudication accuracy in every run (Wilson 95% CI; dashed line: 0.5)", 380, legend=False)
    fig.update_xaxes(title="Run", dtick=1)
    fig.update_yaxes(range=[0, 1], title="Adjudication accuracy")
    return fig


# ================================================================ report


def model_report(model: str, runs: dict[int, pd.DataFrame], results_dir: Path) -> tuple[str, str]:
    lines, core = [], []
    add = lines.append
    chart = A.chart

    if 1 not in runs:
        note = f"## Model: `{model}`\n\nRun 1 (the primary evaluation) has no results yet.\n"
        return note, note
    reasons = failure_reasons(results_dir, model)
    primary_tasks = sorted(complete_tasks(runs[1]))
    run1 = runs[1][runs[1]["task_id"].isin(primary_tasks)]
    stable_tasks = sorted(set.intersection(*(complete_tasks(df) for df in runs.values())))
    jobs = sorted(runs[1].index[runs[1]["task_id"].isin(stable_tasks)])
    expected = runs[1]["expected"]
    all_tasks = set().union(*(set(df["task_id"]) for df in runs.values()))
    excluded_primary = sorted(all_tasks - set(primary_tasks))
    excluded_stable = sorted(all_tasks - set(stable_tasks))

    # ---------------- overview
    add(f"## Model: `{model}`\n")
    add("### Run overview\n")
    add(markdown_table(pd.DataFrame([
        {"": "Runs with results", "Value": ", ".join(str(r) for r in sorted(runs))},
        {"": "Tasks with at least one result", "Value": len(all_tasks)},
        {"": "Primary evaluation (run 1): tasks / evaluations", "Value": f"{len(primary_tasks)} / {len(run1)}"},
        {"": "Stability analyses (tasks complete in every run): tasks / evaluations", "Value": f"{len(stable_tasks)} / {len(jobs)}"},
    ])))
    for label, excluded in (("run 1", excluded_primary), ("the stability analyses", excluded_stable)):
        if excluded:
            add(f"\nTasks excluded from {label} (a result is missing; both solutions dropped):\n")
            add(markdown_table(pd.DataFrame({"Task": excluded, "Reason": [
                ", ".join(sorted(reasons.get(t, {"not evaluated yet"}))) for t in excluded]})))
    add("")
    core.append(f"## Model: `{model}`\n")
    core.append(f"Run 1 (primary): **{len(primary_tasks)} test tasks × 2 solutions = {len(run1)} evaluations**. "
                f"Stability: {len(stable_tasks)} tasks complete in all {len(runs)} run(s)"
                + (f"; excluded: {', '.join(f'`{t}`' for t in excluded_stable)}." if excluded_stable else ".") + "\n")

    # ---------------- A + B. primary
    metrics = system_metrics(run1)
    tests = primary_tests(run1)
    add("## Primary evaluation (run 1)\n")
    add("### Classification metrics\n")
    add(chart(chart_primary(metrics)))
    add(metrics_table(metrics))
    add("\n### Primary hypotheses\n")
    add("Each hypothesis says the flow makes fewer errors than one agent: FNR on correct-code instances, FPR on "
        "buggy-code instances. Exact one-sided McNemar test on the same instances: b = agent wrong and flow right, "
        "c = agent right and flow wrong; the flow improves when b > c. Holm-Bonferroni across the four tests, α = 0.05. "
        "Δ = flow − agent, so a negative Δ is an improvement by the flow.\n")
    add(primary_table(tests))
    add("")
    core.append("### Primary evaluation (run 1)\n")
    core.append(metrics_table(metrics) + "\n")
    core.append("**Primary hypotheses** (exact one-sided McNemar, Holm across the four tests, α = 0.05; "
                "Δ = flow − agent, negative = improvement):\n")
    core.append(primary_table(tests) + "\n")

    # ---------------- C. disagreement and judge
    add("## Agent disagreement and judge performance\n")
    add("Supplementary to the primary hypotheses. Every rate has its count, denominator and Wilson 95% CI. "
        "Verdicts are binary, so whenever the agents disagree exactly one of them is correct: adjudication accuracy, "
        "correction rate and judge disagreement accuracy coincide, and correction + regression = 1.\n")
    by_subset = {label: judge_metrics(run1, value) for label, value in SUBSETS}
    add("### Run 1\n")
    add(judge_table(by_subset))
    add("\n**Is the judge better than chance?** Exact two-sided binomial test of the correction rate against 0.5 "
        "(the judge corrects as often as it regresses), Holm-Bonferroni across the three groups, α = 0.05.\n")
    run1_tests = correction_tests(by_subset)
    add(correction_table(run1_tests, "Group"))
    add("")
    run1_overall = by_subset["Overall"]
    core.append("### Judge (run 1)\n")
    core.append(f"- Agents disagree on {fmt_rate(run1_overall['Disagreement rate'])} of evaluations; both agents are "
                f"wrong on {fmt_rate(run1_overall['Joint error rate'])}.")
    t0 = run1_tests.iloc[0]
    core.append(f"- Judge correction rate {fmt_rate(run1_overall['Judge correction rate'])}; against 0.5: "
                f"{p_is(t0['p (Holm)'])} (Holm, α = 0.05).\n")

    per_run_overall = {run: judge_metrics(df.loc[df.index.intersection(jobs)], None) for run, df in sorted(runs.items())}
    if len(runs) > 1:
        add(f"### Across runs ({len(jobs)} evaluations complete in every run)\n")
        add(chart(chart_judge_runs(pd.DataFrame([{"Run": r, **m["Judge adjudication accuracy"]}
                                                 for r, m in per_run_overall.items()]))))
        add(markdown_table(pd.DataFrame({
            "Run": list(per_run_overall),
            **{k: [fmt_rate(m[k]) for m in per_run_overall.values()] for k in (
                "Disagreement rate", "Judge adjudication accuracy", "Joint error rate", "Flow error rate on disagreements")},
        })))
        add("\nCorrection rate against 0.5 in every run (exact binomial, Holm-Bonferroni across the runs):\n")
        add(correction_table(correction_tests({f"Run {r}": m for r, m in per_run_overall.items()}), "Run"))
        add("")

    # ---------------- D. stability
    if len(runs) > 1:
        n_runs = len(runs)
        stability = consistency(runs, jobs, expected)
        per_run = per_run_metrics(runs, jobs)
        variability = run_variability(per_run)
        judge_cons = judge_consistency(runs, jobs)
        tests_runs = run_tests(runs, jobs, expected)

        add(f"## Nondeterminism and prediction consistency ({n_runs} runs)\n")
        add("Repeated executions with identical prompts, model and decoding settings, on the same instances. Runs are "
            "paired within each instance, never treated as independent observations. Consistency, flip rate and p_i "
            "are descriptive.\n")
        add("### Prediction consistency\n")
        stability_table = markdown_table(pd.DataFrame({
            "System": stability["System"], "Instances": stability["n"],
            "Same prediction in every run": stability["Consistent"],
            "Consistency": stability["Consistency"].map(pct), "Flip rate": stability["Flip rate"].map(pct),
            "Consistency (correct code)": stability["Consistency (correct code)"].map(pct),
            "Consistency (buggy code)": stability["Consistency (buggy code)"].map(pct),
            "p_i = 1 (always 'correct')": stability["Always correct"], "p_i = 0 (always 'buggy')": stability["Never correct"],
            "0 < p_i < 1": stability["Mixed"],
        }))
        add(stability_table)
        add("")
        add(chart(chart_p_i(stability, n_runs)))
        add(f"**Judge consistency**: among the {judge_cons['eligible']} instances where the judge was invoked in at least "
            f"one run, it made the same decision every time it was invoked on {judge_cons['consistent']} "
            f"({pct(judge_cons['consistency'])}). Among the {judge_cons['repeated']} instances where it was invoked in "
            f"at least two runs: {judge_cons['consistent_repeated']} ({pct(judge_cons['consistency_repeated'])}). It was "
            f"invoked in every run on {judge_cons['invoked_every_run']} instances. This is end-to-end consistency on "
            "naturally occurring disagreements, not consistency on identical judge inputs.\n")

        add("### FNR and FPR of every run\n")
        add(chart(chart_per_run(per_run)))
        add(markdown_table(pd.DataFrame({
            "System": variability["System"], "Metric": variability["Metric"], "Run 1": variability["Run 1"].map(pct),
            "Mean": variability["Mean"].map(pct), "SD (sample)": variability["SD"].map(pct),
            "Min": variability["Min"].map(pct), "Max": variability["Max"].map(pct),
        })))
        add("")
        wide = per_run.pivot_table(index="Run", columns="System", values=["FNR", "FPR"])
        add(markdown_table(pd.DataFrame({"Run": wide.index, **{f"{m} {s}": wide[(m, s)].map(pct)
                                                                 for m in ("FNR", "FPR") for s in SYSTEMS}})))
        add("\n### Do the runs differ?\n")
        add("Cochran's Q per system: does the probability of a correct prediction differ across runs? Correct-code "
            "instances (FNR) and buggy-code instances (FPR) separately, α = 0.05. When Q is significant, exact McNemar "
            "between every pair of runs, Holm-Bonferroni within that analysis.\n")
        add(markdown_table(pd.DataFrame({
            "System": [t["System"] for t in tests_runs], "Instances": [t["Subset"] for t in tests_runs],
            "Metric": [t["Metric"] for t in tests_runs], "n": [t["n"] for t in tests_runs],
            "Cochran's Q": [f"{t['q']:.4f}" for t in tests_runs], "df": [t["df"] for t in tests_runs],
            "p": [pval(t["p"]) for t in tests_runs],
            "Verdict (α = 0.05)": ["Runs differ" if t["p"] < ALPHA else "No difference between runs" for t in tests_runs],
        })))
        add("")
        for t in tests_runs:
            if t["pairs"]:
                pairs = pd.DataFrame(t["pairs"])
                significant = int((pairs["p (Holm)"] < ALPHA).sum())
                add(f"<details markdown=\"1\"><summary>{t['System']}, {t['Metric']}: pairwise run comparisons "
                    f"({significant} of {len(pairs)} significant after Holm)</summary>\n")
                add(markdown_table(pd.DataFrame({
                    "Run A": pairs["A"], "Run B": pairs["B"], f"Δ{t['Metric']} (A − B)": pairs["diff"].map(signed_pct),
                    "A only correct": pairs["A only correct"], "B only correct": pairs["B only correct"],
                    "p (exact McNemar)": pairs["p"].map(pval), "p (Holm)": pairs["p (Holm)"].map(pval)})))
                add("\n</details>\n")

        add("### Run 1 against the average of all runs (supplementary)\n")
        add("Descriptive only: the repeated runs are not used as extra observations in the primary tests.\n")
        all_metrics = run_variability(per_run, ("FNR", "FPR", "Accuracy", "Precision", "Recall/TPR",
                                                "Specificity/TNR", "Balanced accuracy"))
        add(markdown_table(pd.DataFrame({
            "System": all_metrics["System"], "Metric": all_metrics["Metric"], "Run 1": all_metrics["Run 1"].map(pct),
            f"Mean of {n_runs} runs": all_metrics["Mean"].map(pct),
            "Run 1 − mean": (all_metrics["Run 1"] - all_metrics["Mean"]).map(signed_pct),
            "SD": all_metrics["SD"].map(pct),
        })))
        add("")

        core.append(f"### Stability ({n_runs} runs, {len(jobs)} evaluations)\n")
        core.append(markdown_table(pd.DataFrame({
            "System": stability["System"], "Consistency": stability["Consistency"].map(pct),
            "Flip rate": stability["Flip rate"].map(pct),
            "FNR mean ± SD": [f"{pct(r['Mean'])} ± {pct(r['SD'])}" for _, r in variability[variability["Metric"] == "FNR"].iterrows()],
            "FPR mean ± SD": [f"{pct(r['Mean'])} ± {pct(r['SD'])}" for _, r in variability[variability["Metric"] == "FPR"].iterrows()],
            "Runs differ? (Cochran's Q p, FNR / FPR)": [
                " / ".join(pval(t["p"]) for t in tests_runs if t["System"] == s) for s in stability["System"]],
        })) + "\n")
        core.append(f"Judge consistency: {judge_cons['consistent']}/{judge_cons['eligible']} "
                    f"({pct(judge_cons['consistency'])}) of the instances where it was invoked.\n")
    else:
        add("## Nondeterminism and prediction consistency\n\nOnly one run has results so far.\n")
    return "\n".join(lines), "\n".join(core)


def main(results_dir: Path | None = None) -> None:
    results_dir = results_dir or (Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR)
    models = load_runs(results_dir)
    if not models:
        print(f"No results found in {results_dir}")
        return
    A.CHARTS.clear()
    title = "Experiment II: test-set evaluation of the selected combination"
    import config as combination

    setup = (f"Combination selected in Experiment I: defense `{combination.DEFENSE}`, prosecution "
             f"`{combination.PROSECUTION}`, judge `{combination.JUDGE}`, `{combination.ORDER}`, bias awareness "
             f"{'on' if combination.BIAS_AWARENESS else 'off'}. Positive class = correct code: FNR = correct code "
             "rejected, FPR = buggy code accepted. Rates are proportions (0 to 1) rounded to 4 decimals.\n")
    full = [f"# {title} — full analysis\n", "Generated by `Exp-II/analysis.py`. The core summary is in `README.md`.\n",
            setup, A.SIGNIFICANCE_NOTE + "\n"]
    summary = [f"# {title} — summary\n",
               "Generated by `Exp-II/analysis.py`. Every analysis (classification metrics, primary hypotheses, judge "
               "performance, nondeterminism across runs) is in **[report.html](report.html)**; open it in a browser.\n",
               setup, A.SIGNIFICANCE_NOTE + "\n"]
    for model, runs in models.items():
        print(f"Analysing {model}: runs {sorted(runs)}")
        model_full, model_summary = model_report(model, runs, results_dir)
        full.append(model_full)
        summary.append(model_summary)
    (results_dir / "README.md").write_text("\n".join(summary), encoding="utf-8")
    (results_dir / "report.html").write_text(A.render_html("\n".join(full), title, results_dir), encoding="utf-8")
    print(f"Summary written to {results_dir / 'README.md'}")
    print(f"Full report written to {results_dir / 'report.html'}")


if __name__ == "__main__":
    main()

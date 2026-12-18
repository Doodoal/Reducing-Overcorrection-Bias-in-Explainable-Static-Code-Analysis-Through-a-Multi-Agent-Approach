"""Analysis of Experiment I: writes results/README.md with tables and figures.

RQ1: How do prompting techniques influence the FNR and FPR of the individual agents?
RQ2: How do judge prompting strategies influence the FNR and FPR of the flow?

Positive class: correct code (expected verdict YES).
    TP: correct code accepted    FN: correct code rejected
    TN: buggy code rejected      FP: buggy code accepted
So FNR is the rate of rejecting correct implementations and FPR the rate of
accepting buggy ones.

Run from the project root, after (or during) python Exp-I/main.py:
    python Exp-I/analysis.py [results_dir]
"""

import json
import re
import sys
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import binomtest, chi2, norm  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ALPHA = 0.05

TECHNIQUE_LABELS = {"direct_qa": "Direct QA", "structured_reasoning": "Structured reasoning"}
ORDER_LABELS = {"defense_first": "Defense first", "prosecution_first": "Prosecution first"}

# Chart style: reference palette of the dataviz guidelines (light, static images).
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})


# ================================================================ loading


def load_results(results_dir: Path) -> dict[str, pd.DataFrame]:
    """One DataFrame per model folder, one row per evaluated flow."""
    rows: dict[str, list[dict]] = {}
    for results_file in sorted((results_dir / "raw").glob("D-*/*/results.jsonl")):
        model = results_file.parent.name
        with results_file.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                c, m = r["config"], r["metadata"]
                rows.setdefault(model, []).append({
                    "job_id": r["job_id"],
                    "defense_prompt": c["defense_prompt"],
                    "prosecution_prompt": c["prosecution_prompt"],
                    "judge_prompt": c["judge_prompt"],
                    "order": c["order"],
                    "awareness": c["awareness"],
                    "expected": r["expected_verdict"],
                    "defense_verdict": r["defense_verdict"],
                    "prosecution_verdict": r["prosecution_verdict"],
                    "judge_invoked": r["judge_invoked"],
                    "judge_verdict": r["judge_verdict"],
                    "final_verdict": r["final_verdict"],
                    "correct": r["correct"],
                    "defense_correct": r["defense_correct"],
                    "prosecution_correct": r["prosecution_correct"],
                    "source_dataset": m.get("source_dataset"),
                    "bug_type": m.get("bug_type"),
                })
    frames = {}
    for model, model_rows in rows.items():
        df = pd.DataFrame(model_rows).drop_duplicates(
            ["defense_prompt", "prosecution_prompt", "judge_prompt", "order", "awareness", "job_id"], keep="last"
        )
        df["judge_config"] = df.apply(judge_config_label, axis=1)
        df["instance"] = df["defense_prompt"] + "|" + df["prosecution_prompt"] + "|" + df["job_id"]
        frames[model] = df
    return frames


COMBINATION_KEYS = ["defense_prompt", "prosecution_prompt", "judge_prompt", "order", "awareness"]


def common_tasks(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Keep only the tasks whose two evaluations (correct and buggy solution) have a result
    in every combination, so that every combination is compared on the same N. Returns
    the kept rows and the excluded task ids.
    """
    df = df.assign(task_id=df["job_id"].str.split("::").str[0])
    n_combinations = df.groupby(COMBINATION_KEYS).ngroups
    per_task = df.groupby("task_id").apply(
        lambda g: g.groupby(COMBINATION_KEYS).ngroups == n_combinations and (g.groupby(COMBINATION_KEYS).size() == 2).all(),
        include_groups=False,
    )
    kept = set(per_task[per_task].index)
    return df[df["task_id"].isin(kept)].copy(), sorted(set(per_task.index) - kept)


def exclusion_reasons(results_dir: Path, model: str) -> dict[str, set[str]]:
    """Why evaluations are missing, per task id, from failed.jsonl ("parsing", "error", "ignored")."""
    reasons: dict[str, set[str]] = {}
    for failed_file in (results_dir / "raw").glob(f"D-*/{model}/failed.jsonl"):
        with failed_file.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    reasons.setdefault(record["job_id"].split("::")[0], set()).add(record.get("reason", "error"))
    return reasons


def judge_config_label(row) -> str:
    awareness = "Aware" if row["awareness"] else "Unaware"
    return f"{TECHNIQUE_LABELS.get(row['judge_prompt'], row['judge_prompt'])} · {ORDER_LABELS.get(row['order'], row['order'])} · {awareness}"


def count_failed(results_dir: Path, model: str) -> int:
    total = 0
    for summary_file in (results_dir / "raw").glob(f"D-*/{model}/summary.json"):
        total += json.loads(summary_file.read_text(encoding="utf-8")).get("evaluations_failed", 0)
    return total


# ================================================================ metrics and tests


def classification(predicted: pd.Series, expected: pd.Series) -> dict:
    p, e = predicted.astype(bool), expected.astype(bool)
    tp, fn = int((p & e).sum()), int((~p & e).sum())
    fp, tn = int((p & ~e).sum()), int((~p & ~e).sum())

    def ratio(a, b):
        return a / b if b else np.nan

    tpr, tnr = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "n": tp + fn + fp + tn, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FNR": ratio(fn, fn + tp), "FPR": ratio(fp, fp + tn),
        "Accuracy": ratio(tp + tn, tp + tn + fp + fn), "Precision": ratio(tp, tp + fp),
        "Recall/TPR": tpr, "Specificity/TNR": tnr, "Balanced accuracy": (tpr + tnr) / 2,
    }


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> tuple[int, int, float]:
    """Discordant counts (A right & B wrong, A wrong & B right) and the exact two-sided p-value."""
    b = int((a_correct & ~b_correct).sum())
    c = int((~a_correct & b_correct).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def cochran_q(matrix: np.ndarray) -> tuple[float, int, float]:
    """Cochran's Q for an n x k matrix of 0/1 outcomes (rows: instances, columns: prompts)."""
    k = matrix.shape[1]
    col, row, total = matrix.sum(axis=0), matrix.sum(axis=1), matrix.sum()
    denominator = k * total - (row ** 2).sum()
    if denominator == 0:
        return 0.0, k - 1, 1.0
    q = (k - 1) * (k * (col ** 2).sum() - total ** 2) / denominator
    return float(q), k - 1, float(chi2.sf(q, k - 1))


def holm(p_values: list[float]) -> list[float]:
    return list(multipletests(p_values, method="holm")[1]) if p_values else []


def pareto_front(points: pd.DataFrame, x: str, y: str) -> pd.Series:
    """True for rows not dominated on (x, y), lower being better on both."""
    values = points[[x, y]].to_numpy()
    return pd.Series(
        [not any((o <= v).all() and (o < v).any() for o in values) for v in values], index=points.index
    )


# ================================================================ formatting


# Every non-integer number in the report is rounded to 4 decimals; rates are proportions.
def pct(x) -> str:
    return "–" if pd.isna(x) else f"{x:.4f}"


def signed_pct(x) -> str:
    return "–" if pd.isna(x) else f"{x:+.4f}"


def pval(p) -> str:
    return "–" if pd.isna(p) else ("<0.0001" if p < 0.0001 else f"{p:.4f}")


def _numeric_like(values) -> bool:
    return all(re.fullmatch(r"[-+<]?[\d.,]+( ?%| pp)?|–|\[.*\]", str(v)) for v in values)


def markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "|".join("---:" if _numeric_like(df[c]) else "---" for c in df.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


METRIC_COLUMNS = ["FNR", "FPR", "Accuracy", "Precision", "Recall/TPR", "Specificity/TNR", "Balanced accuracy"]


def metrics_table(rows: list[dict], first_column: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = df[[first_column, "n", "TP", "FN", "FP", "TN"]].copy()
    for column in METRIC_COLUMNS:
        out[column] = df[column].map(pct)
    return out


# ================================================================ RQ1: agents


def agent_predictions(df: pd.DataFrame, agent: str) -> tuple[pd.DataFrame, float]:
    """One prediction per (prompt, job), and the share of (prompt, job) pairs whose repeated runs disagree."""
    prompt, verdict = f"{agent}_prompt", f"{agent}_verdict"
    grouped = df.groupby([prompt, "job_id"])
    inconsistent = float((grouped[verdict].nunique() > 1).mean())
    first = grouped.agg(expected=("expected", "first"), verdict=(verdict, "first")).reset_index()
    return first.rename(columns={prompt: "prompt"}), inconsistent


def rq1_agent(df: pd.DataFrame, agent: str) -> dict:
    preds, inconsistent = agent_predictions(df, agent)
    prompts = sorted(preds["prompt"].unique())
    rows = [{"Prompt": p, **classification(g["verdict"], g["expected"])} for p, g in preds.groupby("prompt")]
    table = pd.DataFrame(rows)

    analyses = {}
    for subset, label, rate in ((True, "Correct code (FNR)", "FNR"), (False, "Buggy code (FPR)", "FPR")):
        wide = preds[preds["expected"] == subset].pivot(index="job_id", columns="prompt", values="verdict").dropna()
        correct = (wide == subset).astype(int)
        q, dof, p = cochran_q(correct.to_numpy()) if len(prompts) > 2 else (np.nan, 1, np.nan)
        pairs = []
        for a, b in combinations(prompts, 2):
            b_, c_, p_ = mcnemar_exact(correct[a].to_numpy().astype(bool), correct[b].to_numpy().astype(bool))
            rate_a, rate_b = 1 - correct[a].mean(), 1 - correct[b].mean()
            pairs.append({"A": a, "B": b, f"{rate} A": rate_a, f"{rate} B": rate_b, "diff": rate_a - rate_b,
                          "A only correct": b_, "B only correct": c_, "p": p_})
        for pair, adjusted in zip(pairs, holm([x["p"] for x in pairs])):
            pair["p (Holm)"] = adjusted
        analyses[label] = {"rate": rate, "n": len(correct), "q": q, "df": dof, "p": p, "pairs": pairs}
    return {"table": table, "analyses": analyses, "inconsistent": inconsistent, "prompts": prompts}


# ================================================================ RQ2: judge


def eligible_disagreements(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["judge_invoked"]].copy()
    d["eligible"] = d["defense_correct"] != d["prosecution_correct"]
    d["judge_correct"] = d["correct"].astype(bool)
    return d


def rq2_judge_metrics(dis: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    rows = []
    for config in configs:
        d = dis[dis["judge_config"] == config]
        e = d[d["eligible"]]
        corrections = int(e["judge_correct"].sum())
        n = len(e)
        test = binomtest(corrections, n, 0.5) if n else None
        ci = test.proportion_ci(confidence_level=0.95, method="exact") if test else None
        rows.append({
            "config": config, "disagreements": len(d), "eligible": n,
            "corrections": corrections, "regressions": n - corrections,
            "adjudication": corrections / n if n else np.nan,
            "ci_low": ci.low if ci else np.nan, "ci_high": ci.high if ci else np.nan,
            "disagreement_accuracy": d["judge_correct"].mean() if len(d) else np.nan,
            "p": test.pvalue if test else np.nan,
        })
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"].fillna(1).tolist())
    return table


def rq2_pairwise_adjudication(dis: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    e = dis[dis["eligible"]]
    by_config = {c: e[e["judge_config"] == c].set_index("instance")["judge_correct"] for c in configs}
    rows = []
    for a, b in combinations(configs, 2):
        joined = pd.concat([by_config[a].rename("a"), by_config[b].rename("b")], axis=1, join="inner")
        b_, c_, p = mcnemar_exact(joined["a"].to_numpy(bool), joined["b"].to_numpy(bool))
        rows.append({"A": a, "B": b, "n": len(joined), "A only correct": b_, "B only correct": c_,
                     "diff": joined["a"].mean() - joined["b"].mean() if len(joined) else np.nan, "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"].tolist())
    return table


def rq2_pairwise_flow(df: pd.DataFrame, configs: list[str], subset: bool) -> pd.DataFrame:
    """Paired flow comparisons on correct code (subset=True, FNR) or buggy code (subset=False, FPR)."""
    s = df[df["expected"] == subset]
    by_config = {c: s[s["judge_config"] == c].set_index("instance")["correct"].astype(bool) for c in configs}
    rows = []
    for a, b in combinations(configs, 2):
        joined = pd.concat([by_config[a].rename("a"), by_config[b].rename("b")], axis=1, join="inner")
        b_, c_, p = mcnemar_exact(joined["a"].to_numpy(bool), joined["b"].to_numpy(bool))
        rows.append({"A": a, "B": b, "n": len(joined), "A only correct": b_, "B only correct": c_,
                     "diff": (1 - joined["a"].mean()) - (1 - joined["b"].mean()) if len(joined) else np.nan, "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = holm(table["p"].tolist())
    return table


FACTOR_TERMS = {
    "structured": "Technique: structured reasoning",
    "prosecution_first": "Order: prosecution first",
    "aware": "Bias awareness: yes",
}


def rq2_regression(dis: pd.DataFrame) -> dict:
    """Judge correctness ~ technique x order x awareness + (1 | disagreement case), on eligible cases."""
    e = dis[dis["eligible"]].copy()
    data = pd.DataFrame({
        "judge_correct": e["judge_correct"].astype(int).to_numpy(),
        "structured": (e["judge_prompt"] == "structured_reasoning").astype(int).to_numpy(),
        "prosecution_first": (e["order"] == "prosecution_first").astype(int).to_numpy(),
        "aware": e["awareness"].astype(int).to_numpy(),
        "case": e["instance"].to_numpy(),
    })
    out = {"n_obs": len(data), "n_cases": data["case"].nunique(), "mixed": None, "conditional": None,
           "mixed_error": None, "conditional_error": None, "mixed_warnings": [], "conditional_warnings": []}
    if data.empty:
        out["mixed_error"] = out["conditional_error"] = "no eligible disagreements"
        return out

    formula = "judge_correct ~ structured * prosecution_first * aware"

    # Primary: random-intercept logistic regression (statsmodels' Bayesian mixed GLM,
    # variational Bayes fit, as Python has no maximum-likelihood GLMM).
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = BinomialBayesMixedGLM.from_formula(formula, {"case": "0 + C(case)"}, data)
            result = model.fit_vb()
        names = model.exog_names
        mean, sd = np.asarray(result.fe_mean), np.asarray(result.fe_sd)
        out["mixed"] = coefficient_table(names, mean, mean - 1.96 * sd, mean + 1.96 * sd, 2 * norm.sf(np.abs(mean / sd)))
        out["mixed_case_sd"] = float(np.exp(np.asarray(result.vcp_mean))[0])
        out["mixed_warnings"] = sorted({str(w.message).splitlines()[0] for w in caught})
    except Exception as error:  # reported in the README
        out["mixed_error"] = f"{type(error).__name__}: {error}"

    # Robustness: conditional logistic regression (case-specific intercepts conditioned
    # out), a frequentist estimate of the same within-case effects.
    from statsmodels.discrete.conditional_models import ConditionalLogit
    import patsy

    try:
        exog = patsy.dmatrix("0 + structured * prosecution_first * aware", data, return_type="dataframe")
        varying = data.groupby("case")["judge_correct"].transform("nunique") > 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ConditionalLogit(data["judge_correct"][varying], exog[varying], groups=data["case"][varying]).fit(disp=0)
        ci = np.asarray(result.conf_int())
        out["conditional"] = coefficient_table(list(exog.columns), np.asarray(result.params), ci[:, 0], ci[:, 1], np.asarray(result.pvalues))
        out["conditional_informative_cases"] = int(data["case"][varying].nunique())
        out["conditional_warnings"] = sorted({str(w.message).splitlines()[0] for w in caught})
    except Exception as error:
        out["conditional_error"] = f"{type(error).__name__}: {error}"
    return out


def term_label(name: str) -> str:
    if name == "Intercept":
        return "Intercept (Direct QA · Defense first · Unaware)"
    return " × ".join(FACTOR_TERMS.get(part, part) for part in name.split(":"))


def coefficient_table(names, beta, low, high, p) -> pd.DataFrame:
    return pd.DataFrame({
        "Term": [term_label(n) for n in names],
        "β": [f"{b:.4f}" for b in beta],
        "Odds ratio": [f"{np.exp(b):.4f}" for b in beta],
        "95% CI (OR)": [f"[{np.exp(lo):.4f}, {np.exp(hi):.4f}]" for lo, hi in zip(low, high)],
        "p": [pval(x) for x in p],
        "Significant (α=0.05)": ["yes" if x < ALPHA else "no" for x in p],
    })


# ================================================================ figures


def place_labels(ax, xs, ys, labels, dx=7, dy=5, step=13) -> None:
    """Direct labels to the right of points, nudged down when they would overlap a previous label."""
    ax.figure.canvas.draw()
    scale = ax.figure.dpi / 72  # display pixels per point (offsets are in points)
    placed = []  # (x, y, width) of placed labels, in points
    for x, y, label in sorted(zip(xs, ys, labels), key=lambda t: (-t[1], t[0])):
        px, py = ax.transData.transform((x, y)) / scale
        width = 5.6 * len(label)  # approx. width of 9 pt text
        offset = dy
        while any(abs((py + offset) - qy) < step and px + dx < qx + qw and qx < px + dx + width for qx, qy, qw in placed):
            offset -= step
        placed.append((px + dx, py + offset, width))
        ax.annotate(label, (x, y), xytext=(dx, offset), textcoords="offset points", fontsize=9, color=INK, va="center")


def figure_agents(rq1: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    limit = 0.05 + max(max(r["table"][["FNR", "FPR"]].max()) for r in rq1.values())
    for ax, (agent, result) in zip(axes, rq1.items()):
        t = result["table"]
        ax.scatter(t["FPR"], t["FNR"], s=64, color=SERIES[0], edgecolor="white", linewidth=2, zorder=3)
        ax.set_title(f"{agent.capitalize()} agent", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("FPR (buggy code accepted)")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        place_labels(ax, t["FPR"], t["FNR"], t["Prompt"])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("FNR (correct code rejected)")
    fig.suptitle("Agent error rates by prompt (lower-left is better)", x=0.06, ha="left", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def figure_adjudication(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("adjudication")
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(t) + 1.4))
    y = np.arange(len(t))
    ax.errorbar(t["adjudication"], y, xerr=[t["adjudication"] - t["ci_low"], t["ci_high"] - t["adjudication"]],
                fmt="o", color=SERIES[0], ecolor=SERIES[0], elinewidth=2, capsize=0, markersize=8,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
    ax.axvline(0.5, color=AXIS, linestyle="--", linewidth=1)
    ax.set_yticks(y, t["config"])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Adjudication accuracy on eligible disagreements (95% exact CI)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Judge adjudication accuracy by configuration (dashed line: 50%)", loc="left", fontsize=11, color=INK)
    fig.savefig(path)
    plt.close(fig)


def figure_flow_rates(table: pd.DataFrame, path: Path) -> None:
    t = table.sort_values("config")
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(t) + 1.4))
    y = np.arange(len(t))
    for offset, (column, label, color) in zip((-0.12, 0.12), (("FNR", "FNR (correct code rejected)", SERIES[0]),
                                                              ("FPR", "FPR (buggy code accepted)", SERIES[1]))):
        ax.scatter(t[column], y + offset, s=64, color=color, edgecolor="white", linewidth=2, label=label, zorder=3)
    ax.set_yticks(y, t["config"])
    ax.set_xlim(0, max(0.05, t[["FNR", "FPR"]].max().max() * 1.15))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Flow error rates by judge configuration", loc="left", fontsize=11, color=INK, pad=28)
    fig.savefig(path)
    plt.close(fig)


def figure_interaction(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    techniques = list(TECHNIQUE_LABELS.values())
    ends = []
    for ax, awareness in zip(axes, ("Unaware", "Aware")):
        end = []
        for color, order in zip(SERIES, ORDER_LABELS.values()):
            values = [table.loc[table["config"] == f"{t} · {order} · {awareness}", "adjudication"].squeeze() for t in techniques]
            values = [v if np.isscalar(v) else np.nan for v in values]
            ax.plot([0, 1], values, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=order)
            end.append((values[1], order))
        ends.append(end)
        ax.set_title(f"Bias awareness: {awareness.lower()}", loc="left", fontsize=11, color=INK)
        ax.set_xticks([0, 1], techniques)
        ax.set_xlim(-0.3, 1.9)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax, end in zip(axes, ends):
        place_labels(ax, [1] * len(end), [v for v, _ in end], [o for _, o in end], dx=9, dy=0, step=12)
    axes[0].set_ylabel("Adjudication accuracy")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    fig.savefig(path)
    plt.close(fig)


def figure_combinations(df: pd.DataFrame, path: Path) -> None:
    scores = combination_scores(df, "Balanced accuracy")
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(scores) + 3))
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    image = ax.imshow(scores.to_numpy(), cmap=cmap, aspect="auto")
    ax.set_xticks(range(scores.shape[1]), scores.columns, rotation=35, ha="right")
    ax.set_yticks(range(scores.shape[0]), scores.index)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    low, high = np.nanmin(scores.to_numpy()), np.nanmax(scores.to_numpy())
    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            v = scores.iat[i, j]
            if not np.isnan(v):
                dark = (v - low) / (high - low or 1) > 0.55
                ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    colorbar.outline.set_visible(False)
    ax.set_title("Flow balanced accuracy for every prompt combination", loc="left", fontsize=11, color=INK)
    fig.savefig(path)
    plt.close(fig)


def combination_scores(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Rows: (defense prompt, prosecution prompt); columns: judge configuration."""
    scores = df.groupby(["defense_prompt", "prosecution_prompt", "judge_config"]).apply(
        lambda g: classification(g["final_verdict"], g["expected"])[metric], include_groups=False
    ).unstack("judge_config")
    scores.index = [f"D: {d} · P: {p}" for d, p in scores.index]
    return scores


def draw_heatmap(ax, scores: pd.DataFrame, cmap, vmin: float, vmax: float, show_columns: bool):
    image = ax.imshow(scores.to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_yticks(range(scores.shape[0]), scores.index)
    if show_columns:
        ax.set_xticks(range(scores.shape[1]), scores.columns, rotation=35, ha="right")
    else:
        ax.set_xticks(range(scores.shape[1]), [""] * scores.shape[1])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(scores.shape[0]):
        for j in range(scores.shape[1]):
            v = scores.iat[i, j]
            if not np.isnan(v):
                dark = (v - vmin) / ((vmax - vmin) or 1) > 0.55
                ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=7, color="white" if dark else INK)
    return image


def figure_combinations_error_rates(df: pd.DataFrame, path: Path) -> None:
    """FNR and FPR of all combinations, as two matrices on one shared color scale."""
    fnr, fpr = combination_scores(df, "FNR"), combination_scores(df, "FPR")
    vmax = max(np.nanmax(fnr.to_numpy()), np.nanmax(fpr.to_numpy()), 0.01)
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, axes = plt.subplots(2, 1, figsize=(12, 0.84 * len(fnr) + 4.5), sharex=True, layout="constrained")
    for ax, scores, title, show in ((axes[0], fnr, "FNR: correct code rejected", False),
                                     (axes[1], fpr, "FPR: buggy code accepted", True)):
        image = draw_heatmap(ax, scores, cmap, 0.0, vmax, show)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, shrink=0.6)
    colorbar.outline.set_visible(False)
    fig.suptitle("Flow error rates for every prompt combination (darker = more errors; shared scale)", fontsize=12)
    fig.savefig(path)
    plt.close(fig)


def figure_combinations_scatter(combos: pd.DataFrame, path: Path) -> None:
    """Every combination as one point: FPR (x) against FNR (y), colored by judge technique."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for color, (technique, label) in zip(SERIES, TECHNIQUE_LABELS.items()):
        part = combos[combos["Judge configuration"].str.startswith(label)]
        ax.scatter(part["FPR"], part["FNR"], s=64, color=color, edgecolor="white", linewidth=2, label=f"Judge: {label}",
                   zorder=3, alpha=0.9)
    front = combos[combos["Pareto (FNR, FPR)"]]
    ax.scatter(front["FPR"], front["FNR"], s=190, facecolors="none", edgecolors=INK, linewidth=1.2, zorder=4,
               label="Pareto front (not beaten on both rates)")
    limit = max(combos[["FNR", "FPR"]].max().max() * 1.1, 0.05)
    pad = limit * 0.03
    ax.set_xlim(-pad, limit)
    ax.set_ylim(-pad, limit)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("FPR (buggy code accepted)")
    ax.set_ylabel("FNR (correct code rejected)")
    ax.legend(loc="upper right")
    ax.set_title(f"All {len(combos)} prompt combinations (lower-left is better)", loc="left", fontsize=11, color=INK)
    fig.savefig(path)
    plt.close(fig)


BASELINE_COMBINATION = ("baseline", "baseline", "direct_qa", "defense_first", False)


def combination_label(row) -> str:
    return f"D: {row['Defense']} · P: {row['Prosecution']} · J: {row['Judge configuration']}"


def combination_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per combination with its flow metrics, FNR exact CI and the paired comparison with the baseline."""
    rows = []
    for keys, g in df.groupby(COMBINATION_KEYS):
        metrics = classification(g["final_verdict"], g["expected"])
        ci = binomtest(metrics["FN"], metrics["FN"] + metrics["TP"]).proportion_ci(method="exact") \
            if metrics["FN"] + metrics["TP"] else None
        rows.append({
            "key": keys, "Defense": keys[0], "Prosecution": keys[1],
            "Judge configuration": judge_config_label(dict(zip(COMBINATION_KEYS, keys))),
            **metrics, "FNR CI low": ci.low if ci else np.nan, "FNR CI high": ci.high if ci else np.nan,
            "Judge calls": int(g["judge_invoked"].sum()),
        })
    table = pd.DataFrame(rows)
    table["Combination"] = table.apply(combination_label, axis=1)

    # Paired comparison with the all-baseline combination on correct code (FNR).
    correct_code = df[df["expected"]]
    wide = correct_code.pivot_table(index="job_id", columns=COMBINATION_KEYS, values="correct", aggfunc="first")
    table["ΔFNR vs baseline"], table["p vs baseline"] = np.nan, np.nan
    if BASELINE_COMBINATION in wide.columns:
        base = wide[BASELINE_COMBINATION].astype(bool).to_numpy()
        for i, keys in enumerate(table["key"]):
            if keys == BASELINE_COMBINATION:
                continue
            other = wide[keys].astype(bool).to_numpy()
            _, _, p = mcnemar_exact(other, base)
            table.loc[i, "ΔFNR vs baseline"] = (1 - other.mean()) - (1 - base.mean())
            table.loc[i, "p vs baseline"] = p
    table["Pareto (FNR, FPR)"] = pareto_front(table, "FNR", "FPR")
    return table.sort_values(["FNR", "FPR", "Balanced accuracy"], ascending=[True, True, False]).reset_index(drop=True)


def figure_fnr_ranking(table: pd.DataFrame, path: Path) -> None:
    """Every combination ranked by FNR (with its exact 95% CI), FPR alongside."""
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 0.2 * len(t) + 1.8))
    y = np.arange(len(t))
    ax.errorbar(t["FNR"], y, xerr=[t["FNR"] - t["FNR CI low"], t["FNR CI high"] - t["FNR"]], fmt="none",
                ecolor=SERIES[0], elinewidth=1, alpha=0.35, zorder=2)
    ax.scatter(t["FNR"], y, s=36, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=4,
               label="FNR (correct code rejected), with exact 95% CI")
    ax.scatter(t["FPR"], y, s=30, color=SERIES[1], edgecolor="white", linewidth=1.5, zorder=3, marker="D",
               label="FPR (buggy code accepted)")
    ax.set_yticks(y, [f"{len(t) - i}. {label}" for i, label in enumerate(t["Combination"])], fontsize=7)
    ax.set_ylim(-0.7, len(t) - 0.3)
    ax.set_xlim(0, max(0.05, t[["FNR CI high", "FPR"]].max().max() * 1.05))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("All combinations ranked by FNR (lowest first)", loc="left", fontsize=11, color=INK, pad=26)
    fig.savefig(path)
    plt.close(fig)


def all_combination_tests(df: pd.DataFrame) -> list[str]:
    """Cochran's Q across every combination, on correct code (FNR) and on buggy code (FPR)."""
    lines = []
    for subset, rate in ((True, "FNR"), (False, "FPR")):
        wide = df[df["expected"] == subset].pivot_table(index="job_id", columns=COMBINATION_KEYS, values="correct",
                                                         aggfunc="first").dropna()
        q, dof, p = cochran_q(wide.astype(int).to_numpy()) if wide.shape[1] > 2 else (np.nan, 0, np.nan)
        lines.append(f"- **{rate}** ({'correct' if subset else 'buggy'}-code instances, n = {len(wide)}, "
                     f"{wide.shape[1]} combinations): Cochran's Q = {q:.4f}, df = {dof}, p = {pval(p)}.")
    return lines


# ================================================================ report


def model_report(model: str, df: pd.DataFrame, results_dir: Path) -> str:
    figures = results_dir / "figures" / model
    figures.mkdir(parents=True, exist_ok=True)
    rel = lambda name: f"figures/{model}/{name}"  # noqa: E731
    lines: list[str] = []
    add = lines.append

    all_tasks = df["job_id"].str.split("::").str[0].nunique()
    df, excluded = common_tasks(df)
    reasons = exclusion_reasons(results_dir, model)
    configs = sorted(df["judge_config"].unique())
    n_combos = df.groupby(COMBINATION_KEYS).ngroups
    jobs = df["job_id"].nunique()
    add(f"## Model: `{model}`\n")
    add("### Run overview\n")
    add(markdown_table(pd.DataFrame([
        {"": "Prompt combinations with results", "Value": n_combos},
        {"": "Tasks with at least one result", "Value": all_tasks},
        {"": "Tasks excluded (missing a result in at least one combination)", "Value": len(excluded)},
        {"": "Tasks analysed (same in every combination)", "Value": df["task_id"].nunique()},
        {"": "Evaluations per combination (N = tasks × 2)", "Value": jobs},
        {"": "Correct-code / buggy-code evaluations per combination", "Value": f"{df[df.expected].job_id.nunique()} / {df[~df.expected].job_id.nunique()}"},
        {"": "Flows analysed", "Value": len(df)},
    ])))
    if excluded:
        add("\nExcluded tasks (both solutions dropped from every combination, so N is identical everywhere):\n")
        add(markdown_table(pd.DataFrame({
            "Task": excluded,
            "Reason": [", ".join(sorted(reasons.get(t, {"not evaluated in every combination yet"}))) for t in excluded],
        })))
    add("\nPositive class: **correct code**. FNR = share of correct implementations rejected; "
        "FPR = share of buggy implementations accepted. Rates are proportions (0 to 1); every non-integer "
        "number is rounded to 4 decimals.\n")

    # ---------------- FNR focus over all combinations
    table = combination_table(df)
    table.drop(columns=["key"]).to_csv(figures / "all_combinations.csv", index=False)
    figure_fnr_ranking(table, figures / "fnr_ranking.png")
    figure_combinations_error_rates(df, figures / "all_combinations_fnr_fpr.png")
    figure_combinations_scatter(table, figures / "all_combinations_scatter.png")
    add(f"## FNR across all {len(table)} combinations\n")
    add("The study aims to lower the FNR (correct code rejected) without losing explainability; FPR and balanced "
        "accuracy are the counterweights. Combinations are ranked by FNR, then FPR, then balanced accuracy.\n")
    add(f"![FNR ranking]({rel('fnr_ranking.png')})\n")
    add("Do the combinations differ at all? (exploratory, all combinations evaluate the same instances)\n")
    add("\n".join(all_combination_tests(df)) + "\n")
    has_baseline = table["p vs baseline"].notna().any()
    top = table.head(15).copy()
    compared = top["p vs baseline"].notna()
    top["p (Holm)"] = np.nan
    top.loc[compared, "p (Holm)"] = holm(top.loc[compared, "p vs baseline"].tolist())
    add("### Top 15 combinations by FNR\n")
    if has_baseline:
        add("ΔFNR and p compare each combination with the all-baseline combination (D: baseline · P: baseline · "
            "J: Direct QA · Defense first · Unaware) on the same correct-code instances: exact McNemar test, "
            "Holm-Bonferroni across the combinations of this table.\n")
    add(markdown_table(pd.DataFrame({
        "Rank": range(1, len(top) + 1),
        "Defense": top["Defense"], "Prosecution": top["Prosecution"], "Judge configuration": top["Judge configuration"],
        "FN / correct code": [f"{fn} / {fn + tp}" for fn, tp in zip(top["FN"], top["TP"])],
        "FNR": top["FNR"].map(pct),
        "FNR 95% CI": [f"[{pct(lo)}, {pct(hi)}]" for lo, hi in zip(top["FNR CI low"], top["FNR CI high"])],
        "FPR": top["FPR"].map(pct), "Balanced accuracy": top["Balanced accuracy"].map(pct),
        "Accuracy": top["Accuracy"].map(pct), "Judge calls": top["Judge calls"],
        "ΔFNR vs baseline": top["ΔFNR vs baseline"].map(signed_pct),
        "p vs baseline": top["p vs baseline"].map(pval), "p (Holm)": top["p (Holm)"].map(pval),
    })))
    add("\n### All combinations\n")
    add("FNR and FPR of every combination. Rows: (defense, prosecution) prompt pair; columns: judge configuration.\n")
    add(f"![All combinations FNR and FPR]({rel('all_combinations_fnr_fpr.png')})\n")
    add("The same combinations as points; ringed points are on the Pareto front (no other combination beats them on "
        "both FNR and FPR). Combinations with identical rates overlap.\n")
    add(f"![All combinations scatter]({rel('all_combinations_scatter.png')})\n")
    add(f"<details><summary>Full ranking of the {len(table)} combinations by FNR (also in "
        f"<code>figures/{model}/all_combinations.csv</code>)</summary>\n")
    add(markdown_table(pd.DataFrame({
        "Rank": range(1, len(table) + 1),
        "Defense": table["Defense"], "Prosecution": table["Prosecution"], "Judge configuration": table["Judge configuration"],
        "FNR": table["FNR"].map(pct), "FPR": table["FPR"].map(pct),
        "Balanced accuracy": table["Balanced accuracy"].map(pct), "Accuracy": table["Accuracy"].map(pct),
        "ΔFNR vs baseline": table["ΔFNR vs baseline"].map(signed_pct), "p vs baseline": table["p vs baseline"].map(pval),
        "Pareto (FNR, FPR)": table["Pareto (FNR, FPR)"].map({True: "yes", False: ""}),
    })))
    add("\n</details>\n")

    # ---------------- RQ1
    rq1 = {agent: rq1_agent(df, agent) for agent in ("defense", "prosecution")}
    figure_agents(rq1, figures / "rq1_agents_fnr_fpr.png")
    add("## RQ1: agent prompting techniques\n")
    add("*How do different prompting techniques influence the FNR and FPR of individual agents?*\n")
    add(f"![Agent FNR vs FPR]({rel('rq1_agents_fnr_fpr.png')})\n")
    for agent, result in rq1.items():
        t = result["table"].copy()
        t["Pareto (FNR, FPR)"] = pareto_front(t, "FNR", "FPR").map({True: "yes", False: ""})
        add(f"### {agent.capitalize()} agent\n")
        add(markdown_table(metrics_table(t.to_dict("records"), "Prompt").assign(**{"Pareto (FNR, FPR)": t["Pareto (FNR, FPR)"]})))
        add(f"\nRepeated runs of the same prompt on the same evaluation that disagree: {pct(result['inconsistent'])} "
            "(0 when agent replies are reused across combinations).\n")
        for label, a in result["analyses"].items():
            add(f"**{label}**: Cochran's Q = {a['q']:.4f}, df = {a['df']}, p = {pval(a['p'])}, n = {a['n']} instances."
                + ("" if a["p"] < ALPHA else " Not significant: the pairwise tests below are reported for completeness only.") + "\n")
            pairs = pd.DataFrame(a["pairs"])
            if not pairs.empty:
                add(markdown_table(pd.DataFrame({
                    "A": pairs["A"], "B": pairs["B"],
                    f"{a['rate']} A": pairs[f"{a['rate']} A"].map(pct), f"{a['rate']} B": pairs[f"{a['rate']} B"].map(pct),
                    f"Δ{a['rate']} (A−B)": pairs["diff"].map(signed_pct),
                    "A only correct": pairs["A only correct"], "B only correct": pairs["B only correct"],
                    "p (exact McNemar)": pairs["p"].map(pval), "p (Holm)": pairs["p (Holm)"].map(pval),
                })))
                add("")

    # ---------------- RQ2
    dis = eligible_disagreements(df)
    judge = rq2_judge_metrics(dis, configs)
    figure_adjudication(judge, figures / "rq2_adjudication.png")
    figure_interaction(judge, figures / "rq2_interaction.png")
    add("## RQ2: judge prompting strategies\n")
    add("*How do different judge prompting strategies influence the FNR and FPR of the multi-agent flow?*\n")
    add("Eight judge configurations: prompting technique × agent order × bias awareness. A disagreement case is one "
        "evaluation under one (defense prompt, prosecution prompt) pair where the two agents disagree; the same cases "
        "are adjudicated by all eight configurations.\n")
    n_eligible, n_dis = int(dis["eligible"].sum()), len(dis)
    add(f"> Verdicts are binary, so whenever the agents disagree exactly one of them is correct: {n_eligible} of "
        f"{n_dis} disagreements are eligible. Adjudication accuracy, correction rate and judge disagreement accuracy "
        "therefore coincide, and regression rate = 1 − correction rate.\n")

    add("### Adjudication, correction and regression\n")
    add(f"![Adjudication accuracy]({rel('rq2_adjudication.png')})\n")
    add(markdown_table(pd.DataFrame({
        "Judge configuration": judge["config"],
        "Disagreements": judge["disagreements"], "Eligible": judge["eligible"],
        "Corrections": judge["corrections"], "Regressions": judge["regressions"],
        "Adjudication accuracy": judge["adjudication"].map(pct),
        "Correction rate": judge["adjudication"].map(pct),
        "Regression rate": (1 - judge["adjudication"]).map(pct),
        "Disagreement accuracy": judge["disagreement_accuracy"].map(pct),
        "95% CI (correction)": [f"[{pct(lo)}, {pct(hi)}]" for lo, hi in zip(judge["ci_low"], judge["ci_high"])],
        "p (binomial vs 50%)": judge["p"].map(pval), "p (Holm)": judge["p (Holm)"].map(pval),
    })))
    add("\nExact binomial test of the correction rate against 0.5 (equal chances of correcting and regressing), "
        "Holm-Bonferroni adjusted across the eight configurations.\n")

    add("### Factorial analysis (primary)\n")
    reg = rq2_regression(dis)
    add(f"![Interaction plot]({rel('rq2_interaction.png')})\n")
    add("Model: `Judge correctness ~ Technique × Order × Awareness + (1 | Disagreement case)`, on eligible "
        f"disagreements ({reg['n_obs']} judge decisions, {reg['n_cases']} cases). Factors are coded 0/1 with the "
        "reference level Direct QA · Defense first · Unaware.\n")
    if reg["mixed"] is not None:
        add("**Mixed-effects logistic regression** (random intercept per case):\n")
        add(markdown_table(reg["mixed"]))
        add(f"\nRandom-intercept SD (cases): {reg['mixed_case_sd']:.4f} on the log-odds scale.\n")
    else:
        add(f"Mixed-effects model could not be estimated: {reg['mixed_error']}\n")
    add("**Estimation note.** Python has no maximum-likelihood GLMM, so the mixed model is fitted with statsmodels' "
        "`BinomialBayesMixedGLM` (variational Bayes). Coefficients are posterior means; intervals are mean ± 1.96 "
        "posterior SD and p-values are the matching normal approximations, i.e. approximations of the frequentist "
        "quantities. Variational Bayes tends to understate posterior uncertainty, so these intervals can be too narrow "
        "and p-values too small; read significance together with the conditional logistic regression below. " + (f"Warnings during fitting: {'; '.join(reg['mixed_warnings'])}." if reg["mixed_warnings"] else
                          "No warnings were raised during fitting.") + "\n")
    if reg["conditional"] is not None:
        add("**Robustness check: conditional logistic regression** (maximum likelihood; case intercepts conditioned out, "
            f"so only the {reg['conditional_informative_cases']} cases where the configurations disagree contribute):\n")
        add(markdown_table(reg["conditional"]))
        add("\n" + (f"Warnings during fitting: {'; '.join(reg['conditional_warnings'])}.\n" if reg["conditional_warnings"] else ""))
    else:
        add(f"Conditional logistic regression could not be estimated: {reg['conditional_error']}\n")

    add("### Pairwise configuration comparisons (supplementary)\n")
    pairs = rq2_pairwise_adjudication(dis, configs)
    add("Exact McNemar tests on the eligible disagreement cases shared by both configurations; effect size = difference "
        "in adjudication accuracy; Holm-Bonferroni across the 28 comparisons. Uncorrected p-values are not evidence on "
        "their own.\n")
    add(markdown_table(pd.DataFrame({
        "A": pairs["A"], "B": pairs["B"], "n": pairs["n"],
        "A only correct": pairs["A only correct"], "B only correct": pairs["B only correct"],
        "Δ adjudication (A−B)": pairs["diff"].map(signed_pct),
        "p": pairs["p"].map(pval), "p (Holm)": pairs["p (Holm)"].map(pval),
    })))

    add("\n### Flow classification metrics by judge configuration\n")
    flow_rows = [{"Judge configuration": c, **classification(g["final_verdict"], g["expected"])}
                 for c, g in df.groupby("judge_config")]
    flow = pd.DataFrame(flow_rows)
    figure_flow_rates(flow.rename(columns={"Judge configuration": "config"}), figures / "rq2_flow_fnr_fpr.png")
    add(f"![Flow FNR and FPR]({rel('rq2_flow_fnr_fpr.png')})\n")
    add("All evaluations of the development set under each judge configuration, pooled over the 12 "
        "(defense prompt, prosecution prompt) pairs.\n")
    flow["Pareto (FNR, FPR)"] = pareto_front(flow, "FNR", "FPR").map({True: "yes", False: ""})
    add(markdown_table(metrics_table(flow_rows, "Judge configuration").assign(**{"Pareto (FNR, FPR)": flow["Pareto (FNR, FPR)"]})))

    add("\n### Flow-level pairwise comparisons (supplementary)\n")
    for subset, rate in ((True, "FNR"), (False, "FPR")):
        t = rq2_pairwise_flow(df, configs, subset)
        add(f"**{'Correct' if subset else 'Buggy'}-code instances ({rate})**, exact McNemar, Holm across 28 comparisons:\n")
        add(markdown_table(pd.DataFrame({
            "A": t["A"], "B": t["B"], "n": t["n"],
            "A only correct": t["A only correct"], "B only correct": t["B only correct"],
            f"Δ{rate} (A−B)": t["diff"].map(signed_pct), "p": t["p"].map(pval), "p (Holm)": t["p (Holm)"].map(pval),
        })))
        add("")

    # ---------------- balanced accuracy of all combinations
    figure_combinations(df, figures / "all_combinations.png")
    add("## Balanced accuracy of all combinations\n")
    add(f"![All combinations]({rel('all_combinations.png')})\n")
    add("\n## Prompt selection\n")
    add("No configuration is selected automatically. Per the protocol, weigh together: adjudication accuracy, correction "
        "and regression rates, flow FNR and FPR, accuracy and balanced accuracy, and the trade-off between rejecting "
        "correct implementations (FNR) and accepting buggy ones (FPR). Rows marked *Pareto* in the tables above are not "
        "beaten on both FNR and FPR by any alternative, which makes them the candidates for that trade-off. All "
        "comparisons are exploratory, since selection is done on the development set.\n")
    return "\n".join(lines)


def main(results_dir: Path | None = None) -> None:
    results_dir = results_dir or (Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR)
    frames = load_results(results_dir)
    if not frames:
        print(f"No results found in {results_dir}")
        return
    parts = ["# Experiment I: prompt exploration and selection — results\n",
             "Generated by `Exp-I/analysis.py`. RQ1 compares the agents' prompts; RQ2 compares the judge configurations.\n"]
    for model, df in frames.items():
        print(f"Analysing {model}: {len(df)} flows")
        parts.append(model_report(model, df, results_dir))
    report = results_dir / "README.md"
    report.write_text("\n".join(parts), encoding="utf-8")
    print(f"Report written to {report}")


if __name__ == "__main__":
    main()

"""Analysis of Experiment 0. Writes, in the results folder:
    report.html  every analysis, with interactive charts (self-contained)
    README.md    the core summary and the reproduction of the paper's Fig. 3
    figures/<model>/fig3_reproduction.png   static version of the figure

Question: does the direct+explain prompt raise the FNR (correct code rejected) compared
with the direct prompt, as reported in the paper?

Positive class: correct code. FN: correct code rejected; FP: buggy code accepted.
Every prompt is compared on the same samples: a task is dropped from every prompt when
one of its samples is missing or got a reply without YES/NO under any prompt.

Run from the project root, after (or during) python Exp-0/main.py:
    python Exp-0/analysis.py [results_dir]
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.append(str(ROOT / "Exp-I"))  # for Exp-I's charts module

from main import load_module  # noqa: E402

A = load_module("exp1_analysis", ROOT / "Exp-I" / "analysis.py")  # shared statistics, formatting, HTML rendering
charts = A.charts

import matplotlib.pyplot as plt  # noqa: E402  (style set by Exp-I's analysis)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

RESULTS_DIR = HERE / "results"
ALPHA = 0.05
REFERENCE = "direct"  # the prompt the others are compared with
BENCHMARKS = {"humaneval": "HumanEval", "mbpp": "MBPP", "quixbugs": "QuixBugs"}
PROMPT_LABELS = {"direct": "Direct", "direct_explain": "Direct+Explain"}
PROMPT_COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
FN_COLOR, FP_COLOR = A.INK, "#ec4647"  # FN solid line (ink), FP dashed line (red slot)

# FN counts read from the paper's Fig. 3 (Direct, Direct+Explain), for a qualitative comparison.
PAPER_FN = {
    "GPT-4o": {"HumanEval": (43, 96), "MBPP": (184, 380), "QuixBugs": (14, 18)},
    "Llama-3.1-8B": {"HumanEval": (94, 142), "MBPP": (398, 470), "QuixBugs": (21, 35)},
}

pct, signed_pct, pval, p_is, holm, markdown_table = A.pct, A.signed_pct, A.pval, A.p_is, A.holm, A.markdown_table


def label(prompt: str) -> str:
    return PROMPT_LABELS.get(prompt, prompt)


# ================================================================ loading


def load_results(results_dir: Path) -> dict[str, pd.DataFrame]:
    """{model: one row per (prompt, sample)} from raw/<prompt>/<model>/results.jsonl."""
    frames: dict[str, list[pd.DataFrame]] = {}
    for path in sorted((results_dir / "raw").glob("*/*/results.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            frames.setdefault(path.parent.name, []).append(pd.DataFrame(rows).drop_duplicates("job_id", keep="last"))
    return {model: pd.concat(parts, ignore_index=True) for model, parts in frames.items()}


def common_samples(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Keep the tasks whose two samples have a parsed reply under every prompt. Returns the
    kept rows and one row per excluded task with the reason.
    """
    prompts = df["prompt"].unique()
    usable = df[df["parsed"]]
    complete = usable.groupby("task_id").apply(
        lambda g: all(((g["prompt"] == p).sum() == 2) for p in prompts), include_groups=False)
    kept = set(complete[complete].index)
    excluded = []
    for task in sorted(set(df["task_id"]) - kept):
        rows = df[df["task_id"] == task]
        reasons = [f"no YES/NO in the {label(p)} reply ({v})" for p, v in
                   rows.loc[~rows["parsed"], ["prompt", "variant"]].itertuples(index=False)]
        missing = [p for p in prompts if (rows["prompt"] == p).sum() < 2]
        reasons += [f"missing under {label(p)}" for p in missing]
        excluded.append({"Task": task, "Reason": "; ".join(reasons)})
    return df[df["task_id"].isin(kept)].copy(), pd.DataFrame(excluded, columns=["Task", "Reason"])


# ================================================================ metrics and tests


def wilson(k: int, n: int) -> tuple[float, float]:
    return proportion_confint(k, n, alpha=ALPHA, method="wilson") if n else (np.nan, np.nan)


def counts(df: pd.DataFrame) -> pd.DataFrame:
    """FN, FP, rates and Wilson CIs per prompt and benchmark (and overall)."""
    rows = []
    groups = [("Overall", df)] + [(BENCHMARKS.get(b, b), g) for b, g in df.groupby("source_dataset")]
    for bench, g in groups:
        for prompt, p in g.groupby("prompt"):
            m = A.classification(p["predicted_verdict"].astype(bool), p["expected_verdict"].astype(bool))
            rows.append({"Benchmark": bench, "prompt": prompt, "Prompt": label(prompt), **m,
                         "FNR CI": wilson(m["FN"], m["FN"] + m["TP"]), "FPR CI": wilson(m["FP"], m["FP"] + m["TN"])})
    return pd.DataFrame(rows)


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Each prompt against REFERENCE, on the same samples (exact McNemar):
      FNR (correct code): one-sided, H1 = the other prompt has a higher FNR (the paper's finding);
      FPR (buggy code): two-sided.
    Overall test, plus one test per benchmark with Holm-Bonferroni across the benchmarks.
    """
    rows = []
    for prompt in sorted(set(df["prompt"]) - {REFERENCE}):
        for metric, expected, alternative in (("FNR", True, "greater"), ("FPR", False, "two-sided")):
            groups = [("Overall", df)] + [(BENCHMARKS.get(b, b), g) for b, g in df.groupby("source_dataset")]
            for bench, g in groups:
                d = g[g["expected_verdict"] == expected]
                wide = d.pivot(index="job_id", columns="prompt", values="correct").astype(bool)
                ref, other = wide[REFERENCE].to_numpy(), wide[prompt].to_numpy()
                b = int((ref & ~other).sum())  # reference right, other wrong: an extra error of the other prompt
                c = int((~ref & other).sum())
                p = binomtest(b, b + c, 0.5, alternative=alternative).pvalue if b + c else 1.0
                rows.append({"Prompt": label(prompt), "Metric": metric, "Benchmark": bench, "n": len(wide),
                             "Reference rate": 1 - ref.mean(), "Prompt rate": 1 - other.mean(),
                             "Δ": (1 - other.mean()) - (1 - ref.mean()), "Only prompt wrong": b,
                             "Only reference wrong": c, "Test": "one-sided" if alternative == "greater" else "two-sided",
                             "p": p})
    t = pd.DataFrame(rows)
    t["p (Holm)"] = np.nan
    for _, idx in t[t["Benchmark"] != "Overall"].groupby(["Prompt", "Metric"]).groups.items():
        t.loc[idx, "p (Holm)"] = holm(t.loc[idx, "p"].tolist())
    overall = t["Benchmark"] == "Overall"
    t.loc[overall, "p (Holm)"] = t.loc[overall, "p"]
    return t


def tests_table(t: pd.DataFrame) -> str:
    def verdict(r) -> str:
        if r["p (Holm)"] >= ALPHA:
            return "No difference detected"
        if r["Metric"] == "FNR":
            return f"Higher FNR with {r['Prompt']}"
        return f"{'Higher' if r['Δ'] > 0 else 'Lower'} FPR with {r['Prompt']}"

    return markdown_table(pd.DataFrame({
        "Comparison": [f"{r['Prompt']} vs {label(REFERENCE)}" for _, r in t.iterrows()],
        "Metric": t["Metric"], "Benchmark": t["Benchmark"], "n": t["n"],
        label(REFERENCE): t["Reference rate"].map(pct), "Prompt": t["Prompt rate"].map(pct),
        "Δ (prompt − reference)": t["Δ"].map(signed_pct),
        "Only prompt wrong": t["Only prompt wrong"], "Only reference wrong": t["Only reference wrong"],
        "Test": t["Test"], "p": t["p"].map(pval), "p (Holm)": t["p (Holm)"].map(pval),
        "Verdict (α = 0.05)": [verdict(r) for _, r in t.iterrows()],
    }))


def counts_table(c: pd.DataFrame) -> str:
    return markdown_table(pd.DataFrame({
        "Benchmark": c["Benchmark"], "Prompt": c["Prompt"], "Samples": c["n"],
        "FN": c["FN"], "FP": c["FP"],
        "FNR [95% CI]": [f"{pct(r['FNR'])} [{pct(r['FNR CI'][0])}, {pct(r['FNR CI'][1])}]" for _, r in c.iterrows()],
        "FPR [95% CI]": [f"{pct(r['FPR'])} [{pct(r['FPR CI'][0])}, {pct(r['FPR CI'][1])}]" for _, r in c.iterrows()],
        "Accuracy": c["Accuracy"].map(pct), "Balanced accuracy": c["Balanced accuracy"].map(pct),
    }))


# ================================================================ figures


def ordered_prompts(prompts) -> list[str]:
    known = [p for p in PROMPT_LABELS if p in prompts]
    return known + sorted(set(prompts) - set(known))


def figure_fig3(c: pd.DataFrame, model: str, path: Path) -> None:
    """The paper's Fig. 3 for one model: FN counts as bars, FN (solid) and FP (dashed) as lines."""
    per_bench = c[c["Benchmark"] != "Overall"]
    benches = [b for b in BENCHMARKS.values() if b in set(per_bench["Benchmark"])]
    prompts = ordered_prompts(per_bench["prompt"].unique())
    width = 0.8 / len(prompts)
    fig, ax = plt.subplots(figsize=(3.2 * len(benches) + 1.5, 4.6))
    xs_all, fn_all, fp_all = [], [], []
    for i, bench in enumerate(benches):
        xs, fns, fps = [], [], []
        for j, prompt in enumerate(prompts):
            row = per_bench[(per_bench["Benchmark"] == bench) & (per_bench["prompt"] == prompt)].iloc[0]
            x = i + (j - (len(prompts) - 1) / 2) * width
            ax.bar(x, row["FN"], width * 0.92, color=PROMPT_COLORS[j], label=label(prompt) if i == 0 else None,
                   edgecolor="white", linewidth=1, zorder=2)
            ax.annotate(str(row["FN"]), (x, row["FN"]), xytext=(0, 4), textcoords="offset points", ha="center",
                        fontsize=8, color=A.INK)
            ax.annotate(str(row["FP"]), (x, row["FP"]), xytext=(0, 5), textcoords="offset points", ha="center",
                        fontsize=8, color=FP_COLOR)
            xs.append(x), fns.append(row["FN"]), fps.append(row["FP"])
        ax.plot(xs, fns, color=FN_COLOR, linewidth=1.6, marker="o", markersize=5, zorder=3,
                label="FN (solid)" if i == 0 else None)
        ax.plot(xs, fps, color=FP_COLOR, linewidth=1.6, linestyle="--", marker="o", markersize=5, zorder=3,
                label="FP (dashed)" if i == 0 else None)
    ax.set_xticks(range(len(benches)), benches)
    ax.set_ylabel("Count")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(per_bench["FN"].max(), per_bench["FP"].max(), 1) * 1.15)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(prompts) + 2)
    ax.set_title(model, fontsize=11, color=A.INK, pad=30)
    fig.savefig(path)
    plt.close(fig)


def chart_fig3(c: pd.DataFrame, model: str) -> go.Figure:
    per_bench = c[c["Benchmark"] != "Overall"]
    benches = [b for b in BENCHMARKS.values() if b in set(per_bench["Benchmark"])]
    prompts = ordered_prompts(per_bench["prompt"].unique())
    fig = go.Figure()
    for j, prompt in enumerate(prompts):
        part = per_bench[per_bench["prompt"] == prompt].set_index("Benchmark").loc[benches]
        custom = np.stack([part["FN"], part["FN"] + part["TP"], part["FNR"].map(pct), part["FP"],
                           part["FP"] + part["TN"], part["FPR"].map(pct)], axis=-1)
        fig.add_trace(go.Bar(
            x=benches, y=part["FN"], name=label(prompt), marker={"color": PROMPT_COLORS[j], "line": {"width": 0}},
            text=part["FN"], textposition="outside", offsetgroup=prompt, customdata=custom,
            hovertemplate=(f"<b>%{{x}} · {label(prompt)}</b><br>FN %{{customdata[0]}} / %{{customdata[1]}} correct "
                           "samples (FNR %{customdata[2]})<br>FP %{customdata[3]} / %{customdata[4]} buggy samples "
                           "(FPR %{customdata[5]})<extra></extra>"),
        ))
        fig.add_trace(go.Scatter(
            x=benches, y=part["FP"], name="FP (buggy code accepted)", legendgroup="fp", showlegend=j == 0,
            mode="markers+text", text=part["FP"],
            textposition="top center", textfont={"color": FP_COLOR, "size": 11}, offsetgroup=prompt,
            marker={"symbol": "diamond", "size": 9, "color": FP_COLOR, "line": {"width": 1.5, "color": "white"}},
            customdata=custom, hovertemplate=(f"<b>%{{x}} · {label(prompt)}</b><br>FP %{{customdata[3]}} / "
                                              "%{customdata[4]} buggy samples (FPR %{customdata[5]})<extra></extra>"),
        ))
    charts.style(fig, f"{model}: FN counts (bars) and FP counts (red diamonds) per benchmark", 470)
    fig.update_layout(barmode="group", bargap=0.3, scattermode="group")
    fig.update_yaxes(title="Count", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def chart_rates(c: pd.DataFrame) -> go.Figure:
    """FNR and FPR of every prompt, per benchmark and overall, with Wilson CIs."""
    benches = ["Overall"] + [b for b in BENCHMARKS.values() if b in set(c["Benchmark"])]
    prompts = ordered_prompts(c["prompt"].unique())
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=["FNR (correct code rejected)", "FPR (buggy code accepted)"])
    for col, metric in enumerate(("FNR", "FPR"), start=1):
        for j, prompt in enumerate(prompts):
            part = c[c["prompt"] == prompt].set_index("Benchmark").loc[benches]
            low = part[f"{metric} CI"].map(lambda ci: ci[0])
            high = part[f"{metric} CI"].map(lambda ci: ci[1])
            fig.add_trace(go.Scatter(
                x=part[metric], y=[f"{b}" for b in benches], mode="markers", name=label(prompt), legendgroup=prompt,
                showlegend=col == 1, marker={**charts.MARKER, "color": PROMPT_COLORS[j]},
                error_x={"type": "data", "array": (high - part[metric]).to_numpy(),
                         "arrayminus": (part[metric] - low).to_numpy(), "thickness": 1.5, "width": 0,
                         "color": PROMPT_COLORS[j]},
                customdata=np.stack([low.map(pct), high.map(pct)], axis=-1),
                hovertemplate=f"<b>%{{y}} · {label(prompt)}</b><br>{metric} %{{x:.4f}} "
                              "[%{customdata[0]}, %{customdata[1]}]<extra></extra>",
            ), row=1, col=col)
        fig.update_xaxes(rangemode="tozero", row=1, col=col)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    charts.style(fig, "FNR and FPR by prompt (Wilson 95% CI)", 380)
    fig.update_layout(legend={"y": 1.15}, margin={"t": 120})
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": charts.INK})
    return fig


# ================================================================ report


def model_report(model: str, df: pd.DataFrame, results_dir: Path) -> tuple[str, str]:
    lines, core = [], []
    add = lines.append
    figures = results_dir / "figures" / model
    figures.mkdir(parents=True, exist_ok=True)

    raw = df
    df, excluded = common_samples(df)
    prompts = ordered_prompts(raw["prompt"].unique())
    c = counts(df)
    tests = paired_tests(df) if REFERENCE in prompts and len(prompts) > 1 else pd.DataFrame()
    figure_fig3(c, model, figures / "fig3_reproduction.png")

    unparsed = raw.groupby("prompt")["parsed"].apply(lambda s: int((~s).sum()))
    overview = markdown_table(pd.DataFrame([
        {"": "Prompts", "Value": ", ".join(label(p) for p in prompts)},
        {"": "Tasks with at least one result", "Value": raw["task_id"].nunique()},
        {"": "Replies without YES/NO (per prompt)", "Value": ", ".join(f"{label(p)} {unparsed.get(p, 0)}" for p in prompts)},
        {"": "Tasks excluded (missing or unparsed sample under some prompt)", "Value": len(excluded)},
        {"": "Tasks analysed (same under every prompt)", "Value": df["task_id"].nunique()},
        {"": "Samples per prompt (correct / buggy)",
         "Value": f"{df['job_id'].nunique()} ({int(df[df['expected_verdict']]['job_id'].nunique())} / "
                  f"{int(df[~df['expected_verdict'].astype(bool)]['job_id'].nunique())})"},
    ]))
    add(f"## Model: `{model}`\n")
    add("### Run overview\n")
    add(overview)
    if len(excluded):
        add("\nExcluded tasks (both samples dropped under every prompt):\n")
        add(markdown_table(excluded))
    add("")

    add("### Reproduction of the paper's Fig. 3\n")
    add("Absolute FN counts (bars) and FP counts per benchmark and prompt, as in the paper's Fig. 3. Hover for the "
        "denominators and rates.\n")
    add(A.chart(chart_fig3(c, model)))
    add("### FN and FP counts and rates\n")
    add(A.chart(chart_rates(c)))
    add(counts_table(c))
    add("")

    core.append(f"## Model: `{model}`\n")
    core.append(f"{df['task_id'].nunique()} tasks × 2 samples under every prompt"
                + (f"; {len(excluded)} task(s) excluded (missing or no YES/NO in a reply, see report.html)."
                   if len(excluded) else ".") + "\n")
    core.append(f"![Fig. 3 reproduction](figures/{model}/fig3_reproduction.png)\n")
    core.append(counts_table(c[c["Benchmark"] != "Overall"].sort_values(["Benchmark", "prompt"])) + "\n")

    if len(tests):
        add("### Does explaining raise the FNR?\n")
        add(f"Each prompt is compared with {label(REFERENCE)} on the same samples (exact McNemar). FNR, on correct "
            "code: one-sided test of the paper's finding (the other prompt rejects more correct code). FPR, on buggy "
            "code: two-sided. Per-benchmark tests are Holm-Bonferroni corrected across the benchmarks; the overall "
            "test is the primary one. α = 0.05.\n")
        add(tests_table(tests))
        add("")
        overall = tests[(tests["Benchmark"] == "Overall") & (tests["Metric"] == "FNR")]
        core.append("### Does explaining raise the FNR?\n")
        for _, r in overall.iterrows():
            supported = r["p"] < ALPHA
            core.append(
                f"**{'Yes' if supported else 'No'}** for {r['Prompt']} vs {label(REFERENCE)}: overall FNR "
                f"{pct(r['Reference rate'])} → {pct(r['Prompt rate'])} (Δ {signed_pct(r['Δ'])}, n = {r['n']} correct "
                f"samples), exact one-sided McNemar {p_is(r['p'])}"
                + (" — the paper's finding is reproduced." if supported else " — the paper's finding is not reproduced.")
                + "\n")
        core.append(tests_table(tests) + "\n")

    paper_rows = [{"Model (paper)": m, "Benchmark": b, "FN Direct": d, "FN Direct+Explain": e, "Change": f"{e - d:+d}"}
                  for m, benches in PAPER_FN.items() for b, (d, e) in benches.items()]
    paper = markdown_table(pd.DataFrame(paper_rows))
    add("### For comparison: the paper's FN counts (Fig. 3)\n")
    add("Read from the paper's figure (its models and dataset versions differ from ours, so compare directions, not "
        "counts).\n")
    add(paper)
    add("")
    core.append("**Paper (Fig. 3), for comparison** — compare directions, not counts (other models and dataset versions):\n")
    core.append(paper + "\n")
    return "\n".join(lines), "\n".join(core)


def main(results_dir: Path | None = None) -> None:
    results_dir = results_dir or (Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR)
    models = load_results(results_dir)
    if not models:
        print(f"No results found in {results_dir}")
        return
    A.CHARTS.clear()
    title = "Experiment 0: reproducing the paper's direct vs direct+explain comparison"
    intro = ("Every prompt is asked once per sample of `data/processed/full_dataset.jsonl` (each task: its correct and "
             "its buggy solution). Built as in the paper's code: requirement = the task's text, code = declaration + "
             "solution; the prediction is the first YES/NO of the reply. Positive class = correct code: FN = correct "
             "code rejected, FP = buggy code accepted. Rates are proportions rounded to 4 decimals.\n")
    full = [f"# {title} — full analysis\n", "Generated by `Exp-0/analysis.py`. The core summary is in `README.md`.\n",
            intro, A.SIGNIFICANCE_NOTE + "\n"]
    summary = [f"# {title} — summary\n",
               "Generated by `Exp-0/analysis.py`. Interactive charts and every table are in "
               "**[report.html](report.html)**; open it in a browser.\n", intro, A.SIGNIFICANCE_NOTE + "\n"]
    for model, df in models.items():
        print(f"Analysing {model}: {len(df)} replies")
        model_full, model_summary = model_report(model, df, results_dir)
        full.append(model_full)
        summary.append(model_summary)
    (results_dir / "README.md").write_text("\n".join(summary), encoding="utf-8")
    (results_dir / "report.html").write_text(A.render_html("\n".join(full), title, results_dir), encoding="utf-8")
    print(f"Summary written to {results_dir / 'README.md'}")
    print(f"Full report written to {results_dir / 'report.html'}")


if __name__ == "__main__":
    main()

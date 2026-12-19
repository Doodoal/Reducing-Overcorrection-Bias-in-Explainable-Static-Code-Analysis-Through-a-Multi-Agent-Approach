"""Baseline vs winner: a focused analysis of two Experiment I combinations, on Exp-I results only.

    Baseline combination: D baseline · P baseline · J Direct QA · Defense first · Unaware
    Winner combination:   D evidence_based · P structured_reasoning · J Direct QA · Prosecution first · Aware
                          (the combination selected in Exp-I and evaluated in Exp-II, see Exp-II/config.py)

The research questions of the project are answered with the baseline combination as the
reference and the winner combination as the candidate improvement:
    RQ1  agent prompts:      baseline prompt vs winner prompt, for each agent
    RQ2  judge strategy:     baseline judge configuration vs winner judge configuration,
                             with the agent pair held fixed (both pairs are in Exp-I)
    RQ3  multi-agent flow:   the flow vs its own agents, in each combination, and the
                             winner flow vs the baseline agents
A supplementary attribution swaps one factor at a time between the two combinations
(all 16 such combinations were run in Exp-I), to show where the improvement comes from.

Writes, in results/:
    report.html  every analysis, with interactive charts (self-contained)
    README.md    the core summary, linking to report.html

Positive class: correct code. FNR = correct code rejected, FPR = buggy code accepted.
Every comparison is paired (same instances): exact two-sided McNemar, Holm-Bonferroni
within each research question, α = 0.05. Rate CIs: exact (Clopper-Pearson) 95%, as in Exp-I.

Run from the project root:
    python Exp-I/baseline_winner_comparison/analysis.py
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP1 = HERE.parent
ROOT = EXP1.parent
sys.path.append(str(EXP1))  # Exp-I's analysis imports its charts module


def load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


A = load_module("exp1_analysis", EXP1 / "analysis.py")  # shared loading, statistics, formatting, HTML
charts = A.charts

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

RESULTS_DIR = HERE / "results"
ALPHA = 0.05

# Combination key: (defense prompt, prosecution prompt, judge prompt, order, awareness), as in Exp-I.
BASELINE = A.BASELINE_COMBINATION
WINNER = ("evidence_based", "structured_reasoning", "direct_qa", "prosecution_first", True)
CONFIGS = {"Baseline": BASELINE, "Winner": WINNER}
COLORS = {"Baseline": charts.SERIES[0], "Winner": charts.SERIES[1]}  # validated categorical slots 1 and 2

FACTORS = [  # (name, position in the key) of every factor that differs between the two combinations
    ("Defense prompt", 0), ("Prosecution prompt", 1), ("Judge order", 3), ("Judge bias awareness", 4),
]

pct, signed_pct, pval, p_is, holm, markdown_table, classification = (
    A.pct, A.signed_pct, A.pval, A.p_is, A.holm, A.markdown_table, A.classification)
chart = A.chart


# ================================================================ data


def load(results_dir: Path) -> dict[str, tuple[dict, list[str]]]:
    """{model: ({combination key: one row per evaluation, indexed by job}, excluded tasks)}."""
    out = {}
    for model, df in A.load_results(results_dir).items():
        df, excluded = A.common_tasks(df)  # same 210-task set as the Exp-I report
        combos = {key: g.set_index("job_id").sort_index() for key, g in df.groupby(A.COMBINATION_KEYS)}
        out[model] = (combos, excluded)
    return out


def describe(key: tuple) -> str:
    aware = "Aware" if key[4] else "Unaware"
    return (f"D: {key[0]} · P: {key[1]} · J: {A.TECHNIQUE_LABELS[key[2]]} · "
            f"{A.ORDER_LABELS[key[3]]} · {aware}")


def judge_label(key: tuple) -> str:
    return f"{A.TECHNIQUE_LABELS[key[2]]} · {A.ORDER_LABELS[key[3]]} · {'Aware' if key[4] else 'Unaware'}"


SYSTEM_COLUMNS = {"Defense": "defense", "Prosecution": "prosecution", "Flow": "final"}


def verdicts(d: pd.DataFrame, system: str) -> pd.Series:
    return d[f"{SYSTEM_COLUMNS[system]}_verdict"].astype(bool)


def correct(d: pd.DataFrame, system: str) -> pd.Series:
    return verdicts(d, system) == d["expected"].astype(bool)


# ================================================================ statistics


def rate(k: int, n: int) -> dict:
    low, high = A.exact_ci(k, n)
    return {"k": int(k), "n": int(n), "rate": k / n if n else np.nan, "low": low, "high": high}


def fmt_rate(r: dict) -> str:
    return f"{pct(r['rate'])} [{pct(r['low'])}, {pct(r['high'])}] ({r['k']}/{r['n']})" if r["n"] else "– (0/0)"


def error_rates(d: pd.DataFrame, system: str) -> dict:
    m = classification(verdicts(d, system), d["expected"])
    return {**m, "FNR r": rate(m["FN"], m["FN"] + m["TP"]), "FPR r": rate(m["FP"], m["FP"] + m["TN"])}


def compare(ref_ok: pd.Series, new_ok: pd.Series) -> dict:
    """Paired comparison of the candidate (new) with the reference on the same instances."""
    ref_ok, new_ok = ref_ok.to_numpy(bool), new_ok.to_numpy(bool)
    broke, fixed, p = A.mcnemar_exact(ref_ok, new_ok)  # ref right & new wrong, ref wrong & new right
    return {"n": len(ref_ok), "ref": 1 - ref_ok.mean(), "new": 1 - new_ok.mean(),
            "delta": ref_ok.mean() - new_ok.mean(), "fixed": fixed, "broke": broke, "p": p}


def finish_tests(rows: list[dict]) -> pd.DataFrame:
    t = pd.DataFrame(rows)
    t["p (Holm)"] = holm(t["p"].tolist())
    t["Verdict"] = [
        ("Improvement" if d < 0 else "Degradation") if p < ALPHA else "No significant difference"
        for d, p in zip(t["delta"], t["p (Holm)"])]
    return t


def tests_table(t: pd.DataFrame, ref: str = "Reference", new: str = "Candidate") -> str:
    return markdown_table(pd.DataFrame({
        "Comparison": t["Comparison"], "Rate": t["Metric"], "n": t["n"],
        ref: t["ref"].map(pct), new: t["new"].map(pct), "Δ (candidate − reference)": t["delta"].map(signed_pct),
        "Fixed (ref wrong → cand right)": t["fixed"], "Broken (ref right → cand wrong)": t["broke"],
        "p (exact McNemar)": t["p"].map(pval), "p (Holm)": t["p (Holm)"].map(pval),
        "Verdict (α = 0.05)": t["Verdict"],
    }))


def subset(d: pd.DataFrame, metric: str) -> pd.DataFrame:
    return d[d["expected"].astype(bool) == (metric == "FNR")]


def paired_test(label: str, metric: str, ref_d: pd.DataFrame, ref_sys: str, new_d: pd.DataFrame, new_sys: str) -> dict:
    r, n = subset(ref_d, metric), subset(new_d, metric)
    n = n.loc[r.index]
    return {"Comparison": label, "Metric": metric, **compare(correct(r, ref_sys), correct(n, new_sys))}


# ================================================================ charts


def top_band(fig: go.Figure, height: int) -> None:
    """Title, then legend, then the plot, at fixed pixel offsets from the top (independent of chart height)."""
    fig.update_layout(title={"yref": "container", "y": 1 - 14 / height, "yanchor": "top"},
                      legend={"yref": "container", "y": 1 - 52 / height, "yanchor": "top"}, margin={"t": 125})


def dot_chart(points: list[dict], rows: list[str], groups: list[str], colors: dict, title: str) -> go.Figure:
    """Error rates with exact 95% CIs: one row per item, one colour per group, FNR and FPR side by side."""
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=["FNR (correct code rejected)", "FPR (buggy code accepted)"])
    offsets = np.linspace(-0.17, 0.17, len(groups)) if len(groups) > 1 else [0.0]
    for col, metric in enumerate(("FNR", "FPR"), start=1):
        limit = 0.05
        for gi, group in enumerate(groups):
            pts = [p for p in points if p["group"] == group and p["metric"] == metric]
            if not pts:
                continue
            r = pd.DataFrame([p["r"] for p in pts])
            limit = max(limit, float(r["high"].max()) * 1.08)
            custom = np.stack([[p["row"] for p in pts], [group] * len(pts), r["rate"].map(pct), r["low"].map(pct),
                               r["high"].map(pct), r["k"].astype(str) + " / " + r["n"].astype(str)], axis=-1)
            fig.add_trace(go.Scatter(
                x=r["rate"], y=[rows.index(p["row"]) + offsets[gi] for p in pts], mode="markers", name=group,
                legendgroup=group, showlegend=col == 1, customdata=custom,
                marker={**charts.MARKER, "color": colors[group]},
                error_x={"type": "data", "array": (r["high"] - r["rate"]).to_numpy(),
                         "arrayminus": (r["rate"] - r["low"]).to_numpy(), "thickness": 1.5, "width": 0,
                         "color": colors[group]},
                hovertemplate=(f"<b>%{{customdata[0]}}</b> · %{{customdata[1]}}<br>{metric} %{{customdata[2]}} "
                               "[%{customdata[3]}, %{customdata[4]}] (exact 95%)<br>%{customdata[5]}<extra></extra>"),
            ), row=1, col=col)
        fig.update_xaxes(range=[-0.005, limit], row=1, col=col)
    fig.update_yaxes(tickvals=list(range(len(rows))), ticktext=rows, range=[len(rows) - 0.5, -0.5], showgrid=False)
    height = 170 + 60 * len(rows)
    charts.style(fig, title, height)
    top_band(fig, height)
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": charts.INK})
    return fig


def attribution_chart(t: pd.DataFrame, base_fnr: float, win_fnr: float) -> go.Figure:
    fig = go.Figure()
    for direction, color in (("Added to baseline", COLORS["Baseline"]), ("Removed from winner", COLORS["Winner"])):
        part = t[t["Direction"] == direction]
        fig.add_trace(go.Scatter(
            x=part["new"], y=part["Factor"], mode="markers", name=direction,
            marker={**charts.MARKER, "color": color},
            customdata=np.stack([part["Factor"], part["Change"], part["new"].map(pct), part["delta"].map(signed_pct),
                                 part["p (Holm)"].map(pval)], axis=-1),
            hovertemplate=("<b>%{customdata[0]}</b>: %{customdata[1]}<br>FNR %{customdata[2]} "
                           "(Δ %{customdata[3]}, p Holm %{customdata[4]})<extra></extra>"),
        ))
    for value, name, color in ((base_fnr, "Baseline", COLORS["Baseline"]), (win_fnr, "Winner", COLORS["Winner"])):
        fig.add_vline(x=value, line={"color": color, "dash": "dash", "width": 1},
                      annotation={"text": f"{name} {pct(value)}", "font": {"color": charts.INK_2, "size": 11}})
    charts.style(fig, "Flow FNR after changing one factor (dashed: the two combinations)", 400)
    top_band(fig, 400)
    fig.update_xaxes(title="Flow FNR", rangemode="tozero")
    fig.update_yaxes(range=[len(FACTORS) - 0.5, -0.9], showgrid=False)  # headroom above row 1 for the line labels
    return fig


# ================================================================ report


def model_report(model: str, combos: dict, excluded: list[str]) -> tuple[str, str]:
    lines, core = [], []
    add = lines.append
    base, win = combos[BASELINE], combos[WINNER]
    win = win.loc[base.index]
    n_tasks = base.index.str.split("::").str[0].nunique()

    # ---------------- setup
    add(f"## Model: `{model}`\n")
    add("### The two combinations\n")
    add(markdown_table(pd.DataFrame({
        "Component": ["Defense prompt", "Prosecution prompt", "Judge prompt", "Judge order", "Judge bias awareness"],
        "Baseline": [BASELINE[0], BASELINE[1], A.TECHNIQUE_LABELS[BASELINE[2]], A.ORDER_LABELS[BASELINE[3]],
                     "Aware" if BASELINE[4] else "Unaware"],
        "Winner": [WINNER[0], WINNER[1], A.TECHNIQUE_LABELS[WINNER[2]], A.ORDER_LABELS[WINNER[3]],
                   "Aware" if WINNER[4] else "Unaware"],
        "Changed": ["yes" if BASELINE[i] != WINNER[i] else "no" for i in range(5)],
    })))
    add(f"\nData: the Exp-I development set, restricted (as in the Exp-I report) to the **{n_tasks} tasks × 2 "
        f"solutions = {len(base)} evaluations** that are complete in all 96 combinations; {len(excluded)} task(s) "
        f"excluded ({', '.join(f'`{t}`' for t in excluded)}). Both combinations are compared on exactly the same "
        "instances. Exp-I caches agent replies, so an agent with the same prompt gives the same verdict in every "
        "combination: only the judge decision differs between combinations that share both agent prompts.\n")
    add("> **Selection caveat.** The winner was chosen on these same data (lowest FNR among 96 combinations), so its "
        "advantage over the baseline is an optimistic, in-sample estimate. This analysis explains *why* the winner "
        "won on the development set. It does not replace an out-of-sample evaluation.\n")
    core.append(f"## Model: `{model}`\n")
    core.append(f"{n_tasks} development tasks × 2 solutions = **{len(base)} paired evaluations** (the Exp-I task set).\n")

    # ---------------- headline
    flow_rows = [{"Combination": name, **error_rates(combos[key].loc[base.index], "Flow")} for name, key in CONFIGS.items()]
    headline = finish_tests([paired_test("Winner flow vs baseline flow", m, base, "Flow", win, "Flow")
                             for m in ("FNR", "FPR")])
    flow_table = markdown_table(pd.concat([
        A.metrics_table(flow_rows, "Combination"),
        pd.DataFrame({"FNR 95% CI": [f"[{pct(r['FNR r']['low'])}, {pct(r['FNR r']['high'])}]" for r in flow_rows],
                      "FPR 95% CI": [f"[{pct(r['FPR r']['low'])}, {pct(r['FPR r']['high'])}]" for r in flow_rows],
                      "Judge calls": [int(combos[k]["judge_invoked"].sum()) for k in CONFIGS.values()]}),
    ], axis=1))
    add("## Headline: baseline flow vs winner flow\n")
    add(flow_table)
    add("\nPaired tests of the winner flow against the baseline flow (exact two-sided McNemar, Holm across the two "
        "rates). *Fixed* = instances the baseline got wrong and the winner got right; *Broken* = the reverse.\n")
    add(tests_table(headline, "Baseline", "Winner"))
    add("")
    core.append("### Headline: baseline flow vs winner flow\n")
    core.append(flow_table + "\n")
    core.append(tests_table(headline, "Baseline", "Winner") + "\n")

    # ---------------- RQ1 agents
    add("## RQ1: agent prompts\n")
    add("*How do different prompting techniques influence the FNR and FPR of individual agents?* Each agent is "
        "compared with itself: the baseline combination's prompt (reference) against the winner combination's "
        "prompt (candidate). Exact two-sided McNemar, Holm across the four tests.\n")
    rq1_points, rq1_rows, rq1_tests = [], [], []
    for agent in ("Defense", "Prosecution"):
        position = 0 if agent == "Defense" else 1
        changed = int((verdicts(base, agent) != verdicts(win, agent)).sum())
        for name, d, key in (("Baseline", base, BASELINE), ("Winner", win, WINNER)):
            m = error_rates(d, agent)
            rq1_rows.append({"Agent": agent, "Combination": name, "Prompt": key[position], **m})
            for metric in ("FNR", "FPR"):
                rq1_points.append({"row": agent, "group": name, "metric": metric, "r": m[f"{metric} r"]})
        for metric in ("FNR", "FPR"):
            rq1_tests.append(paired_test(f"{agent}: {BASELINE[position]} → {WINNER[position]}", metric,
                                         base, agent, win, agent) | {"changed": changed})
    rq1 = finish_tests(rq1_tests)
    rq1_metrics = pd.DataFrame(rq1_rows)
    rq1_table = markdown_table(pd.DataFrame({
        "Agent": rq1_metrics["Agent"], "Combination": rq1_metrics["Combination"], "Prompt": rq1_metrics["Prompt"],
        "FNR [95% CI] (FN/correct)": rq1_metrics["FNR r"].map(fmt_rate),
        "FPR [95% CI] (FP/buggy)": rq1_metrics["FPR r"].map(fmt_rate),
        "Accuracy": rq1_metrics["Accuracy"].map(pct), "Balanced accuracy": rq1_metrics["Balanced accuracy"].map(pct),
    }))
    add(chart(dot_chart(rq1_points, ["Defense", "Prosecution"], list(CONFIGS), COLORS,
                        "RQ1: each agent under the baseline and the winner prompt (exact 95% CI)")))
    add(rq1_table)
    add("")
    add(tests_table(rq1, "Baseline prompt", "Winner prompt"))
    add("")
    for agent in ("Defense", "Prosecution"):
        n_changed = int(rq1.loc[rq1["Comparison"].str.startswith(agent), "changed"].iloc[0])
        add(f"- {agent}: the two prompts give a different verdict on {n_changed} of {len(base)} evaluations.")
    add("")
    core.append("### RQ1: agent prompts (baseline prompt → winner prompt)\n")
    core.append(rq1_table + "\n")
    core.append(tests_table(rq1, "Baseline prompt", "Winner prompt") + "\n")

    # ---------------- RQ2 judge
    add("## RQ2: judge prompting strategy\n")
    add("*How do different judge prompting strategies influence the FNR and FPR of the multi-agent flow?* The two "
        f"combinations use the same judge technique (Direct QA) but differ in order and bias awareness: baseline judge "
        f"= **{judge_label(BASELINE)}**, winner judge = **{judge_label(WINNER)}**. Comparing the two flows directly "
        "would mix the judge with the agents (different agents produce different disagreements), so the judge is "
        "compared with the **agent pair held fixed**, under the baseline agents and under the winner agents. All four "
        "combinations are in Exp-I. The intermediate judges (order changed only, awareness changed only) are shown "
        "for context.\n")
    pairs = {"Baseline agents": BASELINE[:2], "Winner agents": WINNER[:2]}
    judge_keys = [(BASELINE[2], o, a) for o, a in
                  ((BASELINE[3], BASELINE[4]), (WINNER[3], BASELINE[4]), (BASELINE[3], WINNER[4]), (WINNER[3], WINNER[4]))]
    role = {judge_keys[0]: "Baseline judge", judge_keys[1]: "Order changed only",
            judge_keys[2]: "Awareness changed only", judge_keys[3]: "Winner judge"}
    rq2_rows, rq2_points, rq2_tests = [], [], []
    for pair_name, agents in pairs.items():
        for jk in judge_keys:
            key = (*agents, *jk)
            d = combos[key].loc[base.index]
            dis = d[d["defense_verdict"] != d["prosecution_verdict"]]
            m = error_rates(d, "Flow")
            rq2_rows.append({"Agents": pair_name, "Judge": f"{role[jk]}: {judge_label(key)}", "Disagreements": len(dis),
                             "Adjudication": rate(int(dis["correct"].sum()), len(dis)), **m})
            for metric in ("FNR", "FPR"):
                rq2_points.append({"row": role[jk], "group": pair_name, "metric": metric, "r": m[f"{metric} r"]})
        ref = combos[(*agents, *judge_keys[0])].loc[base.index]
        new = combos[(*agents, *judge_keys[3])].loc[base.index]
        for metric in ("FNR", "FPR"):
            rq2_tests.append(paired_test(f"{pair_name}: baseline judge → winner judge", metric, ref, "Flow", new, "Flow"))
        dis_mask = ref["defense_verdict"] != ref["prosecution_verdict"]
        rq2_tests.append({"Comparison": f"{pair_name}: baseline judge → winner judge", "Metric": "Adjudication error",
                          **compare(ref.loc[dis_mask, "correct"], new.loc[dis_mask, "correct"])})
    rq2 = finish_tests(rq2_tests)
    rq2_metrics = pd.DataFrame(rq2_rows)
    rq2_table = markdown_table(pd.DataFrame({
        "Agents": rq2_metrics["Agents"], "Judge configuration": rq2_metrics["Judge"],
        "Disagreements": rq2_metrics["Disagreements"],
        "Adjudication accuracy [95% CI]": rq2_metrics["Adjudication"].map(fmt_rate),
        "Flow FNR [95% CI]": rq2_metrics["FNR r"].map(fmt_rate), "Flow FPR [95% CI]": rq2_metrics["FPR r"].map(fmt_rate),
    }))
    pair_colors = {"Baseline agents": COLORS["Baseline"], "Winner agents": COLORS["Winner"]}
    add(chart(dot_chart(rq2_points, [role[k] for k in judge_keys], list(pairs), pair_colors,
                        "RQ2: flow error rates per judge configuration, agent pair held fixed (exact 95% CI)")))
    add(rq2_table)
    add("\nPaired tests, baseline judge (reference) vs winner judge (candidate), same agent pair. Flow FNR / FPR on "
        "correct / buggy code; adjudication error on the agents' disagreements (identical for both judges, because "
        "the agent verdicts are the same). Exact two-sided McNemar, Holm across the six tests.\n")
    add(tests_table(rq2, "Baseline judge", "Winner judge"))
    add("")

    # who the judge sides with
    add("### Whom does the judge side with?\n")
    add("Verdicts are binary, so on every disagreement exactly one agent is right. The table splits each combination's "
        "disagreements by code type and by which agent accepted the code; *Judge right* counts the cases where the "
        "judge sided with the correct agent. On correct code, a disagreement means one agent overcorrected.\n")
    side_rows = []
    for name, key in CONFIGS.items():
        d = combos[key].loc[base.index]
        for expected, code in ((True, "Correct code"), (False, "Buggy code")):
            for accepter, rejecter in (("defense", "prosecution"), ("prosecution", "defense")):
                part = d[(d["expected"].astype(bool) == expected) & d[f"{accepter}_verdict"].astype(bool)
                         & ~d[f"{rejecter}_verdict"].astype(bool)]
                right_agent = accepter if expected else rejecter
                side_rows.append({"Combination": name, "Code": code,
                                  "Disagreement": f"{accepter} accepts, {rejecter} rejects",
                                  "Correct agent": right_agent, "Cases": len(part),
                                  "Judge right": fmt_rate(rate(int(part["correct"].sum()), len(part)))})
    side_table = markdown_table(pd.DataFrame(side_rows))
    add(side_table)
    add(f"\nIn the winner, the bias-awareness note tells the judge that **Agent A (the prosecution) tends to "
        "overcorrect**. With the structured-reasoning prompt, though, the prosecution is the agent with the lower FNR "
        "(RQ1). On correct code it is mostly the defense that rejects. Look at the *correct code, prosecution accepts, "
        "defense rejects* row: every judge error there adds a false negative the prosecution alone would not have "
        "made.\n")
    core.append("### RQ2: judge strategy (agent pair held fixed)\n")
    core.append(rq2_table + "\n")
    core.append(tests_table(rq2, "Baseline judge", "Winner judge") + "\n")
    core.append("Whom the judge sides with on disagreements:\n")
    core.append(side_table + "\n")

    # ---------------- RQ3 flow vs agents
    add("## RQ3: does the multi-agent flow improve FNR and FPR?\n")
    add("*Does the multi-agent flow improve performance in terms of FNR and FPR?* Within each combination the flow "
        "(candidate) is compared with each of its own agents (reference). The winner flow is also compared with the "
        "baseline agents, i.e. with a single agent prompted the baseline way. Exact two-sided McNemar, so a "
        "significant degradation is detected too. Holm across the twelve tests.\n")
    rq3_points, rq3_tests = [], []
    for name, key in CONFIGS.items():
        d = combos[key].loc[base.index]
        for system in ("Defense", "Prosecution", "Flow"):
            m = error_rates(d, system)
            for metric in ("FNR", "FPR"):
                rq3_points.append({"row": system, "group": name, "metric": metric, "r": m[f"{metric} r"]})
        for agent in ("Defense", "Prosecution"):
            for metric in ("FNR", "FPR"):
                rq3_tests.append(paired_test(f"{name} flow vs {name.lower()} {agent.lower()} agent", metric,
                                             d, agent, d, "Flow"))
    for agent in ("Defense", "Prosecution"):
        for metric in ("FNR", "FPR"):
            rq3_tests.append(paired_test(f"Winner flow vs baseline {agent.lower()} agent", metric, base, agent, win, "Flow"))
    rq3 = finish_tests(rq3_tests)
    add(chart(dot_chart(rq3_points, ["Defense", "Prosecution", "Flow"], list(CONFIGS), COLORS,
                        "RQ3: agents and flow in each combination (exact 95% CI)")))
    add(tests_table(rq3, "Agent (reference)", "Flow (candidate)"))
    add("")
    core.append("### RQ3: flow vs agents\n")
    core.append(tests_table(rq3, "Agent (reference)", "Flow (candidate)") + "\n")

    # ---------------- attribution
    add("## Where does the improvement come from? (supplementary)\n")
    add("The two combinations differ in four factors. Exp-I ran all 16 combinations of them (judge technique fixed "
        "to Direct QA), so each factor can be changed on its own: **added to the baseline** (baseline with that one "
        "factor at its winner level) and **removed from the winner** (winner with that one factor back at its "
        "baseline level). Flow FNR on correct code, compared with the combination it starts from (exact two-sided "
        "McNemar, Holm across the eight tests). The main effect is the mean FNR change of the factor over the 8 "
        "settings of the other three factors (descriptive).\n")
    att_rows = []
    for factor, i in FACTORS:
        for direction, start, target in (("Added to baseline", BASELINE, WINNER), ("Removed from winner", WINNER, BASELINE)):
            key = tuple(target[j] if j == i else start[j] for j in range(5))
            change = f"{start[i]} → {target[i]}" if i < 3 else (
                f"{A.ORDER_LABELS[start[i]]} → {A.ORDER_LABELS[target[i]]}" if i == 3 else
                f"{'Aware' if start[i] else 'Unaware'} → {'Aware' if target[i] else 'Unaware'}")
            t = paired_test(direction, "FNR", combos[start], "Flow", combos[key].loc[base.index], "Flow")
            att_rows.append({**t, "Factor": factor, "Direction": direction, "Change": change})
    att = finish_tests(att_rows)
    effects = []
    for factor, i in FACTORS:
        diffs = []
        for key, d in combos.items():
            if key[2] != BASELINE[2] or any(key[j] not in (BASELINE[j], WINNER[j]) for j in (0, 1, 3, 4)):
                continue
            if key[i] == BASELINE[i]:
                other = tuple(WINNER[j] if j == i else key[j] for j in range(5))
                fnr = lambda k: error_rates(combos[k].loc[base.index], "Flow")["FNR"]  # noqa: E731
                diffs.append(fnr(other) - fnr(key))
        effects.append({"Factor": factor, "Main effect": float(np.mean(diffs)), "Min": min(diffs), "Max": max(diffs)})
    att_table = markdown_table(pd.DataFrame({
        "Factor": att["Factor"], "Direction": att["Direction"], "Change": att["Change"],
        "FNR before": att["ref"].map(pct), "FNR after": att["new"].map(pct), "ΔFNR": att["delta"].map(signed_pct),
        "Fixed": att["fixed"], "Broken": att["broke"], "p (exact McNemar)": att["p"].map(pval),
        "p (Holm)": att["p (Holm)"].map(pval), "Verdict (α = 0.05)": att["Verdict"],
    }))
    effects_table = markdown_table(pd.DataFrame({
        "Factor": [e["Factor"] for e in effects],
        "Main effect on flow FNR (winner level − baseline level, mean of 8)": [signed_pct(e["Main effect"]) for e in effects],
        "Smallest": [signed_pct(e["Min"]) for e in effects], "Largest": [signed_pct(e["Max"]) for e in effects],
    }))
    add(chart(attribution_chart(att, flow_rows[0]["FNR"], flow_rows[1]["FNR"])))
    add(att_table)
    add("")
    add(effects_table)
    add("")
    core.append("### Where the improvement comes from (one factor changed at a time, flow FNR)\n")
    core.append(att_table + "\n")
    core.append(effects_table + "\n")

    # ---------------- breakdowns
    add("## Breakdowns (descriptive)\n")
    add("Small subgroups, so no tests. The winner's prosecution agent alone is included because RQ3 compares the "
        "flow with it.\n")
    rows = []
    systems = (("Baseline flow", base, "Flow"), ("Winner flow", win, "Flow"), ("Winner prosecution alone", win, "Prosecution"))
    for source, part in base.groupby("source_dataset"):
        row = {"Source dataset": source, "Tasks": part.index.str.split("::").str[0].nunique()}
        for label, d, system in systems:
            m = error_rates(d.loc[part.index], system)
            row[f"{label} FNR"], row[f"{label} FPR"] = fmt_rate(m["FNR r"]), fmt_rate(m["FPR r"])
        rows.append(row)
    add("### By source dataset\n")
    add(markdown_table(pd.DataFrame(rows)))
    rows = []
    buggy = base[~base["expected"].astype(bool)]
    for bug, part in buggy.groupby("bug_type"):
        row = {"Bug type": bug, "Buggy solutions": len(part)}
        for label, d, system in systems:
            m = error_rates(d.loc[part.index], system)
            row[f"{label} FPR"] = fmt_rate(m["FPR r"])
        rows.append(row)
    add("\n### FPR by bug type\n")
    add(markdown_table(pd.DataFrame(rows)))
    add("")
    return "\n".join(lines), "\n".join(core)


def main() -> None:
    models = load(EXP1 / "results")
    if not models:
        print("No Exp-I results found")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    A.CHARTS.clear()
    title = "Baseline vs winner combination (Exp-I results)"
    setup = (f"Baseline: **{describe(BASELINE)}**. Winner (selected in Exp-I, evaluated in Exp-II): "
             f"**{describe(WINNER)}**. Only Exp-I (development-set) results are used. Positive class = correct code: "
             "FNR = correct code rejected, FPR = buggy code accepted. Rates are proportions (0 to 1) rounded to 4 "
             "decimals; CIs are exact (Clopper-Pearson) 95%.\n")
    full = [f"# {title} — full analysis\n", "Generated by `Exp-I/baseline_winner_comparison/analysis.py`. The core summary is "
            "in `README.md`.\n", setup, A.SIGNIFICANCE_NOTE + "\n"]
    summary = [f"# {title} — summary\n", "Generated by `Exp-I/baseline_winner_comparison/analysis.py`. Every analysis, with "
               "charts, is in **[report.html](report.html)**; open it in a browser. The discussion of the research "
               "questions is in [../README.md](../README.md).\n", setup, A.SIGNIFICANCE_NOTE + "\n"]
    for model, (combos, excluded) in models.items():
        missing = [k for k in CONFIGS.values() if k not in combos]
        if missing:
            print(f"{model}: missing combinations {missing}, skipped")
            continue
        print(f"Analysing {model}")
        model_full, model_summary = model_report(model, combos, excluded)
        full.append(model_full)
        summary.append(model_summary)
    (RESULTS_DIR / "README.md").write_text("\n".join(summary), encoding="utf-8")
    (RESULTS_DIR / "report.html").write_text(A.render_html("\n".join(full), title, RESULTS_DIR), encoding="utf-8")
    print(f"Summary written to {RESULTS_DIR / 'README.md'}")
    print(f"Full report written to {RESULTS_DIR / 'report.html'}")


if __name__ == "__main__":
    main()

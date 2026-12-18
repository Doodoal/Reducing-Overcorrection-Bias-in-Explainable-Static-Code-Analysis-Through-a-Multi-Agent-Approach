"""Interactive (Plotly) versions of the Exp-I figures, for report.html.

Every chart has hover tooltips; points that overlap are merged into one marker whose
tooltip lists them all. Styling follows the same palette as the static figures.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FONT = "Segoe UI, system-ui, -apple-system, sans-serif"
MARKER = {"size": 11, "line": {"width": 2, "color": "white"}}
CONFIG = {"displaylogo": False, "responsive": True,
          "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"]}


def plotly_js() -> str:
    return get_plotlyjs()


def to_div(fig: go.Figure) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG)


def f4(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:.4f}"


def style(fig: go.Figure, title: str, height: int, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": INK}},
        height=height, template="none", paper_bgcolor="white", plot_bgcolor="white",
        font={"family": FONT, "size": 12, "color": INK_2},
        margin={"l": 10, "r": 20, "t": 90 if legend else 60, "b": 50},
        hoverlabel={"bgcolor": "white", "bordercolor": AXIS, "font": {"family": FONT, "size": 12, "color": INK}},
        showlegend=legend,
        legend={"orientation": "h", "x": 0, "xanchor": "left", "y": 1.0, "yanchor": "bottom",
                "font": {"color": INK, "size": 12}},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True, title_font={"color": INK_2})
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, ticks="", automargin=True, title_font={"color": INK_2})
    return fig


def rate_axis_max(*values) -> float:
    finite = [v for v in np.concatenate([np.ravel(np.asarray(v, dtype=float)) for v in values]) if np.isfinite(v)]
    return max(0.05, max(finite, default=0) * 1.08)


def ci_error(values: pd.Series, low: pd.Series, high: pd.Series) -> dict:
    return {"type": "data", "array": (high - values).to_numpy(), "arrayminus": (values - low).to_numpy(),
            "thickness": 1.5, "width": 0, "color": SERIES[0]}


# ---------------------------------------------------------------- all combinations


def fnr_ranking(table: pd.DataFrame) -> go.Figure:
    """Every combination ranked by FNR, with its exact 95% CI, and FPR alongside."""
    labels = [f"{i}. {c}" for i, c in enumerate(table["Combination"], start=1)]
    custom = np.stack([
        table["Combination"], table["FNR"].map(f4), table["FNR CI low"].map(f4), table["FNR CI high"].map(f4),
        table["FPR"].map(f4), table["Balanced accuracy"].map(f4), table["Accuracy"].map(f4),
        table["FN"].astype(str) + " / " + (table["FN"] + table["TP"]).astype(str),
        table["FP"].astype(str) + " / " + (table["FP"] + table["TN"]).astype(str),
        table["Judge calls"].astype(str), np.arange(1, len(table) + 1).astype(str),
    ], axis=-1)
    hover = ("<b>#%{customdata[10]} %{customdata[0]}</b><br>FNR %{customdata[1]} [%{customdata[2]}, %{customdata[3]}]"
             " (%{customdata[7]} correct code rejected)<br>FPR %{customdata[4]} (%{customdata[8]} buggy code accepted)"
             "<br>Balanced accuracy %{customdata[5]} · Accuracy %{customdata[6]}<br>Judge calls %{customdata[9]}<extra></extra>")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=table["FPR"], y=labels, mode="markers", name="FPR (buggy code accepted)",
                             marker={**MARKER, "size": 10, "symbol": "diamond", "color": SERIES[1]},
                             customdata=custom, hovertemplate=hover))
    fig.add_trace(go.Scatter(x=table["FNR"], y=labels, mode="markers", name="FNR (correct code rejected), exact 95% CI",
                             marker={**MARKER, "color": SERIES[0]}, customdata=custom, hovertemplate=hover,
                             error_x={**ci_error(table["FNR"], table["FNR CI low"], table["FNR CI high"]),
                                      "color": "rgba(37,125,224,0.35)"}))
    style(fig, f"All {len(table)} combinations ranked by FNR (lowest first)", height=22 * len(table) + 150)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont={"size": 10, "color": INK_2})
    fig.update_xaxes(range=[-0.005, rate_axis_max(table["FNR CI high"], table["FPR"])], title="Rate")
    fig.update_layout(legend={"traceorder": "reversed"})
    return fig


def combinations_scatter(table: pd.DataFrame) -> go.Figure:
    """
    FPR against FNR for every combination, one panel per judge technique. Combinations
    with identical rates share one marker (bigger when they are many); its tooltip lists them.
    """
    t = table.assign(Technique=table["Judge configuration"].str.split(" · ").str[0])
    techniques = sorted(t["Technique"].unique())
    fig = make_subplots(rows=1, cols=len(techniques), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[f"Judge: {technique}" for technique in techniques])
    limit = rate_axis_max(t["FNR"], t["FPR"])
    for col, (color, technique) in enumerate(zip(SERIES, techniques), start=1):
        group = t[t["Technique"] == technique]
        points = []
        for (fpr, fnr), same in group.groupby(["FPR", "FNR"]):
            names = [f"{c} · BA {f4(b)}" for c, b in zip(same["Combination"], same["Balanced accuracy"])]
            listed = "<br>".join(names[:12]) + (f"<br>… and {len(names) - 12} more" if len(names) > 12 else "")
            points.append({"FPR": fpr, "FNR": fnr, "n": len(same), "pareto": bool(same["Pareto (FNR, FPR)"].any()),
                           "text": f"<b>{len(names)} combination{'s' if len(names) > 1 else ''}</b> · "
                                   f"FNR {f4(fnr)} · FPR {f4(fpr)}<br>{listed}"})
        p = pd.DataFrame(points)
        fig.add_trace(go.Scatter(
            x=p["FPR"], y=p["FNR"], mode="markers", name=f"Judge: {technique}", text=p["text"], showlegend=False,
            hovertemplate="%{text}<extra></extra>", marker={**MARKER, "color": color, "size": 10 + 4 * np.sqrt(p["n"] - 1)},
        ), row=1, col=col)
        front = p[p["pareto"]]
        fig.add_trace(go.Scatter(
            x=front["FPR"], y=front["FNR"], mode="markers", name="Pareto front (not beaten on both rates, over all combinations)",
            showlegend=False, hoverinfo="skip",
            marker={"size": 24 + 4 * np.sqrt(front["n"] - 1), "color": "rgba(0,0,0,0)", "line": {"width": 1.5, "color": INK}},
        ), row=1, col=col)
        fig.update_xaxes(range=[-limit * 0.04, limit], title="FPR (buggy code accepted)", row=1, col=col)
    fig.update_yaxes(range=[-limit * 0.04, limit], title="FNR (correct code rejected)", row=1, col=1)
    style(fig, "FNR against FPR for every combination (lower-left is better; bigger marker = more combinations; "
               "ringed = Pareto front)", 520, legend=False)
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": INK})
    return fig


def heatmaps(panels: list[tuple[str, pd.DataFrame]], title: str, zmax: float | None = None) -> go.Figure:
    """One heatmap per (metric, matrix) panel, stacked, on one shared color scale."""
    zmax = zmax if zmax is not None else max(float(np.nanmax(m.to_numpy())) for _, m in panels)
    zmin = 0.0 if zmax <= 1 and all(name in ("FNR", "FPR") for name, _ in panels) else \
        min(float(np.nanmin(m.to_numpy())) for _, m in panels)
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[name for name, _ in panels])
    scale = [[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)]
    for row, (name, matrix) in enumerate(panels, start=1):
        fig.add_trace(go.Heatmap(
            z=matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index), coloraxis="coloraxis",
            texttemplate="%{z:.4f}", textfont={"size": 10}, xgap=2, ygap=2,
            hovertemplate=f"<b>%{{y}}</b><br>Judge: %{{x}}<br>{name} %{{z:.4f}}<extra></extra>",
        ), row=row, col=1)
        fig.update_yaxes(autorange="reversed", row=row, col=1, showgrid=False)
    style(fig, title, height=34 * sum(len(m) for _, m in panels) + 140 * len(panels) + 80, legend=False)
    fig.update_layout(coloraxis={"colorscale": scale, "cmin": zmin, "cmax": zmax,
                                 "colorbar": {"thickness": 12, "outlinewidth": 0, "tickformat": ".2f"}})
    fig.update_xaxes(showgrid=False, tickangle=-30)
    for annotation in fig.layout.annotations:
        annotation.update(x=0, xanchor="left", font={"size": 13, "color": INK})
    return fig


# ---------------------------------------------------------------- RQ1


def label_positions(xs, ys, span: float) -> list[str]:
    """Put a point's label on the side away from close neighbours, so labels do not run into points."""
    positions = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        near = [(x2 - x) for j, (x2, y2) in enumerate(zip(xs, ys)) if j != i and abs(y2 - y) < span * 0.04
                and abs(x2 - x) < span * 0.35]
        right, left = any(d >= 0 for d in near), any(d < 0 for d in near)
        if right and left:
            positions.append("top center" if i % 2 else "bottom center")
        elif right:
            positions.append("middle left")
        else:
            positions.append("middle right")
    return positions


def agents(rq1: dict) -> go.Figure:
    """FNR against FPR of each agent prompt, one panel per agent."""
    names = list(rq1)
    fig = make_subplots(rows=1, cols=len(names), shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=[f"{a.capitalize()} agent" for a in names])
    limit = rate_axis_max(*[r["table"][["FNR", "FPR"]].to_numpy() for r in rq1.values()]) * 1.1
    for col, agent in enumerate(names, start=1):
        t = rq1[agent]["table"]
        custom = np.stack([t["Prompt"], t["FNR"].map(f4), t["FPR"].map(f4), t["Balanced accuracy"].map(f4),
                           t["FN"].astype(str) + " / " + (t["FN"] + t["TP"]).astype(str),
                           t["FP"].astype(str) + " / " + (t["FP"] + t["TN"]).astype(str)], axis=-1)
        fig.add_trace(go.Scatter(
            x=t["FPR"], y=t["FNR"], mode="markers+text", text=t["Prompt"],
            textposition=label_positions(list(t["FPR"]), list(t["FNR"]), limit),
            textfont={"color": INK, "size": 12}, marker={**MARKER, "color": SERIES[0]}, customdata=custom,
            hovertemplate=(f"<b>{agent.capitalize()}: %{{customdata[0]}}</b><br>FNR %{{customdata[1]}} "
                           "(%{customdata[4]} correct code rejected)<br>FPR %{customdata[2]} (%{customdata[5]} buggy "
                           "code accepted)<br>Balanced accuracy %{customdata[3]}<extra></extra>"),
        ), row=1, col=col)
        fig.update_xaxes(range=[-limit * 0.25, limit * 1.35], title="FPR (buggy code accepted)", row=1, col=col)
    fig.update_yaxes(range=[-limit * 0.03, limit], title="FNR (correct code rejected)", row=1, col=1)
    style(fig, "Agent error rates by prompt (lower-left is better)", 460, legend=False)
    for annotation in fig.layout.annotations:
        annotation.update(x=annotation.x - 0.21, xanchor="left", font={"size": 13, "color": INK})
    return fig


def prompt_rates(rq1: dict) -> go.Figure:
    """FNR and FPR of every agent prompt with exact 95% CIs (the RQ1 hypotheses)."""
    rows = []
    for agent, result in rq1.items():
        for _, r in result["table"].iterrows():
            rows.append({"label": f"{agent.capitalize()}: {r['Prompt']}", **r})
    t = pd.DataFrame(rows)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["FNR (correct code rejected)", "FPR (buggy code accepted)"])
    limit = rate_axis_max(t["FNR CI high"], t["FPR CI high"])
    for col, (rate, count, total) in enumerate((("FNR", "FN", t["FN"] + t["TP"]), ("FPR", "FP", t["FP"] + t["TN"])), start=1):
        custom = np.stack([t["label"], t[rate].map(f4), t[f"{rate} CI low"].map(f4), t[f"{rate} CI high"].map(f4),
                           t[count].astype(str) + " / " + total.astype(str)], axis=-1)
        fig.add_trace(go.Scatter(
            x=t[rate], y=t["label"], mode="markers", marker={**MARKER, "color": SERIES[col - 1]}, customdata=custom,
            error_x={**ci_error(t[rate], t[f"{rate} CI low"], t[f"{rate} CI high"]), "color": SERIES[col - 1]},
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{rate} %{{customdata[1]}} [%{{customdata[2]}}, "
                          "%{customdata[3]}]<br>%{customdata[4]}<extra></extra>",
        ), row=1, col=col)
        fig.update_xaxes(range=[-0.005, limit], row=1, col=col)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    style(fig, "Agent prompt error rates with exact 95% CIs", 40 * len(t) + 140, legend=False)
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": INK})
    return fig


# ---------------------------------------------------------------- RQ2


def adjudication(judge: pd.DataFrame) -> go.Figure:
    t = judge.sort_values("adjudication", ascending=False)
    custom = np.stack([t["config"], t["adjudication"].map(f4), t["ci_low"].map(f4), t["ci_high"].map(f4),
                       t["corrections"].astype(str), t["regressions"].astype(str), t["p (Holm)"].map(f4)], axis=-1)
    fig = go.Figure(go.Scatter(
        x=t["adjudication"], y=t["config"], mode="markers", marker={**MARKER, "color": SERIES[0]}, customdata=custom,
        error_x=ci_error(t["adjudication"], t["ci_low"], t["ci_high"]),
        hovertemplate=("<b>%{customdata[0]}</b><br>Adjudication accuracy %{customdata[1]} [%{customdata[2]}, "
                       "%{customdata[3]}]<br>%{customdata[4]} corrections · %{customdata[5]} regressions"
                       "<br>p vs 0.5 (Holm) %{customdata[6]}<extra></extra>"),
    ))
    fig.add_vline(x=0.5, line={"color": AXIS, "dash": "dash", "width": 1})
    style(fig, "Judge adjudication accuracy by configuration (exact 95% CI; dashed line: 0.5)", 44 * len(t) + 140, legend=False)
    fig.update_xaxes(range=[0, 1], title="Adjudication accuracy on disagreements")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def interaction(judge: pd.DataFrame, techniques: list[str], orders: list[str]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=["Bias awareness: no", "Bias awareness: yes"])
    for col, awareness in enumerate(("Unaware", "Aware"), start=1):
        for color, order in zip(SERIES, orders):
            rows = [judge[judge["config"] == f"{t} · {order} · {awareness}"] for t in techniques]
            y = [r["adjudication"].iloc[0] if len(r) else None for r in rows]
            custom = [[f"{t} · {order} · {awareness}", f4(v), int(r["corrections"].iloc[0]) if len(r) else 0,
                       int(r["eligible"].iloc[0]) if len(r) else 0] for t, v, r in zip(techniques, y, rows)]
            fig.add_trace(go.Scatter(
                x=techniques, y=y, mode="lines+markers", name=order, legendgroup=order, showlegend=col == 1,
                line={"color": color, "width": 2}, marker={**MARKER, "color": color}, customdata=custom,
                hovertemplate="<b>%{customdata[0]}</b><br>Adjudication accuracy %{customdata[1]} "
                              "(%{customdata[2]} / %{customdata[3]})<extra></extra>",
            ), row=1, col=col)
    fig.update_yaxes(title="Adjudication accuracy", row=1, col=1)
    style(fig, "Technique × order × awareness: adjudication accuracy", 460)
    fig.update_layout(legend={"y": 1.12}, margin={"t": 120})
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": INK})
    return fig


def flow_rates(flow: pd.DataFrame) -> go.Figure:
    t = flow.sort_values("config")
    fig = go.Figure()
    for color, rate, count, total, label in (
            (SERIES[0], "FNR", "FN", t["FN"] + t["TP"], "FNR (correct code rejected)"),
            (SERIES[1], "FPR", "FP", t["FP"] + t["TN"], "FPR (buggy code accepted)")):
        custom = np.stack([t["config"], t[rate].map(f4), t[count].astype(str) + " / " + total.astype(str),
                           t["Balanced accuracy"].map(f4)], axis=-1)
        fig.add_trace(go.Scatter(
            x=t[rate], y=t["config"], mode="markers", name=label, customdata=custom,
            marker={**MARKER, "color": color, "symbol": "circle" if rate == "FNR" else "diamond"},
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{rate} %{{customdata[1]}} (%{{customdata[2]}})"
                          "<br>Balanced accuracy %{customdata[3]}<extra></extra>",
        ))
    style(fig, "Flow error rates by judge configuration (pooled over the agent prompt pairs)", 44 * len(t) + 160)
    fig.update_xaxes(range=[-0.005, rate_axis_max(t["FNR"], t["FPR"])], title="Rate")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig


def factor_effects(tests: list[dict]) -> go.Figure:
    """Odds ratio of each judge factor, per outcome (forest plot, log scale)."""
    outcomes = list(dict.fromkeys(t["outcome"] for t in tests))
    fig = make_subplots(rows=1, cols=len(outcomes), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=outcomes)
    for col, outcome in enumerate(outcomes, start=1):
        t = pd.DataFrame([x for x in tests if x["outcome"] == outcome and np.isfinite(x.get("or", np.nan))])
        if t.empty:
            continue
        custom = np.stack([t["factor"], t["or"].map(f4), t["or_low"].map(f4), t["or_high"].map(f4),
                           t["rate_0"].map(f4), t["rate_1"].map(f4), t["level_0"], t["level_1"],
                           t["p_holm"].map(f4)], axis=-1)
        significant = t["p_holm"] < 0.05
        fig.add_trace(go.Scatter(
            x=t["or"], y=t["factor"], mode="markers", customdata=custom,
            marker={**MARKER, "color": [SERIES[0] if s else "white" for s in significant],
                    "line": {"width": 2, "color": SERIES[0]}},
            error_x={"type": "data", "array": (t["or_high"] - t["or"]).to_numpy(),
                     "arrayminus": (t["or"] - t["or_low"]).to_numpy(), "thickness": 1.5, "width": 0, "color": SERIES[0]},
            hovertemplate=("<b>%{customdata[0]}</b><br>Odds ratio %{customdata[1]} [%{customdata[2]}, %{customdata[3]}]"
                           "<br>%{customdata[6]}: %{customdata[4]} → %{customdata[7]}: %{customdata[5]}"
                           "<br>p (Holm) %{customdata[8]}<extra></extra>"),
        ), row=1, col=col)
        fig.add_vline(x=1, line={"color": AXIS, "dash": "dash", "width": 1}, row=1, col=col)
        fig.update_xaxes(type="log", title="Odds ratio (log scale)", row=1, col=col)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    style(fig, "Effect of each judge factor (filled = significant after Holm; dashed line: no effect)", 330, legend=False)
    for annotation in fig.layout.annotations:
        annotation.update(font={"size": 13, "color": INK})
    return fig

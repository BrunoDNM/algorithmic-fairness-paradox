"""Generate publication figures from completed benchmark exports."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINE = "logistic/erm"
METHOD_LABELS = {
    "logistic/erm": "Logistic ERM", "logistic/expgrad": "ExpGrad",
    "logistic/threshold": "Threshold optimizer", "logistic/group_dro": "Group DRO",
    "logistic/safr": "SAFR", "logistic/safr_stationary": "SAFR stationary",
}
METHOD_COLORS = {
    "logistic/erm": "#1A2242", "logistic/expgrad": "#AE632A",
    "logistic/threshold": "#9A3D54", "logistic/group_dro": "#2E70AA",
    "logistic/safr": "#5135A2", "logistic/safr_stationary": "#187274",
}


def _table(run: Path, name: str) -> pd.DataFrame:
    csv = run / f"{name}.csv"
    return pd.read_csv(csv if csv.is_file() else run / f"{name}.csv.gz")


def build_figures(run: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    metrics = _table(run, "metrics")
    intervals = _table(run, "intervals")
    summaries = metrics.groupby(["task", "protocol", "role", "domain", "method"], as_index=False).mean(
        numeric_only=True
    )
    targets = summaries.query("protocol in ['temporal', 'geographic']")
    methods = [key for key in METHOD_LABELS if key in targets.method.unique()]
    tasks = list(targets.task.unique())
    if not tasks:
        raise ValueError("At least one natural target domain is required to build figures")
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#1A2242", "xtick.color": "#1A2242", "ytick.color": "#1A2242",
                         "svg.hashsalt": "fairness-paradox"})
    seed = int(intervals.seed.min())
    cohort = "held_out" if "held_out" in targets.role.unique() else "exploratory"
    fig, axes = plt.subplots(len(tasks), 1, figsize=(10.8, 3.0 * len(tasks)), squeeze=False,
                             layout="constrained", sharex=True)
    data = targets.query("role == @cohort")
    vmax = max(100 * data.delta_eo.abs().max(), 0.1)
    for ax, task in zip(axes[:, 0], tasks, strict=True):
        matrix = data.query("task == @task").pivot(index="method", columns="domain", values="delta_eo")
        matrix = 100 * matrix.reindex(methods)
        im = ax.imshow(matrix, cmap="PuOr_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(methods)), [METHOD_LABELS[key] for key in methods])
        ax.tick_params(length=0)
        ax.set_title(task, loc="left", fontweight="bold")
        for i, j in np.ndindex(matrix.shape):
            value = matrix.iloc[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:+.1f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > vmax * 0.6 else "#1A2242")
    fig.colorbar(im, ax=list(axes[:, 0]), shrink=0.8, label="Target minus source EO (pp)")
    fig.suptitle(f"Change in equalized odds across {cohort.replace('_', ' ')} domains")
    _save(fig, output / "eo_change_heatmap")

    interval_data = intervals.query("metric == 'eo' and role == @cohort and seed == @seed and method == @BASELINE")
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 3.8), squeeze=False, layout="constrained")
    for ax, task in zip(axes[0], tasks, strict=True):
        d = interval_data.query("task == @task").sort_values("domain")
        positions = np.arange(len(d))
        ax.hlines(positions, 100 * d.delta_lower, 100 * d.delta_upper, color="#5135A2", lw=1.5)
        ax.scatter(100 * d.delta, positions, color="#5135A2", zorder=3, s=24)
        ax.set_yticks(positions, d.domain)
        ax.invert_yaxis()
        ax.axvline(0, color="#666666", lw=1, linestyle=":")
        ax.set_title(task, loc="left", fontweight="bold")
        ax.set_xlabel("Change in EO (percentage points)")
    fig.suptitle(f"Logistic regression with 95% household bootstrap intervals, seed {seed}")
    _save(fig, output / "eo_intervals")

    if "logistic/safr" in methods:
        plot_tradeoffs(data, tasks, methods, output)
    synthetic = metrics.query("protocol == 'synthetic' and method in @methods")
    if synthetic.empty:
        return
    scenarios = ["composition", "covariate", "subgroup_covariate", "conditional"]
    fig, axes = plt.subplots(len(tasks), len(scenarios), figsize=(13.0, 3.0 * len(tasks)),
                             squeeze=False, sharey=True, layout="constrained")
    for i, task in enumerate(tasks):
        for j, scenario in enumerate(scenarios):
            ax = axes[i, j]
            view = synthetic.query("task == @task and scenario == @scenario")
            for key, frame in view.groupby("method"):
                line = frame.groupby("intensity").delta_eo.mean()
                ax.plot(line.index, 100 * line, ".-", label=METHOD_LABELS[key],
                        color=METHOD_COLORS[key])
            ax.axhline(0, color="#999999", lw=1, linestyle=":")
            ax.set_xticks(sorted(view.intensity.unique()))
            if i == 0:
                ax.set_title(scenario.replace("_", " ").capitalize())
            if j == 0:
                ax.set_ylabel(f"{task}\nChange in EO (pp)")
            if i == len(tasks) - 1:
                ax.set_xlabel("Shift intensity")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Controlled shifts on the California 2018 test population")
    _save(fig, output / "controlled_shifts")


def plot_tradeoffs(data: pd.DataFrame, tasks: list[str], methods: list[str], output: Path) -> None:
    fig, axes = plt.subplots(2, len(tasks), figsize=(5.2 * len(tasks), 6.8),
                             squeeze=False, layout="constrained")
    for i, protocol in enumerate(("geographic", "temporal")):
        for j, task in enumerate(tasks):
            ax = axes[i, j]
            subset = data.query("task == @task and protocol == @protocol and method in @methods")
            for method, row in subset.groupby("method")[["eo", "balanced_accuracy"]].mean().iterrows():
                ax.scatter(100 * row.eo, 100 * row.balanced_accuracy, s=54,
                           marker="D" if method == "logistic/safr" else "o", color=METHOD_COLORS[method],
                           label=METHOD_LABELS[method])
            ax.set_title(f"{task} / {protocol.capitalize()}", loc="left")
            ax.set_xlabel("Target equalized-odds gap (%)")
            if j == 0:
                ax.set_ylabel("Target balanced accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
    fig.suptitle("Average accuracy and equalized-odds gaps in held-out domains")
    _save(fig, output / "heldout_tradeoffs")


def _save(fig: plt.Figure, output: Path) -> None:
    fig.savefig(output.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(output.with_suffix(".svg"), metadata={"Date": None}, bbox_inches="tight")
    plt.close(fig)

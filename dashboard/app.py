"""Interactive views of exported benchmark aggregates."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ["#5135A2", "#187274", "#9A3D54", "#3D64B5", "#A35418", "#674F77"]
METHODS = {
    "logistic/erm": "Logistic regression",
    "forest/erm": "Random forest",
    "hist/erm": "Histogram boosting",
    "mlp/erm": "Multilayer perceptron",
    "logistic/reweight": "Reweighing",
    "logistic/expgrad": "Exponentiated gradient",
    "logistic/threshold": "Threshold optimizer",
    "logistic/group_dro": "Group DRO",
    "logistic/safr": "SAFR",
    "logistic/safr_stationary": "SAFR · Stationary",
    "logistic/safr_uniform": "SAFR · Mean penalty",
}
SHORT_METHODS = {
    "logistic/erm": "Logistic ERM", "forest/erm": "Forest", "hist/erm": "Hist. boosting",
    "mlp/erm": "MLP", "logistic/reweight": "Reweighing", "logistic/expgrad": "ExpGrad",
    "logistic/threshold": "Threshold opt.", "logistic/group_dro": "Group DRO",
    "logistic/safr": "SAFR", "logistic/safr_stationary": "SAFR stationary",
    "logistic/safr_uniform": "SAFR mean",
}
DISPARITY_NAMES = {
    "eo": "Equalized odds difference",
    "eopp": "Equal opportunity difference",
    "dp": "Demographic parity difference",
    "worst_error": "Worst-group error",
}
TABLES = ("metrics", "groups", "intervals", "shift", "shift_features", "contrasts",
          "domain_comparisons", "forecasts", "splits")

st.set_page_config(page_title="Algorithmic Fairness Paradox", layout="wide",
                   initial_sidebar_state="auto")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Source+Sans+3:wght@400;600;700&display=swap');
.stApp {font-family: 'Source Sans 3', system-ui, sans-serif;}
.stApp h1 {font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
           color: #1A2242; font-size: clamp(2.5rem, 5vw, 4.6rem);
           line-height: 1.06; letter-spacing: -.025em; padding-bottom: .15em;}
.stApp h2, .stApp h3 {font-family: 'Source Sans 3', system-ui, sans-serif;}
[data-testid="stSidebar"] {border-right: 1px solid #D5DAEC;}
[data-testid="stCaptionContainer"] {color: #505B7C;}
[data-testid="stPlotlyChart"] {border-bottom: 1px solid #D5DAEC; padding-bottom: .4rem;}
[data-testid="stMainBlockContainer"] {padding-top: 3.1rem;}
#stAppDeployButton, [data-testid="stAppDeployButton"] {display: none;}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] {padding: 3.5rem 1rem 2rem;}
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_run(path: Path, revision: int):
    del revision
    tables = {}
    for name in TABLES:
        for extension in (".csv", ".csv.gz"):
            file = path / f"{name}{extension}"
            if file.is_file():
                tables[name] = pd.read_csv(file)
                break
    return json.loads((path / "metadata.json").read_text()), tables


def label_method(key):
    return METHODS.get(key, key)


def label_group(value, attribute):
    sex = {"1": "1 · Male", "2": "2 · Female"}
    if attribute == "SEX":
        return sex.get(str(value), str(value))
    if attribute == "intersection":
        code, race = str(value).split(" / ", 1)
        return f"{sex.get(code, code)} / race {race}"
    return str(value)


def show_chart(figure, *, mode_bar=True):
    figure.update_layout(
        font=dict(family="Source Sans 3, system-ui, sans-serif", color="#1A2242", size=13),
        margin=dict(l=12, r=12, t=16, b=16),
        paper_bgcolor="#F7F8FD", plot_bgcolor="#F7F8FD",
        colorway=PALETTE,
    )
    figure.update_xaxes(tickfont_color="#505B7C")
    figure.update_yaxes(tickfont_color="#505B7C")
    st.plotly_chart(figure, width="stretch", theme=None,
                    config={"displaylogo": False, "displayModeBar": mode_bar})


def pct_table(frame, percentages):
    fmt = {col: st.column_config.NumberColumn(format="%.2f") for col in percentages}
    st.dataframe(frame, hide_index=True, width="stretch", column_config=fmt)


runs = {}
for directory in (ROOT / "results", ROOT / "runs"):
    if directory.exists():
        for path in sorted(directory.iterdir()):
            if path.is_dir() and not path.name.startswith("_") and (path / "metadata.json").is_file():
                runs[f"{directory.name}/{path.name}"] = path

st.title("Algorithmic Fairness Paradox")
st.write("How do gaps in model decisions change when the population changes?")

if not runs:
    st.info("Run the ACS benchmark to populate this dashboard.")
    st.code("uv run fairness-paradox run --config configs/light.toml --download --out runs/light")
    st.stop()

default = next((key for key in ("results/full", "runs/full-verified", "results/light", "runs/light")
                if key in runs), next(iter(runs)))
run_name = st.sidebar.selectbox("Benchmark", list(runs), index=list(runs).index(default))
run_path = runs[run_name]
metadata, tables = load_run(run_path, (run_path / "metadata.json").stat().st_mtime_ns)
if not metadata["complete"]:
    st.warning(f"This run is incomplete, with {len(metadata['failures'])} recorded failures.")
if "metrics" not in tables:
    st.json(metadata)
    st.stop()

metrics = tables["metrics"]
task = st.sidebar.selectbox("Prediction task", metrics.task.unique())
task_rows = metrics[metrics.task == task]
protocols = task_rows.query("protocol != 'source'").protocol.unique()
if not len(protocols):
    st.info("This run has source estimates only.")
    st.dataframe(task_rows)
    st.stop()
protocol = st.sidebar.selectbox("Shift protocol", protocols, format_func=str.title)
all_targets = task_rows[task_rows.protocol == protocol]
role = st.sidebar.selectbox("Evaluation cohort", sorted(all_targets.role.unique()),
                            format_func=lambda value: value.replace("_", " ").capitalize())
targets = all_targets[all_targets.role == role]
gap = st.sidebar.selectbox("Fairness metric", list(DISPARITY_NAMES), format_func=DISPARITY_NAMES.get)
if role == "held_out":
    st.caption("Held-out domains designated before evaluation. Interpret patterns across the small domain set.")
elif role == "controlled":
    st.caption("Controlled perturbations of California 2018 test records. Conditional shifts use simulated labels.")
else:
    st.caption("Exploratory domains used during project development.")
tabs = st.tabs(["Shift overview", "Subgroups", "Shift measurements", "SAFR comparison", "Reproducibility"])

with tabs[0]:
    st.subheader(f"Change in {DISPARITY_NAMES[gap].lower()}")
    matrix = targets.pivot_table(index="method", columns="domain", values=f"delta_{gap}", sort=False)
    full_names = matrix.index.map(label_method)
    matrix.index = matrix.index.map(lambda key: SHORT_METHODS.get(key, key))
    span = max(float(np.nanmax(np.abs(matrix.to_numpy()))), 0.005) if matrix.size else 0.005
    points = 100 * matrix.to_numpy()
    labels = [[f"{value:+.1f}" if np.isfinite(value) else "" for value in row] for row in points]
    axis_labels = []
    for name in matrix.columns:
        domain_parts = re.fullmatch(r"(\d{4})-([A-Z]{2})", name)
        if domain_parts:
            year, state = domain_parts.groups()
            axis_labels.append(state if protocol == "geographic" else year)
        else:
            axis_labels.append(name)
    chart = go.Figure(go.Heatmap(
        z=points, x=matrix.columns, y=matrix.index,
        zmin=-100 * span, zmax=100 * span, colorscale=[
            [0, "#187274"], [0.5, "#F1F2F9"], [1, "#9A3D54"],
        ],
        customdata=np.broadcast_to(np.asarray(full_names)[:, None], matrix.shape),
        text=labels, texttemplate="%{text}" if matrix.shape[1] <= 5 else None,
        colorbar=dict(title="Change<br>(pp)"),
        hovertemplate="%{customdata}<br>%{x}<br>%{z:+.2f} pp<extra></extra>",
    ))
    chart.update_layout(height=max(335, 27 * len(matrix) + 105))
    chart.update_xaxes(automargin=True, tickmode="array", tickvals=matrix.columns, ticktext=axis_labels)
    chart.update_yaxes(autorange="reversed", automargin=True)
    show_chart(chart, mode_bar=False)
    st.caption("Positive values indicate a larger disparity or worst-group error in the target. Cells average model seeds.")
    left, right = st.columns([2, 1])
    with left:
        domain = st.selectbox("Target population", targets.domain.unique())
    on_domain = targets[targets.domain == domain]
    with right:
        seed = st.selectbox("Model seed for intervals", sorted(on_domain.seed.unique()))
    st.subheader("Target performance and disparity")
    tradeoffs = on_domain.groupby("method", as_index=False)[["balanced_accuracy", gap]].mean()
    tradeoffs["Method"] = tradeoffs.method.map(label_method)
    tradeoffs[[gap, "balanced_accuracy"]] *= 100
    fig = px.scatter(tradeoffs, x=gap, y="balanced_accuracy", color="Method",
                     labels={gap: DISPARITY_NAMES[gap] + " (%)", "balanced_accuracy": "Balanced accuracy (%)"})
    fig.update_traces(marker_size=10)
    show_chart(fig)
    if "intervals" in tables:
        estimates = tables["intervals"].query(
            "task == @task and protocol == @protocol and domain == @domain and seed == @seed and metric == @gap"
        ).copy()
        estimates["Method"] = estimates.method.map(label_method)
        chart = go.Figure()
        for row in estimates.dropna(subset=["delta_lower", "delta_upper"]).itertuples():
            chart.add_trace(go.Scatter(
                x=[100 * row.delta_lower, 100 * row.delta_upper], y=[row.Method] * 2,
                mode="lines", line=dict(width=2, color="#937AD2"),
                hovertemplate="%{y}<br>%{x:+.2f} pp<extra></extra>", showlegend=False,
            ))
        chart.add_trace(go.Scatter(
            x=100 * estimates.delta, y=estimates.Method, mode="markers",
            marker=dict(size=9, color="#5135A2"), showlegend=False,
        ))
        chart.add_vline(x=0, line_dash="dot", line_color="#6B7290")
        chart.update_layout(xaxis_title="Target minus source (percentage points)", height=350)
        chart.update_yaxes(autorange="reversed")
        st.subheader("Household bootstrap intervals")
        show_chart(chart)
        st.caption("95% conditional intervals for the selected model seed. Point estimates and interval limits are exported separately.")
    compare = on_domain.groupby("method", as_index=False)[
        ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc", "log_loss", "brier",
         "dp", "eopp", "eo", "worst_error", "prevalence", "unweighted_eo"]
    ].mean()
    compare["method"] = compare.method.map(label_method)
    st.dataframe(compare.round(4), hide_index=True, width="stretch")
    st.download_button("Download this comparison", compare.to_csv(index=False), file_name=f"{domain}-{task}.csv")

with tabs[1]:
    st.subheader("Group outcomes")
    method = st.selectbox("Model or mitigation", on_domain.method.unique(), format_func=label_method)
    if "groups" not in tables:
        st.info("Detailed subgroup counts are available for locally reproduced runs.")
    else:
        attribute = st.selectbox("Audit attribute", ["SEX", "RAC1P", "intersection"],
                                 format_func={"SEX": "Sex", "RAC1P": "Race", "intersection": "Sex × race"}.get)
        subgroup = tables["groups"].query(
            "task == @task and domain == @domain and seed == @seed and method == @method and attribute == @attribute"
        ).copy()
        subgroup["group"] = subgroup.group.map(lambda value: label_group(value, attribute))
        shown = ["group", "n", "positives", "negatives", "prevalence", "selection", "tpr", "fpr",
                 "error", "ece", "calibration_bias", "effective_n", "unstable"]
        st.dataframe(subgroup[shown].round(4), width="stretch", hide_index=True)
        st.caption("Small denominators yield blank rates. ECE and calibration bias use outcome scores.")
        if attribute != "SEX":
            st.markdown("[Census race codes](https://api.census.gov/data/2018/acs/acs1/pums/variables/RAC1P.json)")
        if not subgroup.empty:
            focus = st.selectbox("Confusion matrix group", subgroup.group.tolist())
            row = subgroup[subgroup.group == focus].iloc[0]
            counts = [[row.tn, row.fp], [row.fn, row.tp]]
            chart = go.Figure(go.Heatmap(
                z=counts, x=["Decision negative", "Decision positive"], y=["Observed negative", "Observed positive"],
                texttemplate="%{z:,.0f}", colorscale=[[0, "#F1F2F9"], [1, "#5135A2"]],
                colorbar=dict(title="Weighted<br>count"), hovertemplate="%{x}<br>%{y}<br>%{z:,.1f}<extra></extra>",
            ))
            chart.update_yaxes(autorange="reversed")
            show_chart(chart)
            st.caption("Expected confusion counts use Census person weights and may be fractional.")

with tabs[2]:
    st.subheader("Observable distribution shift")
    expected = tables.get("shift")
    if expected is not None:
        shifted = expected.query("task == @task and domain == @domain and method == @method and seed == @seed")
        st.dataframe(shifted[["mean_js", "mean_psi", "age_wasserstein", "group_js", "mmd_squared",
                              "decision_js", "decision_rate_change", "decision_group_gap_change"]].round(5),
                     hide_index=True, width="stretch")
        by_feature = tables["shift_features"].query("task == @task and domain == @domain").sort_values("js")
        fig = px.bar(by_feature, x="js", y="feature", orientation="h",
                     labels={"js": "Jensen–Shannon divergence", "feature": "ACS variable"})
        fig.update_layout(height=440)
        show_chart(fig)
    if "forecasts" in tables:
        predicted = tables["forecasts"].query("task == @task and protocol == @protocol")
        if not predicted.empty:
            st.subheader("Forecasts of equalized-odds change")
            st.caption("The forecaster uses target inputs and model decisions. Observed fairness requires target outcome labels.")
            st.dataframe(predicted.round(4), hide_index=True, width="stretch")

with tabs[3]:
    st.subheader("SAFR and source-only benchmarks")
    if "logistic/safr" not in on_domain.method.unique():
        st.info("Select a completed full benchmark to compare SAFR and its ablations.")
    else:
        comparison = on_domain[on_domain.model == "logistic"].groupby(
            ["method", "group_aware"], as_index=False
        )[["eo", "delta_eo", "balanced_accuracy"]].mean()
        comparison["method"] = comparison.method.map(label_method)
        comparison[["eo", "delta_eo", "balanced_accuracy"]] *= 100
        pct_table(comparison.rename(columns={
            "eo": "Target EO (%)", "delta_eo": "Change in EO (pp)",
            "balanced_accuracy": "Balanced accuracy (%)", "group_aware": "Reads target SEX", "method": "Method",
        }), ["Target EO (%)", "Change in EO (pp)", "Balanced accuracy (%)"])
        if "contrasts" in tables and "comparator" in tables["contrasts"]:
            paired = tables["contrasts"].query(
                "task == @task and domain == @domain and seed == @seed and mitigation == 'safr'"
            )
            if not paired.empty:
                st.markdown("**Paired effects for the selected seed**")
                st.dataframe(paired[["comparator", "metric", "effect", "lower", "upper",
                                      "target_effect", "target_lower", "target_upper"]].round(4),
                             hide_index=True, width="stretch")
        st.caption("Threshold Optimizer reads the target SEX code. SAFR and its ablations apply one policy across groups.")

with tabs[4]:
    st.subheader("Run configuration")
    st.code((run_path / "config.toml").read_text() if (run_path / "config.toml").exists() else run_name,
            language="toml")
    st.json({k: v for k, v in metadata.items() if k != "provenance"})
    with st.expander("Census archive provenance"):
        st.json(metadata["provenance"], expanded=False)
    if "splits" in tables:
        st.dataframe(tables["splits"], hide_index=True, width="stretch")

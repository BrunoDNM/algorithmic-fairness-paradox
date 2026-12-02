"""Run fixed-split benchmarks and export aggregate evidence."""

import hashlib
import json
import logging
import platform
import resource
import shutil
import sys
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import Config, Domain
from .data import REPLICATES, group_values, load_domain, split_source, subsample
from .forecast import forecast
from .metrics import INTERVAL_METRICS, evaluate
from .model import columns, fit_model, preprocess
from .shift import decision_drift, describe_shift, synthetic_worlds
from .stats import domain_comparisons, limits, metric_draws, survey_se

LOG = logging.getLogger(__name__)
CONTRAST_METRICS = ("eo", "balanced_accuracy")


@dataclass
class Population:
    frame: pd.DataFrame
    x: np.ndarray
    key: str
    protocol: str
    role: str
    state: str
    year: int
    weight: np.ndarray
    labels: np.ndarray
    reference_labels: np.ndarray | None = None
    scenario: str = ""
    intensity: float = 0.0

    @property
    def groups(self):
        return group_values(self.frame)

    @property
    def household(self):
        return self.frame.SERIALNO.to_numpy(dtype=str)

    def context(self) -> dict:
        return dict(domain=self.key, protocol=self.protocol, role=self.role, state=self.state,
                    year=self.year, scenario=self.scenario, intensity=self.intensity)


def _population(frame, x, key, protocol, role, domain):
    return Population(frame, x, key, protocol, role, domain.state, domain.year,
                      frame.PWGTP.to_numpy(dtype=float), frame.label.to_numpy(dtype=int))


def _measure(pop: Population, decision, score, weight, minimum, label=None):
    return evaluate(pop.labels if label is None else label, decision, score, pop.groups, weight, minimum)


def _draw(pop, decision, minimum, count, seed, ref=False):
    labels = pop.reference_labels if ref and pop.reference_labels is not None else pop.labels
    return metric_draws(labels, decision, pop.groups, pop.weight, pop.household, minimum, count, seed)


def _warn_records(records, context, values, kind):
    records.extend([{**context, "attribute": kind, **row} for row in values])


def benchmark(config: Config, config_path: Path, root: Path, output: Path, download: bool, threads: int) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, output / "config.toml")
    start = time.perf_counter()
    provenance, metrics, groups, shifts, shift_features, intervals, contrasts, failures, splits = (
        [] for _ in range(9)
    )
    complete = False

    def problem(context, exc):
        failures.append({**context, "type": type(exc).__name__, "error": str(exc)})
        LOG.error("%s failed: %s", context, exc)

    def run_task(task):
        frame, meta = load_domain(config.source, task, root, download=download)
        provenance.append(meta)
        split = split_source(subsample(frame, config.sample_size, config.sample_seed), config.split_seed)
        del frame
        train, calibration, source_df = (split[k] for k in ("train", "calibration", "test"))
        for part, rows in split.items():
            ids = sorted((rows.SERIALNO.astype(str) + "/" + rows.SPORDER.astype(str)).tolist())
            digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
            splits.append(dict(task=task, part=part, n=len(rows), households=rows.SERIALNO.nunique(),
                               membership_sha256=digest))
        pre = preprocess(train, task)
        features = columns(task)
        x_train = pre.transform(train[features])
        source = _population(source_df, pre.transform(source_df[features]), config.source.key,
                             "source", "reference", config.source)
        cal = (pre.transform(calibration[features]), calibration.label.to_numpy(), group_values(calibration))
        targets = []
        for protocol, domains in (("geographic", config.geographic), ("temporal", config.temporal)):
            for domain in domains:
                LOG.info("%s loading %s %s", task, protocol, domain.key)
                try:
                    population, meta = load_domain(domain, task, root, download=download)
                    provenance.append(meta)
                    subset = subsample(population, config.sample_size, config.sample_seed)
                    del population
                    role = "held_out" if domain in config.heldout else "exploratory"
                    targets.append(_population(subset, pre.transform(subset[features]), domain.key,
                                               protocol, role, domain))
                except (OSError, ValueError, RuntimeError) as exc:
                    problem({"task": task, "domain": domain.key}, exc)
        for world in synthetic_worlds(train, source_df, x_train, source.x, config.stress_levels,
                                      config.split_seed):
            targets.append(Population(
                source_df, source.x, f"{world.mechanism}/{world.intensity:g}", "synthetic",
                "controlled", source.state, source.year, world.weight,
                world.labels if world.labels is not None else source.labels, world.reference_labels,
                world.mechanism, world.intensity,
            ))
        summaries = {}
        for target in targets:
            summary, per_feature = describe_shift(
                source_df, target.frame, features, source.weight, target.weight,
                source.x, target.x, config.split_seed,
            )
            summaries[target.key] = summary
            shift_features.extend({"task": task, **target.context(), **item} for item in per_feature)

        scenarios = None
        if any(method.startswith("safr") for method in config.methods):
            from .safr import stress_scenarios
            scenarios = stress_scenarios(train, calibration)
        checkpoint = output / "checkpoints" / task
        checkpoint.mkdir(parents=True, exist_ok=True)
        joblib.dump(pre, checkpoint / "preprocessor.joblib", compress=3)
        y_train, g_train = train.label.to_numpy(), group_values(train)
        registry = [(model, "erm") for model in config.models if "erm" in config.methods]
        registry.extend(("logistic", method) for method in config.methods if method != "erm")
        registry.sort(key=lambda pair: (pair != ("logistic", "erm"), pair[1] == "safr"))
        # LBFGS and the logistic mitigation solvers are deterministic here.
        # Decisions of randomized policies are integrated analytically.
        deterministic = {}

        for seed in config.seeds:
            reference = {}
            for model, method in registry:
                method_id = f"{model}/{method}"
                context = dict(task=task, model=model, mitigation=method, method=method_id, seed=seed,
                               group_aware=method == "threshold")
                LOG.info("%s seed=%s %s", task, seed, method_id)
                if method_id in deterministic:
                    checkpoint_file, output_rows, policy_stats = deterministic[method_id]
                    shutil.copyfile(checkpoint_file, checkpoint / f"{model}-{method}-{seed}.joblib")
                    for buffer, records in output_rows:
                        buffer.extend({**record, "seed": seed} for record in records)
                    reference.update(policy_stats)
                    continue
                buffers = (metrics, groups, intervals, contrasts, shifts)
                offsets = [len(buffer) for buffer in buffers]
                failure_count = len(failures)
                checkpoint_file = checkpoint / f"{model}-{method}-{seed}.joblib"
                try:
                    fitted = fit_model(model, method, seed, config.mlp_layers, x_train, y_train, g_train,
                                       cal, scenarios)
                    joblib.dump(fitted, checkpoint_file, compress=3)
                    for pop in [source, *targets]:
                        try:
                            p, score = fitted.predict(pop.x, pop.groups)
                            p = np.clip(p, 0, 1)
                            # Expected policy decisions eliminate simulation noise in all linear counts.
                            values, by_group = _measure(pop, p, score, pop.weight, config.min_cell)
                            unweighted, _ = _measure(
                                pop, p, score,
                                pop.weight / source.weight if pop.protocol == "synthetic"
                                else np.ones(len(pop.labels)), config.min_cell,
                            )
                            item = {**context, **pop.context()}
                            draw_seed = config.split_seed + (0 if pop.protocol in ("source", "synthetic")
                                                            else int.from_bytes(pop.key.encode(), "little") % 100000)
                            d = _draw(pop, p, config.min_cell, config.bootstrap, draw_seed)
                            if pop.protocol == "source":
                                source_values, source_unweighted, source_draws, ps = values, unweighted, d, p
                            source_comparison, unweighted_comparison, rd = source_values, source_unweighted, source_draws
                            if pop.reference_labels is not None:
                                ref, _ = _measure(source, ps, score, source.weight, config.min_cell,
                                                  pop.reference_labels)
                                ref_u, _ = _measure(source, ps, score, np.ones(len(ps)), config.min_cell,
                                                    pop.reference_labels)
                                source_comparison, unweighted_comparison = ref, ref_u
                                rd = _draw(pop, ps, config.min_cell, config.bootstrap, draw_seed, ref=True)
                            delta = {f"delta_{m}": values[m] - source_comparison[m] for m in values}
                            metrics.append({
                                **item, "n": len(pop.labels), "households": pd.Series(pop.household).nunique(),
                                **values, **delta, "reference_eo": source_comparison["eo"],
                                **{f"unweighted_{m}": v for m, v in unweighted.items()},
                                **{f"delta_unweighted_{m}": unweighted[m] - unweighted_comparison[m]
                                   for m in unweighted},
                            })
                            _warn_records(groups, item, by_group, "SEX")
                            for attr in ("RAC1P", "intersection"):
                                _, rows = evaluate(pop.labels, p, score, group_values(pop.frame, attr),
                                                   pop.weight, config.min_cell, expected=None)
                                _warn_records(groups, item, rows, attr)
                            sdr = {}
                            if config.survey_replicates and pop.protocol in ("geographic", "temporal"):
                                sdr = survey_se(pop.labels, p, pop.groups, pop.frame[REPLICATES].to_numpy(),
                                                config.min_cell, values)
                            for i, metric in enumerate(INTERVAL_METRICS):
                                lo, hi = limits(d[:, i])
                                dlo, dhi = limits(d[:, i] - rd[:, i])
                                se = sdr.get(metric, np.nan)
                                intervals.append(dict(**item, metric=metric, estimate=values[metric],
                                                      lower=lo, upper=hi, delta=delta[f"delta_{metric}"],
                                                      delta_lower=dlo, delta_upper=dhi, survey_se=se,
                                                      survey_lower=max(0, values[metric] - 1.96 * se)
                                                      if np.isfinite(se) else np.nan,
                                                      survey_upper=min(1, values[metric] + 1.96 * se)
                                                      if np.isfinite(se) else np.nan))
                            paired_draws = d - rd
                            if pop.protocol != "source":
                                comparator_ids = ["logistic/erm"]
                                if method == "safr":
                                    comparator_ids.extend(["logistic/expgrad", "logistic/threshold",
                                                           "logistic/group_dro", "logistic/reweight",
                                                           "logistic/safr_stationary", "logistic/safr_uniform"])
                                for comparator in comparator_ids:
                                    key = (comparator, pop.key)
                                    if key in reference and comparator != method_id:
                                        _append_contrasts(contrasts, item, comparator, reference[key],
                                                          values, delta, d, paired_draws)
                                reference[(method_id, pop.key)] = (values, delta, d, paired_draws)
                            if pop.protocol != "source":
                                drift = decision_drift(source.groups, pop.groups, ps, p, source.weight, pop.weight)
                                shifts.append({**item, **summaries[pop.key], **drift})
                        except (ValueError, RuntimeError) as exc:
                            problem({**context, "domain": pop.key}, exc)
                            if pop.protocol == "source":
                                break
                except (ValueError, RuntimeError, OSError) as exc:
                    problem(context, exc)
                if model == "logistic" and len(failures) == failure_count:
                    records = [(buffer, buffer[offset:]) for buffer, offset in zip(buffers, offsets, strict=True)]
                    deterministic[method_id] = (
                        checkpoint_file, records, {k: v for k, v in reference.items() if k[0] == method_id},
                    )

    try:
        with threadpool_limits(limits=threads):
            for task in config.tasks:
                try:
                    run_task(task)
                except (OSError, ValueError, RuntimeError) as exc:
                    problem({"task": task}, exc)
        complete = bool(metrics) and not failures
    finally:
        elapsed = time.perf_counter() - start
        tables = {
            "metrics": pd.DataFrame(metrics), "groups": pd.DataFrame(groups),
            "shift": pd.DataFrame(shifts), "shift_features": pd.DataFrame(shift_features),
            "intervals": pd.DataFrame(intervals), "contrasts": pd.DataFrame(contrasts),
            "splits": pd.DataFrame(splits),
        }
        try:
            tables["domain_comparisons"] = domain_comparisons(tables["contrasts"])
            tables["forecasts"] = forecast(tables["shift"], tables["metrics"])
        except (ValueError, RuntimeError) as exc:
            problem({"stage": "aggregate analysis"}, exc)
            complete = False
        for name, table in tables.items():
            if not table.empty:
                table.to_csv(output / f"{name}.csv", index=False)
        metadata = {
            "name": config.name, "complete": complete,
            "seconds": round(elapsed, 3), "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                               / (2**20 if sys.platform == "darwin" else 1024), 1),
            "python": platform.python_version(), "os": platform.platform(), "cpu": platform.machine(),
            "threads": threads, "seeds": config.seeds, "sample_size": config.sample_size,
            "bootstrap": config.bootstrap, "survey_replicates": config.survey_replicates,
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "package_versions": {package: version(package) for package in
                                 ("folktables", "fairlearn", "numpy", "pandas", "scikit-learn", "scipy", "pyarrow")},
            "provenance": provenance, "failures": failures,
        }
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return complete


def _append_contrasts(rows, item, comparator, reference, values, delta, draws, degradation_draws):
    base, base_delta, base_draws, base_degradation_draws = reference
    for metric in CONTRAST_METRICS:
        i = INTERVAL_METRICS.index(metric)
        lo, hi = limits(degradation_draws[:, i] - base_degradation_draws[:, i])
        tlo, thi = limits(draws[:, i] - base_draws[:, i])
        rows.append(dict(**item, comparator=comparator, metric=metric,
                         effect=delta[f"delta_{metric}"] - base_delta[f"delta_{metric}"],
                         lower=lo, upper=hi, target_effect=values[metric] - base[metric],
                         target_lower=tlo, target_upper=thi))

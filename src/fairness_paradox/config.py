"""Experiment definitions and domain checks."""

from dataclasses import dataclass
from pathlib import Path
import re
import tomllib
from math import isfinite


@dataclass(frozen=True)
class Domain:
    state: str
    year: int

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z]{2}", self.state) or self.year not in (2018, 2019, 2021, 2022):
            raise ValueError(f"Unsupported state/year combination: {self.state} {self.year}")

    @property
    def key(self) -> str:
        return f"{self.year}-{self.state}"


@dataclass(frozen=True)
class Config:
    name: str
    tasks: tuple[str, ...]
    source: Domain
    geographic: tuple[Domain, ...]
    temporal: tuple[Domain, ...]
    heldout: frozenset[Domain]
    seeds: tuple[int, ...]
    sample_size: int
    bootstrap: int
    models: tuple[str, ...]
    methods: tuple[str, ...]
    stress_levels: tuple[float, ...]
    survey_replicates: bool
    split_seed: int
    sample_seed: int
    min_cell: int
    mlp_layers: tuple[int, ...]

    @classmethod
    def read(cls, path: Path) -> "Config":
        raw = tomllib.loads(path.read_text())
        source = Domain(**raw["source"])
        targets = raw.get("targets", {})
        geographic = tuple(Domain(s, source.year) for s in targets.get("geographic", []))
        temporal = tuple(Domain(source.state, y) for y in targets.get("temporal", []))
        heldout = frozenset(
            [Domain(s, source.year) for s in targets.get("heldout_states", [])]
            + [Domain(source.state, y) for y in targets.get("heldout_years", [])]
        )
        domains = (*geographic, *temporal)
        if source in domains or len(set(domains)) != len(domains):
            raise ValueError("Targets must be unique and different from the source.")
        if any(d.year <= source.year for d in temporal) or not heldout.issubset(domains):
            raise ValueError("Temporal targets must be later, and held-out domains must be targets.")
        seeds = tuple(raw["seeds"])
        if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
            raise ValueError("Specify unique nonnegative seeds.")
        if raw["sample_size"] < 0 or raw["bootstrap"] < 0 or raw.get("min_cell", 20) < 1:
            raise ValueError("Invalid sample size, bootstrap count, or subgroup minimum.")
        models, methods = tuple(raw["models"]), tuple(raw["methods"])
        tasks = tuple(raw["tasks"])
        levels = tuple(raw.get("stress_levels", []))
        if not tasks or not set(tasks).issubset({"ACSIncome", "ACSEmployment"}):
            raise ValueError("Specify at least one supported Folktables task.")
        for values in (tasks, models, methods, levels):
            if len(set(values)) != len(values):
                raise ValueError("Tasks, models, methods and shift levels must be unique.")
        if any(not isfinite(v) or not 0 < v <= 20 for v in levels):
            raise ValueError("Specify finite shift levels in (0, 20].")
        if not models or not methods or (set(methods) - {"erm"} and "logistic" not in models):
            raise ValueError("Mitigation comparisons require logistic regression.")
        years = [d.year for d in temporal if d in heldout]
        development_years = [d.year for d in temporal if d not in heldout]
        if years and development_years and min(years) <= max(development_years):
            raise ValueError("Held-out years must follow all temporal development years.")
        return cls(
            raw["name"], tasks, source, geographic, temporal, heldout, seeds,
            raw["sample_size"], raw["bootstrap"], models, methods,
            levels, raw.get("survey_replicates", False),
            raw.get("split_seed", 202611), raw.get("sample_seed", 1729), raw.get("min_cell", 20),
            tuple(raw.get("mlp_layers", [32, 16])),
        )

# Benchmark design and reproduction

The [protocol](reports/research_protocol.md) and [methods](reports/methodology.md) define the California 2018 ACS PUMS source, separate training/calibration/test households, and official Folktables ACSIncome and ACSEmployment tasks. The full evaluation covers eight states in 2018 and California 2019, 2021 and 2022, with four states and California 2022 held out from development. The full configuration caps task-domain computational samples at 40,000 eligible people per domain and uses five model seeds. See the [run configuration](results/full/config.toml) and [saved metadata](results/full/metadata.json).

The primary fairness estimand is the weighted equalized-odds gap, the larger absolute true-positive-rate or false-positive-rate difference between the two recorded sex codes. Balanced accuracy averages sensitivity and specificity. The study compared ordinary predictors, reweighing, ExpGrad, group-specific threshold optimization, Group DRO, SAFR and two SAFR ablations. The full run used 500 household bootstrap draws and 80 ACS replicate weights for target sensitivity. The resulting intervals condition on fitted models. [Scientific report](reports/scientific_report.md) · [SAFR objective and ablations](reports/safr_research.md) · [Prior work](reports/literature_review.md)

The employment ExpGrad change in California 2022 was +3.44 points with a 95% conditional interval [−0.86, +4.55]. Weighted and unweighted analyses can reverse direction. For geographic income, SAFR reduced the mean gap by 0.44 points versus logistic ERM, with a 0.84-point balanced-accuracy cost. The four paired state intervals included zero. See [metrics](results/full/metrics.csv.gz), [intervals](results/full/intervals.csv.gz), [paired contrasts](results/full/contrasts.csv.gz), [forecasts](results/full/forecasts.csv), and [limitations](reports/limitations.md).

## Reproduce

Use Python 3.12.12 and uv. Acquire public state-person ZIPs from [US Census ACS PUMS](https://www.census.gov/programs-surveys/acs/microdata.html), either through the CLI or in the offline layout `data/raw/<year>-<STATE>.zip`. Supply `--data` to use a separate local cache directory. The earlier geography and light runs used three seeds and 120 and 150 bootstrap draws respectively. The full archived run is a completed bounded CPU experiment.

```sh
uv sync --locked --all-extras
uv run --locked --all-extras pytest -q
uv run --locked fairness-paradox run --config configs/geography.toml --download --out runs/geography
uv run --locked fairness-paradox run --config configs/light.toml --download --out runs/light
uv run --locked fairness-paradox run --config configs/full.toml --download --out runs/full
uv run --locked fairness-paradox figures --run runs/full --out runs/full/figures
```

The release includes aggregate metrics, intervals, domain and shift evidence, and figures. The detailed subgroup count tables include unstable small cells and stay out of the public archive. The dashboard can show those tables for a local run. Source microdata and fitted checkpoints are acquired or produced locally. Use the Census attribution and source documentation for ACS and the [literature review](reports/literature_review.md) for Folktables. The project code is available under the [MIT License](LICENSE).

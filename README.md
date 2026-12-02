# Algorithmic Fairness Paradox

A model’s errors can be similar across groups in one population and diverge in another. This project asks how such gaps change when models move between US states or survey years. It studies income and employment labels in real American Community Survey data and runs controlled stress tests on top of those data.

## What the study found

- For one employment model, the difference between groups’ error rates rose from **0.57 percentage points** in California 2018 to **2.61** on average across four held-out states and **4.01** in California 2022. The California change had a wide interval that crossed zero.
- A forecasting approach that looked for changes in inputs and predictions did not consistently beat a historical-average baseline. In one controlled test, a change in the relationship between inputs and outcomes sharply widened the gap while the measured input and prediction summaries stayed the same.
- The proposed mitigation, SAFR, narrowed the income gap on average in the held-out states at an accuracy cost. The study found no reliable overall improvement across tasks and populations.

The main gap is the larger of two error-rate differences between the two recorded ACS sex categories. Results also depend on survey weights, the chosen gap and the populations covered.

![Change in error-rate gaps across held-out populations](results/full/figures/eo_change_heatmap.png)

## Open the results

Use Python 3.12 and uv. The dashboard opens archived aggregate runs from the project directory.

```sh
uv sync --locked --all-extras
uv run --locked --extra dashboard streamlit run dashboard/app.py --server.address 127.0.0.1
```

See the [technical guide](TECHNICAL.md), [scientific report](reports/scientific_report.md), and [limitations](reports/limitations.md).

The project code is available under the [MIT License](LICENSE).

# Algorithmic Fairness Paradox

## Research question

How well do fairness interventions transfer when a model trained on one population is applied to another? We tested whether models with small California 2018 equalized-odds gaps showed larger gaps across states, later years, or controlled shifts. We also tested whether unlabeled target statistics predicted gap changes and whether a source-only method improved the trade-off between disparity and predictive performance.

## Design

We used ACS 1-year PUMS microdata and official ACSIncome and ACSEmployment labels. The final benchmark evaluated eight states in 2018 and California in 2019, 2021 and 2022. Georgia, Illinois, Pennsylvania, Washington, and California 2022 were held out from method development. The final configuration capped each task and domain at 40,000 eligible records and used five model seeds. Preprocessing and base models fitted California 2018 training households only. Methods requiring calibration used disjoint California 2018 households. The source test split was also household-disjoint. Target person weights defined the primary estimands.

The primary gap was equalized odds between the two recorded ACS sex codes, defined as the larger of the absolute TPR and FPR differences. A positive signed change indicates a larger gap than the model's California 2018 test gap. Balanced accuracy gives equal weight to sensitivity and specificity. Counts and rates for race and sex-by-race groups were examined separately. Each domain contributed one seed-averaged result to descriptive summaries and geographic tests. The full run used 500 household bootstrap draws per estimate and paired contrast, plus the 80 ACS replicates for target sensitivity. [Methods and formulas](methodology.md) · [Research protocol](research_protocol.md)

We compared four unmitigated predictors and five standard logistic configurations including ERM, reweighing, ExpGrad, threshold optimization, and Group DRO. We also tested SAFR, a source-only LP that mixes score thresholds across a set of age-tilted calibration distributions, and two ablations. The label-free forecaster used marginal input, group and decision drift to predict EO changes, with prior domain labels available for fitting the forecaster. [Baseline pilot results](baseline_results.md) · [SAFR objective and ablations](safr_research.md) · [Literature review](literature_review.md)

## Observed results

### How well did source fairness transfer?

Employment ExpGrad had a California 2018 source gap of 0.57 percentage points. It rose to 2.61 points on average across the four held-out states and 4.01 points in California 2022. The source point estimate satisfied illustrative tolerances of 1, 2, and 5 points. Among the five held-out populations, zero, two, and five, respectively, satisfied those tolerances. The change for California 2022 was +3.44 points, with a conditional 95% household bootstrap interval of [−0.86, +4.55] points. These descriptive threshold crossings show how a small source disparity can coexist with larger target estimates. The interval leaves the magnitude and direction uncertain for that target.

Threshold optimization had a smaller employment target EO than ExpGrad in both cohorts, with a 1.50-point gap and balanced accuracy of 79.12% in the held-out states and 77.64% in California 2022. It required the target SEX code per person. Among the established group-blind employment methods, ExpGrad had the lowest absolute target EO. The unweighted analysis yielded a smaller employment ExpGrad change of +0.41 points across held-out states and +0.95 in 2022. For unmitigated employment logistic regression, the geographic mean change flipped from +1.64 weighted to −1.47 unweighted. The survey estimand matters.

Income results depended on the domain and metric. Logistic regression's source EO was 1.64 points, compared with 0.82 in Georgia, 1.52 in Illinois, 2.63 in Pennsylvania, 2.59 in Washington, and 0.94 in California 2022. Its demographic parity difference grew by an average of 3.84 points across the held-out states while EO grew by 0.25. Its equal opportunity gap averaged 0.42 points across those states, with a larger FPR component on average. [Metrics](../results/full/metrics.csv.gz) · [Intervals](../results/full/intervals.csv.gz)

![Equalized-odds changes across held-out domains](../results/full/figures/eo_change_heatmap.png)

### Can observable shift predict fairness degradation?

| Task | Evaluation | Ridge MAE (pp) | Historical mean MAE (pp) |
|---|---|---:|---:|
| ACSIncome | Four held-out states | 0.73 | 0.72 |
| ACSEmployment | Four held-out states | 1.65 | 1.52 |
| ACSIncome | California 2022 | 0.24 | 0.38 |
| ACSEmployment | California 2022 | 3.77 | 0.23 |

Both geographic forecasts used four development states. Each temporal forecast used only two prior years. The ridge model did not consistently improve on the historical mean. Employment's leave-one-state-out error was 10.52 points, compared with 3.11 for the mean. We report the raw extrapolations and their errors. The evaluation requires target labels after forecasting to measure accuracy. [Forecasts](../results/full/forecasts.csv)

In a controlled conditional shift, changing only the label mechanism increased ERM EO by 36.13 points for income and 37.82 for employment at the highest intensity. Every observable drift statistic was exactly zero. Those paired synthetic worlds demonstrate that the chosen observables cannot identify EO changes when the label mechanism can change arbitrarily. Pure group-composition shifts preserved EO to floating-point precision. This follows from invariance of the conditional error rates within groups. [Controlled shifts](../results/full/figures/controlled_shifts.svg) · [Shift summaries](../results/full/shift.csv.gz)

### Did SAFR improve the trade-off?

Values are percentages except ΔEO, which is in percentage points. Each geographic value averages four equally weighted held-out domains. Methods are averaged over their reported seeds before averaging domains.

| Task and held-out cohort | Method | Target EO | ΔEO | Target balanced accuracy |
|---|---|---:|---:|---:|
| Income, states | Logistic ERM | 1.89 | +0.25 | 79.32 |
| Income, states | ExpGrad | 1.93 | +0.39 | 79.30 |
| Income, states | SAFR | 1.45 | −0.09 | 78.48 |
| Income, states | SAFR stationary ablation | 1.41 | 0.00 | 77.39 |
| Income, California 2022 | Logistic ERM | 0.94 | −0.70 | 78.90 |
| Income, California 2022 | SAFR | 1.92 | +0.38 | 77.60 |
| Employment, states | Logistic ERM | 7.36 | +1.64 | 81.32 |
| Employment, states | ExpGrad | 2.61 | +2.04 | 79.78 |
| Employment, states | SAFR | 7.06 | +1.26 | 79.78 |
| Employment, California 2022 | ExpGrad | 4.01 | +3.44 | 78.29 |
| Employment, California 2022 | SAFR | 7.82 | +2.02 | 78.12 |

For geographic income, SAFR lowered the target gap relative to ERM in each held-out state, by a mean of 0.44 points at a 0.84-point balanced-accuracy cost. The mean paired difference in degradation was −0.34 points. For Washington, the estimated target gap reduction was 0.52 points with a 95% household interval for SAFR minus ERM of [−0.97, +0.12]. All four corresponding intervals included zero. The four-state exact sign test for paired degradation had p = 0.125 and Holm-adjusted p = 1.00 across the 64 comparisons. Four states cannot give a two-sided exact sign-test p-value below 0.125 in the absence of ties. The study found no statistically established overall improvement.

The ablations did not isolate a reliable advantage of the worst-case objective. The stationary policy attained a slightly smaller geographic income gap with a 1.09-point accuracy cost relative to SAFR. The mean-penalty ablation stayed within 0.12 points of SAFR's mean absolute EO across the geographic cohorts for either task. On the largest employment age-by-sex tilt, SAFR reduced degradation to 16.83 points from 23.65 for ERM and 36.77 for the stationary ablation, while the mean-penalty ablation reached 16.31. On the income age-by-sex tilt, the stationary ablation had less degradation than SAFR. This pattern supports testing within-group covariate stress, while leaving the proposed minimax advantage unconfirmed. [Paired contrasts](../results/full/contrasts.csv.gz) · [Domain tests](../results/full/domain_comparisons.csv) · [Trade-off figure](../results/full/figures/heldout_tradeoffs.svg)

## Interpretation and limitations

The study found examples of both increasing and decreasing disparities under real shifts. The effects depend on the task, method, metric, and population weights. Several source-fair employment results moved above a one-point EO tolerance, and the controlled label shift showed a failure mode that unlabeled shift summaries cannot detect. SAFR met its descriptive geographic income criterion against the established group-blind logistic baselines. Its temporal income results and employment gaps ruled out the proposed broad advantage in this benchmark. Prior work already formulated robust fairness over reweighted source distributions, so the evaluated policy is an empirical variant with no claim of novelty. [Literature review](literature_review.md) · [SAFR analysis](safr_research.md)

The held-out evaluation includes four geographically selected states and one later year in one state. The percentile intervals condition on the fitted models and can be biased upward near a zero gap. Subgroup estimates are limited by small cells. Across the full table, the instability rule flagged 8,415 of 26,510 race rows and 18,645 of 51,700 sex-by-race rows. These counts include repeated methods, seeds and stress conditions. The nominal income threshold, survey methods, recoding, and reweighting can all affect interpretation. [Limitations](limitations.md)

## Reproducibility record

The final full run completed in 420.34 seconds with peak RSS of 3,727.2 MiB on one numerical-library thread of a 16 GB Apple M1 Pro running Fedora ARM64. It exported 3,080 model-by-population results, 18,480 interval rows, 8,640 paired effect rows, and 18 forecasts. The twelve raw public archives total about 463 MiB. The completed runs have aggregate tables, configuration snapshots, dataset checksums and local checkpoints. A preceding full run had inconsistent employment preprocessing across cold and warm caches and was superseded. Corrected cold and warm validation runs on both real tasks produced identical tables. [Run metadata](../results/full/metadata.json) · [Reproduction commands](../README.md)

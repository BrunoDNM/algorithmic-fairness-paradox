# Baseline results

## First geographic run

The 8,000-record run used the official ACSIncome label, California 2018 training and test partitions, and the four specified states. The final rerun is archived with the relationship harmonization used by the larger experiments in [geography results](../results/geography). The initial run completed before the temporal schema issue was discovered. At that point California test EO was 5.36 percentage points and all four targets had smaller gaps. The comparable 8,000-row rerun after harmonization retained that direction, with a California gap of 5.61 points and state gaps from 0.82 to 4.29. The 12,000-row pilot below reversed the direction of the mean geographic change. The contrast illustrates sensitivity to the computational sample and fitted model.

## Exploratory 12,000-record pilot

The table reports survey-weighted point estimates, averaged over seeds and then equally over target domains. EO and balanced accuracy are percentages. ΔEO is measured in percentage points relative to the California 2018 test value for each method.

| Task | Method | Source EO | Geographic EO | Geographic ΔEO | Temporal EO | Temporal ΔEO |
|---|---|---:|---:|---:|---:|---:|
| ACSIncome | Logistic ERM | 0.40 | 2.16 | +1.76 | 2.03 | +1.63 |
| ACSIncome | ExpGrad | 0.49 | 2.07 | +1.58 | 1.84 | +1.36 |
| ACSIncome | Threshold optimizer | 6.37 | 4.73 | −1.64 | 4.87 | −1.50 |
| ACSIncome | Group DRO | 0.87 | 2.15 | +1.29 | 1.80 | +0.93 |
| ACSEmployment | Logistic ERM | 10.17 | 6.44 | −3.73 | 9.66 | −0.52 |
| ACSEmployment | ExpGrad | 5.60 | 2.88 | −2.72 | 5.19 | −0.41 |
| ACSEmployment | Threshold optimizer | 10.49 | 4.51 | −5.98 | 8.03 | −2.46 |
| ACSEmployment | Group DRO | 9.49 | 5.93 | −3.56 | 9.09 | −0.40 |

For ACSIncome, ExpGrad's positive mean change coexisted with lower target EO than the threshold optimizer's. For California to Florida at seed 13, ExpGrad's gap increased by 2.53 points, with a 95% household bootstrap interval of about [−3.91, +3.03] points. The four geographic changes were consistent in direction at this sample size but their separate intervals crossed zero. The percentile interval on the source gap itself excluded the small point estimate. This illustrates the behavior of a maximum of absolute rate differences near zero, where resampling biases the distribution away from zero.

Under the strongest age-by-sex covariate shift, ExpGrad EO increased by 23.01 points for income and 34.81 points for employment. The strongest simulated label change caused a 29.28-point income increase and a 36.11-point employment increase for ExpGrad while leaving the observable inputs and predictions fixed. A pure composition change left its EO unchanged within numerical precision.

The pilot leave-one-state-out forecast had mean absolute error of 0.83 points for income and 6.60 points for employment. The historical mean comparator yielded 0.77 and 2.89 points respectively. This motivated keeping the forecast model simple and treating it as a test of predictive reliability on few domains. [Pilot results](../results/light)

## Failure and retries

The first expanded run stopped at California 2019 because the archive uses RELSHIPP where Folktables 0.0.12 expects RELP. The error was `KeyError: "['RELP'] not in index"`. The documented shared code crosswalk resolved this, and both temporal pilot years completed for both tasks. The reported full run replaced two interrupted implementation runs while the bootstrap, replicate, and paired contrast calculations were being revised. Their partial output was excluded from inference.

A completed pre-fix full run exposed an additional cache-state issue. In pandas, fresh CSV chunks represented missing categories as NaN and Parquet represented the same entries as None. The categorical pipeline handled those differently. The reported runs normalize both to NaN before imputation. The pipeline test checks transform equality for both representations, and a manual check on 5,000 actual ACS rows together with a separate 5,000-row training sample produced exact equality. Corrected pilot EO estimates matched the prior warm-cache pilot exactly. A separate, end-to-end California-to-Michigan run on both real tasks reproduced every exported CSV exactly when run from a cold and then a warm cache. No algorithm settings changed after the cache issue was found.

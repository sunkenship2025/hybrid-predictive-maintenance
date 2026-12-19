# Hybrid Predictive Maintenance

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

Estimate the remaining useful life of simulated turbofan engines and explore how their sensor profiles change as they degrade. The project pairs an auditable C-MAPSS benchmark with the team's notebooks on degradation-stage classification, RUL regression, and risk scoring.

## Reproduce the benchmark

Use Python 3.11 or 3.12. The raw C-MAPSS files are included in [data](data), so this run requires no credentials, external service, or saved model.

```sh
python -m pip install -r requirements-benchmark.txt
python -m maintenance.benchmark --subset all --output results
```

Use `--subset FD001` for a shorter run. The command writes [metrics](results/metrics.json), a [prediction for each held-out engine](results/predictions.csv), and the chart above. It leaves the original notebook artifacts and raw files in place.

## Official test results

| Dataset | Engines | Lifetime RMSE | Previous RMSE | Blend RMSE | Blend MAE | Overestimate above 10 cycles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 | 39.85 | 14.52 | **12.53** | 8.85 | 23.00% → 17.00% |
| FD002 | 259 | 41.56 | 26.25 | **24.09** | 15.38 | 18.53% → 13.51% |
| FD003 | 100 | 48.35 | 14.85 | **12.19** | 8.87 | 17.00% → 15.00% |
| FD004 | 248 | 61.46 | 26.31 | **24.54** | 16.62 | 22.18% → 16.94% |

The [previous model](https://github.com/sunkenship2025/hybrid-predictive-maintenance/blob/5e7c21c/results/metrics.json) learns a sensor mean and scale for each rounded value of operating setting 1. It uses trailing 15-cycle averages and changes. The new model also measures how much each engine has changed since startup.

1. Hold out 20% of the training engines. Learn sensor offsets on the remaining engines.
2. Compute a running average for each engine through cycle 20. Freeze this reference after cycle 20. Subtract it from an exponentially weighted sensor average with a span of 12 cycles.
3. Fit a second regressor to the recent readings and their differences from the reference. Average its estimates with the previous model.
4. Compare four methods at 25%, 50%, 75% and 90% of each validation engine's life. Include raw features, the previous model, a ten-cycle average of predicted failure dates and the blend. Use the lowest pooled validation RMSE.

All four subsets selected the blend. The [age breakdown](results/metrics.json) shows where estimates are less reliable. Life fractions select evaluation rows only. The model never receives the failure date. The official test engines have been evaluated before. Confirm the results on new engines.

Errors are in cycles and lower is better. The baseline subtracts the observed cycle from the median training-engine lifetime. The model uses gradient boosting over sensor levels, trailing means and lagged changes. For each test engine, evaluation uses its last observed cycle and the supplied reference life. The included FD004 reference has 248 test engines.

```mermaid
flowchart LR
  A["C-MAPSS sensor histories"] --> B["Past-only features by engine"]
  B --> C["Engine-level validation split"]
  C --> D["Train on all training engines"]
  D --> E["Score official truncated test engines"]
  E --> F["Metrics, predictions and chart"]
```

At prediction time, each window uses only current and earlier cycles from the same engine. Validation holds out entire engines and scores four prefixes per engine. Training targets are capped at 125 cycles. Official test labels stay uncapped and are used only for evaluation. The benchmark uses simulated telemetry, with scope for model comparison and experimentation. Field maintenance decisions would require independently validated assets and operations data.

The metrics report also includes a validation baseline for each subset. It calculates the typical engine life from the validation fit group. It scores the baseline and the sensor model on the same held-out engine prefixes.

![Compare model and baseline test error across the four C-MAPSS subsets.](results/rul-benchmark.png)

## Explore the original experiments

| Path | Contents |
| --- | --- |
| [Data cleaning](notebooks/01_data_cleaning.ipynb) and [clustering](notebooks/02_clustering.ipynb) | Preprocessing and exploratory degradation clusters |
| [Stage classification](notebooks/phase3) | Supervised models using the project's corrected cluster labels |
| [RUL regression](notebooks/phase4) | Original regressors and diagnostic plots |
| [Risk scoring](notebooks/phase5) | Original risk experiments for FD001 and FD003 |
| [maintenance/benchmark.py](maintenance/benchmark.py) | Runnable benchmark from raw sensor files |

[NASA C-MAPSS dataset documentation](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data) · [Project contributors](report/contributors.txt)

![Compare sensor profiles by operating stage.](figures/FD002_Stage_TimeProfile.png)

![Inspect the recorded clusters in principal-component space.](figures/FD002_PCA_KMeans.png)

## Workflow overview

![Remaining-life benchmark](docs/workflow.svg)

1. Read C-MAPSS data.
2. Prepare sensor features.
3. Estimate useful life.
4. Compare test errors.

## Quick check

1. Run the benchmark against the four C-MAPSS subsets.
2. Open the metrics report.
3. Compare the sensor model with the lifetime baseline.
4. Read the result for each subset.

**Expected result.** The report contains scores for FD001, FD002, FD003, and FD004. Review each subset before you compare models.

**If the check fails.** Check that the input directory contains the C-MAPSS train, test, and remaining-life files for each requested subset.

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

| Dataset | Test engines | Lifetime baseline RMSE | Prior sensor RMSE | Adjusted RMSE | Adjusted MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | 100 | 39.85 | 19.75 | **14.52** | 10.52 |
| FD002 | 259 | 41.56 | 27.91 | **26.25** | 17.44 |
| FD003 | 100 | 48.35 | 18.34 | **14.85** | 10.70 |
| FD004 | 248 | 61.46 | 28.61 | **26.31** | 18.53 |

The [prior run](https://github.com/sunkenship2025/hybrid-predictive-maintenance/blob/b172877/results/metrics.json) used five-cycle windows. The new candidate estimates the sensor mean and scale for each rounded value of operating setting 1. It uses 15-cycle trailing averages and changes. Both the normalization and the estimator fit only on training engines. The candidate with the lower validation RMSE wins for each subset. All four validation splits selected the adjusted model. The official test sets have been evaluated before, so these comparisons need confirmation on new engines.

The [metrics file](results/metrics.json) also records how often the forecast exceeds the actual life by more than 10 cycles. On the official tests, the model crosses this threshold for 23.00% of FD001, 18.53% of FD002, 17.00% of FD003 and 22.18% of FD004. Use this measure to inspect optimistic errors. The threshold serves only as a diagnostic.

Errors are in cycles and lower is better. The baseline subtracts the observed cycle from the median training-engine lifetime. The model uses gradient boosting over sensor levels, trailing means and lagged changes. For each test engine, evaluation uses its last observed cycle and the supplied reference life. The included FD004 reference has 248 test engines.

```mermaid
flowchart LR
  A["C-MAPSS sensor histories"] --> B["Past-only features by engine"]
  B --> C["Engine-level validation split"]
  C --> D["Train on all training engines"]
  D --> E["Score official truncated test engines"]
  E --> F["Metrics, predictions and chart"]
```

At prediction time, each window uses only current and earlier cycles from the same engine. Validation holds out entire engines and scores a truncated prefix from each. Training targets are capped at 125 cycles. Official test labels stay uncapped and are used only for evaluation. The benchmark uses simulated telemetry, with scope for model comparison and experimentation. Field maintenance decisions would require independently validated assets and operations data.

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

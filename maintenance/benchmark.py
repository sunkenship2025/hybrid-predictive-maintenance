"""Train a causal sensor-based RUL model and evaluate official C-MAPSS test engines."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["engine", "cycle", "setting_1", "setting_2", "setting_3", *SENSORS]
ROOT = Path(__file__).resolve().parents[1]


def load_cycles(path):
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS) or frame.empty or not np.isfinite(frame).to_numpy().all():
        raise ValueError(f"{path.name} must contain finite rows with {len(COLUMNS)} columns.")
    frame.columns = COLUMNS
    frame = frame.sort_values(["engine", "cycle"]).reset_index(drop=True)
    if not np.array_equal(frame["engine"].unique(), np.arange(1, frame["engine"].nunique() + 1)):
        raise ValueError(f"{path.name}: engine IDs must be consecutive integers starting at 1.")
    cycle = frame.groupby("engine").cumcount() + 1
    if not frame["cycle"].eq(cycle).all():
        raise ValueError(f"{path.name}: each engine needs one row per cycle starting at 1.")
    return frame


def load_reference(path, engines):
    values = pd.read_csv(path, sep=r"\s+", header=None)
    if values.shape != (engines, 1) or not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError(f"{path.name}: expected one nonnegative finite RUL per engine, in ID order.")
    return values.iloc[:, 0].to_numpy()


def features(frame):
    groups = frame.groupby("engine", sort=False)
    means = groups[SENSORS].rolling(5, min_periods=1).mean().droplevel(0).reindex(frame.index)
    lag = groups[SENSORS].diff(5).fillna(0.0)
    return pd.concat([frame.drop(columns="engine"), means.add_suffix("_mean5"), lag.add_suffix("_delta5")], axis=1)


def adjusted_features(frame, fit):
    """Learn operating-condition offsets exclusively on the fitting engines."""
    groups = fit.groupby(fit["setting_1"].round())[SENSORS]
    regime = frame["setting_1"].round()
    center = groups.mean().reindex(regime).set_axis(frame.index).fillna(fit[SENSORS].mean())
    scale = groups.std().reindex(regime).set_axis(frame.index).fillna(fit[SENSORS].std())
    scaled = (frame[SENSORS] - center) / scale.mask(scale < 1e-6, 1.0)
    engines = scaled.groupby(frame["engine"], sort=False)
    smooth = engines.rolling(15, min_periods=1).mean().droplevel(0).reindex(frame.index)
    delta = smooth - smooth.groupby(frame["engine"]).shift(15)
    return pd.concat([frame[["cycle"]], scaled, smooth.add_suffix("_mean15"),
                      delta.fillna(0).add_suffix("_delta15")], axis=1)


def score(actual, predicted):
    error = predicted - actual
    penalty = np.expm1(np.where(error < 0, -error / 13, error / 10))
    return {
        "mae_cycles": round(float(mean_absolute_error(actual, predicted)), 3),
        "rmse_cycles": round(float(root_mean_squared_error(actual, predicted)), 3),
        "overestimate_gt10_pct": round(float(np.mean(error > 10) * 100), 2),
        "phm_score": round(float(penalty.sum()), 3),
    }


def baseline(cycles, lifetimes):
    return np.maximum(0, np.median(lifetimes) - cycles)


def estimator():
    return HistGradientBoostingRegressor(max_iter=140, max_leaf_nodes=25, l2_regularization=0.2,
                                         early_stopping=False, random_state=42)


def evaluate(subset, data_dir):
    train = load_cycles(data_dir / f"train_{subset}.txt")
    test = load_cycles(data_dir / f"test_{subset}.txt")
    actual = load_reference(data_dir / f"RUL_{subset}.txt", test["engine"].nunique())
    max_cycle = train.groupby("engine")["cycle"].transform("max")
    y = max_cycle - train["cycle"]
    train_features = features(train)
    fit_rows, heldout_rows = next(GroupShuffleSplit(test_size=.2, random_state=42).split(
        train_features, y, groups=train["engine"]
    ))
    # Score an observed prefix of each withheld engine to avoid the last-row RUL=0 shortcut.
    heldout = train.iloc[heldout_rows]
    prefix_end = (max_cycle.loc[heldout.index] * .70).round().clip(lower=1)
    heldout_index = heldout.index[heldout["cycle"].eq(prefix_end)]
    fit_target = y.clip(upper=125)
    validation_model = estimator().fit(train_features.iloc[fit_rows], fit_target.iloc[fit_rows])
    val_prediction = np.maximum(0, validation_model.predict(train_features.loc[heldout_index]))
    validation = score(y.loc[heldout_index].to_numpy(), val_prediction)
    fit_lifetimes = train.iloc[fit_rows].groupby("engine")["cycle"].max().to_numpy()
    validation_naive = baseline(train.loc[heldout_index, "cycle"].to_numpy(), fit_lifetimes)

    # Choose the recipe before scoring the official test engines.
    adjusted = adjusted_features(train, train.iloc[fit_rows])
    candidate = estimator().fit(adjusted.iloc[fit_rows], fit_target.iloc[fit_rows])
    candidate_val = score(y.loc[heldout_index].to_numpy(),
                          np.maximum(0, candidate.predict(adjusted.loc[heldout_index])))
    use_adjusted = candidate_val["rmse_cycles"] < validation["rmse_cycles"]
    if use_adjusted:
        train_features = adjusted_features(train, train)
        test_features = adjusted_features(test, train)
    else:
        test_features = features(test)
    model = estimator().fit(train_features, fit_target)
    last = test.groupby("engine", sort=True).tail(1)
    predicted = np.maximum(0, model.predict(test_features.loc[last.index]))
    naive = baseline(last["cycle"].to_numpy(), train.groupby("engine")["cycle"].max().to_numpy())
    summary = {
        "train_engines": int(train["engine"].nunique()), "validation_engines": len(heldout_index),
        "test_engines": len(last), "validation_model": candidate_val if use_adjusted else validation,
        "selected_recipe": "condition_adjusted" if use_adjusted else "raw",
        "validation_candidates": {"raw": validation, "condition_adjusted": candidate_val},
        "validation_baseline": score(y.loc[heldout_index].to_numpy(), validation_naive),
        "official_test_model": score(actual, predicted), "official_test_baseline": score(actual, naive),
    }
    rows = pd.DataFrame({
        "subset": subset, "engine": last["engine"].to_numpy(), "observed_cycles": last["cycle"].to_numpy(),
        "actual_rul": actual, "predicted_rul": predicted.round(3), "baseline_rul": naive.round(3),
    })
    return summary, rows


def plot_results(results, target):
    labels = list(results)
    model = [item["official_test_model"]["rmse_cycles"] for item in results.values()]
    base = [item["official_test_baseline"]["rmse_cycles"] for item in results.values()]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, 4.5), facecolor="#f3efe6", layout="constrained")
    ax.set_facecolor("#f3efe6")
    old = ax.bar(x - .18, base, .32, label="Median-lifetime baseline", color="#a89e8b")
    new = ax.bar(x + .18, model, .32, label="Sensor model", color="#34578c")
    ax.bar_label(old, fmt="%.1f", padding=4, fontsize=9)
    ax.bar_label(new, fmt="%.1f", padding=4, fontsize=9)
    ax.set_ylim(0, max(*model, *base) * 1.25)
    ax.set_xticks(x, labels)
    ax.set_ylabel("RMSE in cycles · lower is better")
    ax.set_title("Remaining life at the last observed cycle", loc="left", fontsize=18, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#d7d0c3", alpha=.75)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.savefig(target, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=[*SUBSETS, "all"], default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    metrics, predictions = {}, []
    with threadpool_limits(limits=4):
        for subset in SUBSETS if args.subset == "all" else (args.subset,):
            metrics[subset], rows = evaluate(subset, args.data_dir)
            predictions.append(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.concat(predictions, ignore_index=True).to_csv(args.output / "predictions.csv", index=False)
    plot_results(metrics, args.output / "rul-benchmark.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

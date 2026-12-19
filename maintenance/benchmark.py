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


PREFIXES = (.25, .50, .75, .90)


def validation_indices(heldout):
    """Sample each withheld trajectory at several ages, using length only for scoring."""
    lengths = heldout.groupby("engine")["cycle"].transform("max")
    return {
        fraction: heldout.index[heldout["cycle"].eq((lengths * fraction).round().clip(lower=1))]
        for fraction in PREFIXES
    }


def smooth_life(frame, predictions, window=10):
    """Average predicted failure cycles, then subtract the current cycle."""
    end_of_life = frame["cycle"] + np.asarray(predictions)
    mean = end_of_life.groupby(frame["engine"], sort=False).rolling(window, min_periods=1).mean()
    return (mean.droplevel(0).reindex(frame.index) - frame["cycle"]).clip(lower=0)


def wear_features(frame, fit):
    """Measure drift from the first 20 readings, using shorter prefixes at startup."""
    adjusted = adjusted_features(frame, fit)
    levels = adjusted[SENSORS]
    keys = frame["engine"]
    first = levels.where(frame["cycle"] <= 20, axis=0)
    initial = first.groupby(keys, sort=False).expanding().mean().droplevel(0).reindex(frame.index)
    recent = levels.groupby(keys, sort=False).ewm(span=12, adjust=False).mean().droplevel(0).reindex(frame.index)
    return pd.concat([frame[["cycle"]], recent.add_suffix("_recent"),
                      (recent - initial).add_suffix("_wear")], axis=1)


def predict_paths(fit, target, observed, transform):
    if transform is features:
        x, inputs = features(fit), features(observed)
    else:
        x, inputs = transform(fit, fit), transform(observed, fit)
    model = estimator().fit(x, target)
    return pd.Series(model.predict(inputs), index=observed.index).clip(lower=0)


def evaluate(subset, data_dir):
    train = load_cycles(data_dir / f"train_{subset}.txt")
    y = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
    fit_rows, heldout_rows = next(GroupShuffleSplit(test_size=.2, random_state=42).split(
        train, groups=train["engine"]
    ))
    fit, heldout = train.iloc[fit_rows], train.iloc[heldout_rows]
    prefixes = validation_indices(heldout)
    indices = np.concatenate(list(prefixes.values()))
    fit_target = y.clip(upper=125)
    raw = predict_paths(fit, fit_target.loc[fit.index], heldout, features)
    adjusted = predict_paths(fit, fit_target.loc[fit.index], heldout, adjusted_features)
    wear = predict_paths(fit, fit_target.loc[fit.index], heldout, wear_features)
    paths = {
        "raw": raw,
        "condition_adjusted": adjusted,
        "trajectory": smooth_life(heldout, adjusted),
        "wear_blend": (adjusted + wear) / 2,
    }
    validation = {key: score(y.loc[indices].to_numpy(), path.loc[indices].to_numpy())
                  for key, path in paths.items()}
    selected = min(validation, key=lambda key: validation[key]["rmse_cycles"])
    fit_lifetimes = fit.groupby("engine")["cycle"].max().to_numpy()
    validation_naive = baseline(train.loc[indices, "cycle"].to_numpy(), fit_lifetimes)

    test = load_cycles(data_dir / f"test_{subset}.txt")
    last = test.groupby("engine", sort=True).tail(1)
    path = predict_paths(train, fit_target, test, features if selected == "raw" else adjusted_features)
    if selected == "wear_blend":
        path = (path + predict_paths(train, fit_target, test, wear_features)) / 2
    if selected == "trajectory":
        path = smooth_life(test, path)
    predicted = path.loc[last.index].to_numpy()
    actual = load_reference(data_dir / f"RUL_{subset}.txt", len(last))
    naive = baseline(last["cycle"].to_numpy(), train.groupby("engine")["cycle"].max().to_numpy())
    summary = {
        "train_engines": int(train["engine"].nunique()), "validation_engines": heldout["engine"].nunique(),
        "test_engines": len(last), "validation_model": validation[selected],
        "selected_recipe": selected, "validation_candidates": validation,
        "validation_by_age": {
            f"{fraction:.0%}": score(y.loc[idx].to_numpy(), paths[selected].loc[idx].to_numpy())
            for fraction, idx in prefixes.items()
        },
        "validation_baseline": score(y.loc[indices].to_numpy(), validation_naive),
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

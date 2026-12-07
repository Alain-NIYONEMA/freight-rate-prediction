from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.evaluation import TIME_FOLDS, metrics, time_split
from src.features import build_city_lookup, build_daily_market, clean, make_features
from src.model import FreightRateModel, linear_base, trimmed_least_squares, years_since_origin

BACKTEST_FOLDS = [("train Jan-Apr -> test May-Jun", "2025-05-01", "2025-06-30")] + TIME_FOLDS
UNSEEN_CITY_COUNT = 8


def label_outlier_mask(df: pd.DataFrame) -> np.ndarray:
    design = linear_base(make_features(df)).assign(years=years_since_origin(df)).to_numpy()
    _, _, keep = trimmed_least_squares(design, np.log(df["posted_rate"].to_numpy()))
    return keep


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    rate_per_mile = (train["posted_rate"] / train["distance"]).groupby(train["equipment"]).median()
    return (test["distance"] * test["equipment"].map(rate_per_mile)).to_numpy()


def score_block(actual, predicted, clean_mask) -> dict:
    return {
        "clean_rows": metrics(actual[clean_mask], predicted[clean_mask]),
        "all_rows": metrics(actual, predicted),
        "bias_%": float(100 * np.mean(np.log(predicted[clean_mask] / actual[clean_mask]))),
    }


def run_backtests(df: pd.DataFrame, clean_mask: np.ndarray) -> dict:
    y = df["posted_rate"].to_numpy()
    results = {}
    for name, start, end in BACKTEST_FOLDS:
        train_mask, test_mask = time_split(df, start, end)
        model = FreightRateModel().fit(df[train_mask], df.loc[train_mask, "posted_rate"])
        predicted = model.predict(df[test_mask])
        results[name] = {
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "model": score_block(y[test_mask], predicted, clean_mask[test_mask]),
            "baseline": score_block(y[test_mask], baseline_predict(df[train_mask], df[test_mask]), clean_mask[test_mask]),
        }
        print(f"{name}: MAE {results[name]['model']['clean_rows']['MAE']:.1f} "
              f"(baseline {results[name]['baseline']['clean_rows']['MAE']:.1f})")
    return results


def run_random_kfold(df: pd.DataFrame, clean_mask: np.ndarray) -> dict:
    y = df["posted_rate"].to_numpy()
    predicted = np.zeros(len(df))
    for train_idx, test_idx in KFold(5, shuffle=True, random_state=0).split(df):
        model = FreightRateModel(seeds=(7,)).fit(df.iloc[train_idx], df["posted_rate"].iloc[train_idx])
        predicted[test_idx] = model.predict(df.iloc[test_idx])
    result = score_block(y, predicted, clean_mask)
    print(f"random 5-fold (optimistic reference): MAE {result['clean_rows']['MAE']:.1f}")
    return result


def run_unseen_cities(df: pd.DataFrame, clean_mask: np.ndarray) -> dict:
    rng = np.random.default_rng(3)
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    held_out = rng.choice(cities, UNSEEN_CITY_COUNT, replace=False)
    _, test_period = time_split(df, "2025-09-01", "2025-10-31")
    touches = (df["pickup"].isin(held_out) | df["delivery"].isin(held_out)).to_numpy()
    train_mask = ~test_period & ~touches
    test_mask = test_period & touches
    model = FreightRateModel(seeds=(7,)).fit(df[train_mask], df.loc[train_mask, "posted_rate"])
    y = df["posted_rate"].to_numpy()
    result = score_block(y[test_mask], model.predict(df[test_mask]), clean_mask[test_mask])
    result["held_out_cities"] = held_out.tolist()
    result["n_test"] = int(test_mask.sum())
    print(f"unseen-city check (Sep-Oct, {UNSEEN_CITY_COUNT} cities removed): MAE {result['clean_rows']['MAE']:.1f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the freight rate model and write both prediction files.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--predictions-out", default="validation_predictions.csv")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()

    data = Path(args.data_dir)
    raw_train = pd.read_csv(data / "train_test.csv")
    raw_valid = pd.read_csv(data / "validation.csv")
    template = pd.read_csv(data / "validation_predictions_template.csv")
    december_path = data / "december_chart_inputs.csv"
    december_raw = pd.read_csv(december_path)

    cities = build_city_lookup(raw_train, raw_valid)
    daily_market = build_daily_market(raw_train, raw_valid)
    train = clean(raw_train, cities, daily_market)
    valid = clean(raw_valid, cities, daily_market)
    december = clean(december_raw.drop(columns="predicted_rate"), cities, daily_market)

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {}
    clean_mask = label_outlier_mask(train)
    summary["label_outliers_flagged"] = int((~clean_mask).sum())

    if not args.skip_evaluation:
        summary["time_backtests"] = run_backtests(train, clean_mask)
        summary["random_kfold"] = run_random_kfold(train, clean_mask)
        summary["unseen_cities"] = run_unseen_cities(train, clean_mask)

    final = FreightRateModel().fit(train, train["posted_rate"])
    summary["final_model"] = {
        "training_rows_used": int(len(train) - final.n_outliers_),
        "outliers_excluded": final.n_outliers_,
        "future_time_effect_log": final.future_effect_,
        "feature_importance": final.feature_importance().round(4).to_dict(),
    }

    valid_pred = pd.Series(final.predict(valid), index=valid["load_id"]).round(2)
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(valid_pred)
    if out["predicted_rate"].isna().any():
        raise SystemExit("some template load_ids had no prediction")
    out.to_csv(args.predictions_out, index=False)

    december_raw["predicted_rate"] = np.round(final.predict(december), 2)
    december_raw.to_csv(december_path, index=False)

    metrics_path = report_dir / "metrics.json"
    if args.skip_evaluation and metrics_path.exists():
        summary = {**json.loads(metrics_path.read_text()), **summary}
    metrics_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.predictions_out} ({len(out):,} rows) and filled {december_path}")


if __name__ == "__main__":
    main()

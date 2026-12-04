from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features import build_city_lookup, build_daily_market, clean, make_features
from src.model import FreightRateModel

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"
OUT = Path("reports/figures")


def style(axis, title):
    axis.set_title(title, loc="left", fontsize=12, fontweight="bold", color=TEXT)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#b5b5b5")
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def save(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv("data/train_test.csv")
    valid_raw = pd.read_csv("data/validation.csv")
    daily = build_daily_market(raw, valid_raw)
    train = clean(raw, build_city_lookup(raw, valid_raw), daily)
    summary = json.loads(Path("reports/metrics.json").read_text())

    figure, axis = plt.subplots(figsize=(8, 3.4))
    rpm = train["posted_rate"] / train["distance"]
    bins = np.logspace(np.log10(0.3), np.log10(15), 90)
    axis.hist(rpm, bins=bins, color=BLUE, edgecolor="white", linewidth=0.4)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Posted rate per mile ($, log scale)", color=MUTED)
    axis.set_ylabel("Loads (log scale)", color=MUTED)
    axis.annotate("~0.7% priced 2-5x too high", xy=(7, 3), xytext=(4.5, 300), color=TEXT, fontsize=9,
                  arrowprops=dict(arrowstyle="-", color=MUTED))
    axis.annotate("~0.7% priced 0.2-0.45x too low", xy=(0.55, 3), xytext=(0.32, 300), color=TEXT, fontsize=9,
                  arrowprops=dict(arrowstyle="-", color=MUTED))
    style(axis, "Rate per mile: a tight core plus corrupted labels in both tails")
    save(figure, "rate_per_mile.png")

    figure, axis = plt.subplots(figsize=(8, 3.2))
    train_days = daily[daily.index <= "2025-10-31"]
    future_days = daily[daily.index > "2025-10-31"]
    axis.plot(train_days.index, train_days.values, color=BLUE, linewidth=1.6, label="Training period")
    axis.plot(future_days.index, future_days.values, color=ORANGE, linewidth=1.6, label="Validation period (Nov-Dec)")
    axis.set_ylabel("Daily median market index", color=MUTED)
    axis.legend(frameon=False, fontsize=9, loc="upper right")
    style(axis, "Market index: seasonal swing plus a 7-day cycle")
    save(figure, "market_index.png")

    model = FreightRateModel(seeds=(7,), lgb_params={"n_estimators": 10, "verbose": -1})
    from src.model import linear_base
    log_rate = np.log(train["posted_rate"].to_numpy())
    model._fit_time_effect(linear_base(make_features(train)), train, log_rate)
    effects = pd.Series(model.period_effect_)
    starts = pd.Timestamp("2025-01-01") + pd.to_timedelta(effects.index * 14, unit="D")
    figure, axis = plt.subplots(figsize=(8, 3.2))
    axis.plot(starts, 100 * effects.values, color=BLUE, linewidth=2, marker="o", markersize=4, label="Estimated effect")
    future = pd.date_range("2025-11-01", "2025-12-31", freq="14D")
    axis.plot(future, [100 * model.future_effect_] * len(future), color=ORANGE, linewidth=2, linestyle="--",
              label="Carried into Nov-Dec (mean of last 8 weeks)")
    axis.set_ylabel("Rate level vs early Jan (%)", color=MUTED)
    axis.legend(frameon=False, fontsize=9, loc="lower right")
    style(axis, "Time effect after controlling for lane, equipment, market index")
    save(figure, "time_effect.png")

    names = list(summary["time_backtests"])
    short = ["May-Jun", "Jul-Aug", "Sep-Oct"]
    model_mae = [summary["time_backtests"][n]["model"]["clean_rows"]["MAE"] for n in names]
    base_mae = [summary["time_backtests"][n]["baseline"]["clean_rows"]["MAE"] for n in names]
    figure, axis = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(names))
    axis.bar(x - 0.19, base_mae, 0.36, color=ORANGE, label="Baseline (equipment $/mile x distance)")
    axis.bar(x + 0.19, model_mae, 0.36, color=BLUE, label="Final model")
    for xi, value in zip(x, base_mae):
        axis.text(xi - 0.19, value + 3, f"${value:.0f}", ha="center", fontsize=9, color=TEXT)
    for xi, value in zip(x, model_mae):
        axis.text(xi + 0.19, value + 3, f"${value:.0f}", ha="center", fontsize=9, color=TEXT)
    axis.set_xticks(x, [f"Test {s}" for s in short])
    axis.set_ylabel("MAE ($), clean labels", color=MUTED)
    axis.set_ylim(0, max(base_mae) * 1.3)
    axis.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    style(axis, "Forward-in-time backtests: error on the next two months")
    save(figure, "backtests.png")

    importance = pd.Series(summary["final_model"]["feature_importance"]).head(10)[::-1]
    figure, axis = plt.subplots(figsize=(8, 3.6))
    axis.barh(importance.index, 100 * importance.values, color=BLUE, height=0.6)
    axis.set_xlabel("Share of total split gain (%)", color=MUTED)
    style(axis, "LightGBM feature importance (top 10)")
    axis.grid(axis="x", color=GRID)
    axis.grid(axis="y", visible=False)
    save(figure, "feature_importance.png")
    print("figures written to", OUT)


if __name__ == "__main__":
    main()

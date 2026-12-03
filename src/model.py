from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import ORIGIN, make_features

LINEAR_COLUMNS = ["log_distance", "log_market_index", "quote_dev_sq", "weight", "eq_flatbed", "eq_reefer"]
OUTLIER_LOG_THRESHOLD = 0.30
PERIOD_DAYS = 14
RECENT_PERIODS = 4

LGB_PARAMS = dict(
    objective="huber",
    alpha=0.08,
    learning_rate=0.03,
    n_estimators=1500,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)


def period_index(df: pd.DataFrame) -> np.ndarray:
    return ((df["date"] - ORIGIN).dt.days // PERIOD_DAYS).to_numpy()


def years_since_origin(df: pd.DataFrame) -> np.ndarray:
    return ((df["date"] - ORIGIN).dt.days / 365.0).to_numpy()


def linear_base(features: pd.DataFrame) -> pd.DataFrame:
    base = features[LINEAR_COLUMNS].astype(float).copy()
    base["weight"] = base["weight"].fillna(31_000) / 10_000
    base["const"] = 1.0
    return base


def trimmed_least_squares(design: np.ndarray, target: np.ndarray, rounds: int = 3):
    keep = np.ones(len(target), bool)
    for _ in range(rounds):
        coef, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        residual = target - design @ coef
        keep = np.abs(residual) <= OUTLIER_LOG_THRESHOLD
    return coef, residual, keep


@dataclass
class FreightRateModel:
    time_mode: str = "level"
    drop_outliers: bool = True
    seeds: tuple[int, ...] = (7, 21, 42)
    lgb_params: dict = field(default_factory=lambda: dict(LGB_PARAMS))

    def _fit_time_effect(self, base: pd.DataFrame, df: pd.DataFrame, log_rate: np.ndarray):
        if self.time_mode == "none":
            coef, residual, keep = trimmed_least_squares(base.to_numpy(), log_rate)
            self.period_effect_ = {}
            return residual, keep
        if self.time_mode == "linear":
            design = base.assign(years=years_since_origin(df))
            coef, residual, keep = trimmed_least_squares(design.to_numpy(), log_rate)
            self.trend_per_year_ = float(coef[-1])
            return residual, keep

        periods = period_index(df)
        dummies = pd.get_dummies(periods, prefix="p").astype(float)
        dummies = dummies.drop(columns=dummies.columns[0])
        design = pd.concat([base.reset_index(drop=True), dummies], axis=1)
        coef, residual, keep = trimmed_least_squares(design.to_numpy(), log_rate)
        effects = pd.Series(0.0, index=np.unique(periods))
        effects.loc[[int(c[2:]) for c in dummies.columns]] = coef[base.shape[1]:]
        effects = effects.rolling(3, center=True, min_periods=1).mean()
        self.period_effect_ = effects.to_dict()
        self.last_period_ = int(effects.index.max())
        self.future_effect_ = float(effects.iloc[-RECENT_PERIODS:].mean())
        return residual, keep

    def time_offset(self, df: pd.DataFrame) -> np.ndarray:
        if self.time_mode == "none":
            return np.zeros(len(df))
        if self.time_mode == "linear":
            return self.trend_per_year_ * years_since_origin(df)
        periods = period_index(df)
        return np.array(
            [self.period_effect_.get(p, self.future_effect_) if p <= self.last_period_ else self.future_effect_ for p in periods]
        )

    def fit(self, df: pd.DataFrame, target: pd.Series) -> "FreightRateModel":
        features = make_features(df)
        log_rate = np.log(target.to_numpy(dtype=float))
        _, keep = self._fit_time_effect(linear_base(features), df, log_rate)
        if not self.drop_outliers:
            keep = np.ones(len(df), bool)
        self.n_outliers_ = int((~keep).sum())

        detrended = log_rate - self.time_offset(df)
        self.boosters_ = []
        for seed in self.seeds:
            booster = lgb.LGBMRegressor(random_state=seed, **self.lgb_params)
            booster.fit(features[keep], detrended[keep])
            self.boosters_.append(booster)
        self.feature_names_ = list(features.columns)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        features = make_features(df)[self.feature_names_]
        detrended = np.mean([b.predict(features) for b in self.boosters_], axis=0)
        return np.exp(detrended + self.time_offset(df))

    def feature_importance(self) -> pd.Series:
        gains = np.mean([b.booster_.feature_importance("gain") for b in self.boosters_], axis=0)
        return pd.Series(gains / gains.sum(), index=self.feature_names_).sort_values(ascending=False)

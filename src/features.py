from __future__ import annotations

import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2025-01-01")
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
QUOTE_CENTER = 2.05
EARTH_RADIUS_MILES = 3958.8


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(h))


def build_city_lookup(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for frame in frames:
        for side in ("pickup", "delivery"):
            if f"{side}_lat" in frame:
                part = frame[[side, f"{side}_lat", f"{side}_lon"]]
                parts.append(part.set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def build_daily_market(*frames: pd.DataFrame) -> pd.Series:
    stacked = pd.concat([f[["date", "market_index"]] for f in frames if "market_index" in f])
    stacked["date"] = pd.to_datetime(stacked["date"])
    return stacked.groupby("date")["market_index"].median()


def clean(frame: pd.DataFrame, cities: pd.DataFrame, daily_market: pd.Series) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])

    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            column = f"{side}_{axis}"
            looked_up = df[side].map(cities[axis])
            df[column] = df[column].fillna(looked_up) if column in df else looked_up

    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    df["weight_at_cap"] = (df["weight"] >= 47_500).astype(int)

    day_level = df["date"].map(daily_market)
    if "market_index" not in df:
        df["market_index"] = np.nan
    df["market_index_missing"] = df["market_index"].isna().astype(int)
    df["market_index"] = df["market_index"].fillna(day_level)

    if "quote_signal" not in df:
        df["quote_signal"] = QUOTE_CENTER
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    crow = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    out["log_distance"] = np.log(df["distance"])
    out["log_crow"] = np.log(np.maximum(crow, 1.0))
    out["circuity"] = df["distance"] / np.maximum(crow, 1.0)
    out["distance_floor"] = (df["distance"] <= 70).astype(int)
    for side in ("pickup", "delivery"):
        out[f"{side}_lat"] = df[f"{side}_lat"]
        out[f"{side}_lon"] = df[f"{side}_lon"]
    out["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    out["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    for name in EQUIPMENT[1:]:
        out[f"eq_{name.replace(' ', '_').lower()}"] = (df["equipment"] == name).astype(int)
    out["weight"] = df["weight"]
    out["weight_at_cap"] = df["weight_at_cap"]
    out["log_market_index"] = np.log(df["market_index"])
    out["quote_signal"] = df["quote_signal"]
    out["quote_dev_sq"] = (df["quote_signal"] - QUOTE_CENTER) ** 2
    out["day_of_week"] = df["date"].dt.dayofweek
    return out


def time_years(df: pd.DataFrame) -> np.ndarray:
    return ((df["date"] - ORIGIN).dt.days / 365.0).to_numpy()

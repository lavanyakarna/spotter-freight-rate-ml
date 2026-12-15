import pandas as pd
import numpy as np


def haversine(lat1, lon1, lat2, lon2):
    """Calculate straight-line distance in miles between two coordinates."""
    earth_radius_miles = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)

    a = (
        np.sin(dphi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2) ** 2
    )
    return 2 * earth_radius_miles * np.arcsin(np.sqrt(a))


def add_base_features(df):
    """Create distance, weight, geography and date features."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["weight_abs"] = df["weight"].abs()
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight_negative"] = (df["weight"] < 0).astype(int)
    df["weight_capped"] = (df["weight_abs"] == 47500).astype(int)

    df["log_distance"] = np.log(df["distance"])
    df["inv_distance"] = 1.0 / df["distance"]
    df["haversine"] = haversine(
        df["pickup_lat"], df["pickup_lon"],
        df["delivery_lat"], df["delivery_lon"]
    )
    df["dist_minus_hav"] = df["distance"] - df["haversine"]
    df["dist_ratio"] = df["distance"] / df["haversine"].replace(0, np.nan)
    df["log_weight"] = np.log(df["weight_abs"])

    for prefix, lat, lon in [
        ("p", "pickup_lat", "pickup_lon"),
        ("d", "delivery_lat", "delivery_lon"),
    ]:
        df[f"{prefix}_lat2"] = df[lat] ** 2
        df[f"{prefix}_lon2"] = df[lon] ** 2
        df[f"{prefix}_latlon"] = df[lat] * df[lon]

    df["lat_diff"] = df["delivery_lat"] - df["pickup_lat"]
    df["lon_diff"] = df["delivery_lon"] - df["pickup_lon"]
    df["lat_mid"] = (df["pickup_lat"] + df["delivery_lat"]) / 2
    df["lon_mid"] = (df["pickup_lon"] + df["delivery_lon"]) / 2
    df["lat_absdiff"] = df["lat_diff"].abs()
    df["lon_absdiff"] = df["lon_diff"].abs()

    df["dow"] = df["date"].dt.dayofweek
    df["sin_weekly"] = np.sin(2 * np.pi * df["dow"] / 7.0)
    df["cos_weekly"] = np.cos(2 * np.pi * df["dow"] / 7.0)

    return df


def impute_weight(df, weight_median):
    """Fill missing absolute weights with the training-set median."""
    df = df.copy()
    df["weight_abs"] = df["weight_abs"].fillna(weight_median)
    df["log_weight"] = np.log(df["weight_abs"])
    return df


# Features retained after time-based and held-out-city validation.
# quote_signal, market, long-term trend, annual seasonality, and
# city/lane target encodings are excluded because they generalized poorly.
FEATURES_FINAL = [
    "distance", "log_distance", "inv_distance", "haversine",
    "dist_minus_hav", "dist_ratio",
    "weight_abs", "log_weight", "weight_missing",
    "weight_negative", "weight_capped",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "p_lat2", "p_lon2", "p_latlon",
    "d_lat2", "d_lon2", "d_latlon",
    "lat_diff", "lon_diff", "lat_mid", "lon_mid",
    "lat_absdiff", "lon_absdiff",
    "dow", "sin_weekly", "cos_weekly", "equipment",
]

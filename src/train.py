"""Train the freight-rate ensemble and create validation/December predictions."""

import argparse
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import add_base_features, impute_weight, FEATURES_FINAL


# Quote regimes observed in the labelled training data.
REGIME = {
    1: "+", 2: "+", 3: "+", 4: "-", 5: "-", 6: "+",
    7: "-", 8: "0", 9: "+", 10: "-", 11: "0", 12: "0",
}


def clean_training_labels(df):
    """Remove training labels inconsistent with the observed quote regime."""
    df = df.copy()
    df["rpm"] = df["posted_rate"] / df["distance"]
    df["regime_tmp"] = df["date"].dt.month.map(REGIME)

    df["rpm_from_quote"] = np.where(
        df["regime_tmp"] == "+",
        df["quote_signal"],
        np.where(
            df["regime_tmp"] == "-",
            4.15 - df["quote_signal"],
            np.nan,
        ),
    )
    df["ratio_tmp"] = df["rpm"] / df["rpm_from_quote"]

    # In quote-linked months, retain labels whose rate-per-mile is
    # consistent with the quote. August is a noise regime, so use a
    # broad plausible RPM range instead. Quote is not a model feature.
    keep = (df["regime_tmp"] == "0") | (
        (df["ratio_tmp"] > 0.8) & (df["ratio_tmp"] < 1.25)
    )
    keep &= ~(
        (df["regime_tmp"] == "0")
        & ((df["rpm"] > 3.5) | (df["rpm"] < 1.2))
    )

    cleaned = df.loc[keep].copy()
    removed = len(df) - len(cleaned)
    print(
        f"[clean] removed {removed} / {len(df)} rows "
        f"({removed / len(df) * 100:.2f}%)"
    )
    return cleaned


def train_ensemble(train_df):
    """Fit LightGBM and Ridge models to log(rate per mile)."""
    features = FEATURES_FINAL

    x_gbm = train_df[features].copy()
    x_gbm["equipment"] = x_gbm["equipment"].astype("category")

    gbm = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=1000,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=60,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    gbm.fit(x_gbm, train_df["log_rpm"])

    x_ridge = pd.get_dummies(
        train_df[features],
        columns=["equipment"],
        drop_first=True,
        dtype=float,
    )
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(x_ridge, train_df["log_rpm"])

    return gbm, ridge, x_ridge.columns.tolist()


def predict_ensemble(gbm, ridge, ridge_columns, df):
    """Blend model predictions and convert them back to freight rates."""
    x_gbm = df[FEATURES_FINAL].copy()
    x_gbm["equipment"] = x_gbm["equipment"].astype("category")
    pred_gbm = gbm.predict(x_gbm)

    x_ridge = pd.get_dummies(
        df[FEATURES_FINAL],
        columns=["equipment"],
        drop_first=True,
        dtype=float,
    )
    x_ridge = x_ridge.reindex(columns=ridge_columns, fill_value=0)
    pred_ridge = ridge.predict(x_ridge)

    pred_log_rpm = 0.7 * pred_gbm + 0.3 * pred_ridge
    return np.exp(pred_log_rpm) * df["distance"].to_numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train-test.csv")
    parser.add_argument("--validation", default="data/validation.csv")
    parser.add_argument("--december", default="data/december-chart-inputs.csv")
    parser.add_argument(
        "--out-predictions", default="validation_predictions.csv"
    )
    parser.add_argument(
        "--out-december", default="outputs/december_predictions.csv"
    )
    args = parser.parse_args()

    train_raw = pd.read_csv(args.train, parse_dates=["date"])
    print(f"[load] training rows: {len(train_raw)}")

    train_df = add_base_features(train_raw)
    train_df["log_rpm"] = np.log(
        train_df["posted_rate"] / train_df["distance"]
    )

    weight_median = train_df["weight_abs"].median()
    train_df = impute_weight(train_df, weight_median)
    train_df = clean_training_labels(train_df)

    gbm, ridge, ridge_columns = train_ensemble(train_df)
    print("[train] fitted 0.7*LightGBM + 0.3*Ridge")

    # Predict the unlabeled validation data.
    validation_raw = pd.read_csv(args.validation, parse_dates=["date"])
    validation_df = add_base_features(validation_raw)
    validation_df = impute_weight(validation_df, weight_median)

    predicted_rate = predict_ensemble(
        gbm, ridge, ridge_columns, validation_df
    )
    predictions = pd.DataFrame(
        {
            "load_id": validation_df["load_id"],
            "predicted_rate": np.round(predicted_rate, 2),
        }
    )
    predictions.to_csv(args.out_predictions, index=False)
    print(f"[predict] wrote {args.out_predictions} ({len(predictions)} rows)")

    # Predict the December chart inputs, if the input file is present.
    if args.december and os.path.exists(args.december):
        december_raw = pd.read_csv(args.december, parse_dates=["date"])

        # The December inputs use city coordinates from the training data.
        city_coords = train_raw.groupby("pickup")[
            ["pickup_lat", "pickup_lon"]
        ].first()

        december = december_raw.copy()
        december["pickup_lat"] = december["pickup"].map(
            city_coords["pickup_lat"]
        )
        december["pickup_lon"] = december["pickup"].map(
            city_coords["pickup_lon"]
        )
        december["delivery_lat"] = december["delivery"].map(
            city_coords["pickup_lat"]
        )
        december["delivery_lon"] = december["delivery"].map(
            city_coords["pickup_lon"]
        )

        december_df = add_base_features(december)
        december_df = impute_weight(december_df, weight_median)
        december_raw["predicted_rate"] = np.round(
            predict_ensemble(gbm, ridge, ridge_columns, december_df), 2
        )

        output_dir = os.path.dirname(args.out_december)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        december_raw.to_csv(args.out_december, index=False)
        print(f"[predict] wrote {args.out_december}")


if __name__ == "__main__":
    main()

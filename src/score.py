"""Create a chart from the December predictions CSV.

The assessment email's original score.py link was broken, so this script
recreates the described chart from the supplied December inputs and predictions.
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", default="outputs/december_predictions.csv"
    )
    parser.add_argument(
        "--output", default="figures/december_chart.png"
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input, parse_dates=["date"])
    if "predicted_rate" not in df or df["predicted_rate"].isna().any():
        raise ValueError("predicted_rate must be filled for every row")

    lane = f"{df['pickup'].iloc[0]} -> {df['delivery'].iloc[0]}"
    distance = df["distance"].iloc[0]
    equipment = df["equipment"].iloc[0]
    weight = df["weight"].iloc[0]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(
        df["date"],
        df["predicted_rate"],
        marker="o",
        linewidth=2,
        markersize=5,
        color="#1f4e79",
    )
    ax.fill_between(
        df["date"], df["predicted_rate"], alpha=0.12, color="#1f4e79"
    )

    ax.set_title(
        "Predicted freight rate - December 2025\n"
        f"{lane} | {distance:.0f} mi | {equipment} | {weight:.0f} lbs",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Date (December 2025)")
    ax.set_ylabel("Predicted rate ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    ax.grid(True, alpha=0.3)
    mean_rate = df["predicted_rate"].mean()
    ax.axhline(
        mean_rate,
        color="grey",
        linestyle="--",
        linewidth=1,
        label=f"Mean ${mean_rate:.0f}",
    )
    ax.legend(loc="lower left")

    # Zoom the vertical axis so the modest weekly variation is visible.
    ax.set_ylim(
        df["predicted_rate"].min() - 8,
        df["predicted_rate"].max() + 8,
    )
    ax.text(
        0.99,
        0.96,
        "Weekly cycle (Thu peak / Sun trough) via day of week;\n"
        "market_index and quote_signal excluded (see report).",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
        ha="right",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9),
    )

    fig.tight_layout()
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

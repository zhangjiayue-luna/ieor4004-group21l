"""Milestone 3: demand recovery for the training period.

Outputs (default folder: outputs/M3):
    recovered_demand.csv        7,830 rows, Mar 28 - Jun 25 (final training demand)
    demand_cutoff_june11.csv    6,612 rows, Mar 28 - Jun 11
    demand_cutoff_june18.csv    7,221 rows, Mar 28 - Jun 18

Printed results:
    M3 Table 1: descriptive statistics by store
    M3 Table 3: Simple Historical Average vs Day Type Matching (k = 15)
    k selection check (k = 3, 5, 10, 15, 20)

Usage:
    python m3_demand_recovery.py [--out-dir outputs/M3]
"""

import numpy as np
import pandas as pd

from recovery_common import (
    K_MIN,
    add_reference_stats,
    day_type_prediction,
    load_data,
    parse_out_dir,
    round_half_up,
    save_training_cutoffs,
    to_hourly,
)

CUTOFF_FILES = {
    "2024-06-11": "demand_cutoff_june11.csv",
    "2024-06-18": "demand_cutoff_june18.csv",
    "2024-06-25": "recovered_demand.csv",
}

# Validation weeks: (history cutoff, first day, last day)
VALIDATION_PERIODS = [
    ("2024-06-11", "2024-06-12", "2024-06-18"),
    ("2024-06-18", "2024-06-19", "2024-06-25"),
]


def store_summary(df_selected):
    """M3 Table 1: observations, daily sales and stockouts by store."""
    store_daily = df_selected.groupby(["store_id", "dt"])["sale_amount"].sum().reset_index()
    summary = (
        df_selected.groupby("store_id")
        .agg(
            N=("sale_amount", "size"),
            stockout_pct=("stock_hour6_22_cnt", lambda x: (x > 0).mean() * 100),
            avg_stockout_hours=("stock_hour6_22_cnt", "mean"),
        )
        .join(store_daily.groupby("store_id")["sale_amount"]
              .agg(mean_sales="mean", sd_sales="std"))
        .reset_index()
        [["store_id", "N", "mean_sales", "sd_sales", "stockout_pct", "avg_stockout_hours"]]
    )
    return summary.map(lambda v: round_half_up(v) if isinstance(v, float) else v)


def build_validation(hourly):
    """Predict held-out in-stock hours using only history before each week."""
    parts = []
    for cutoff, start, end in VALIDATION_PERIODS:
        history = hourly[(hourly["dt"] <= pd.Timestamp(cutoff)) & (hourly["stockout"] == 0)]
        test = hourly[
            (hourly["dt"] >= pd.Timestamp(start))
            & (hourly["dt"] <= pd.Timestamp(end))
            & (hourly["stockout"] == 0)
        ].copy()
        test = add_reference_stats(test, history)
        test["pred_day_type"], _ = day_type_prediction(test)
        test["pred_simple"] = test["mean_3"]  # simple historical average
        parts.append(test)

    validation = pd.concat(parts, ignore_index=True)
    assert validation[["pred_day_type", "pred_simple"]].notna().all().all()
    return validation


def validation_table(validation):
    """M3 Table 3: MAE and RMSE of the two methods."""
    rows = []
    for method, col in [("Simple Historical Average", "pred_simple"),
                        (f"Day Type Matching (k = {K_MIN})", "pred_day_type")]:
        err = validation[col] - validation["sales"]
        rows.append({"Method": method,
                     "MAE": round(err.abs().mean(), 6),
                     "RMSE": round(np.sqrt((err ** 2).mean()), 6)})
    return pd.DataFrame(rows)


def k_selection_table(validation, ks=(3, 5, 10, 15, 20)):
    """Same validation hours with different minimum matches for L1 and L2."""
    rows = []
    for k in ks:
        pred, _ = day_type_prediction(validation, k=k)
        err = pred - validation["sales"].to_numpy()
        rows.append({"Min_Matches": k,
                     "Coverage": np.isfinite(pred).mean(),
                     "MAE": round(np.nanmean(np.abs(err)), 6),
                     "RMSE": round(np.sqrt(np.nanmean(err ** 2)), 6)})
    return pd.DataFrame(rows)


def main():
    out_dir = parse_out_dir("outputs/M3", "Milestone 3 demand recovery")
    _, df_selected, _ = load_data()

    print("\nM3 Table 1: descriptive statistics by store")
    print(store_summary(df_selected).to_string(index=False))

    hourly = to_hourly(df_selected)
    validation = build_validation(hourly)

    print(f"\nM3 Table 3: validation ({len(validation)} hours)")
    print(validation_table(validation).to_string(index=False))

    print("\nk selection check")
    print(k_selection_table(validation).to_string(index=False))

    print("\nRecovery files")
    save_training_cutoffs(hourly, df_selected, CUTOFF_FILES, out_dir)

    print("\nAll CSV files saved in:", out_dir)


if __name__ == "__main__":
    main()

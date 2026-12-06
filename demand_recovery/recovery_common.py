"""Shared code for the Group 21L demand-recovery scripts (M3, M4, M5).

Method: Day Type Matching, k = 15. For each stockout hour (06:00-22:00), estimated
demand is the mean sales of comparable in-stock hours, using the first level with
enough matches:

    L1  store, product, hour, day type, activity flag   (>= 15 matches)
    L2  store, product, hour, day type                  (>= 15 matches)
    L3  store, product, hour                            (>= 1 match)

Hourly demand = max(observed sales, reference mean).
Daily demand = observed daily sales + estimated lost demand.
Only in-stock observations available at each cutoff are used as references.
"""

import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

CITY_ID = 0
STORES = [18, 145, 235]
CATEGORIES = [25, 28]
TRAIN_START = pd.Timestamp("2024-03-28")
TRAIN_END = pd.Timestamp("2024-06-25")
K_MIN = 15

KEYS = ["store_id", "product_id", "dt"]
OUT_COLS = ["store_id", "product_id", "dt", "sale_amount", "demand"]
LEVELS = [
    ["store_id", "product_id", "hour", "day_type", "activity_flag"],  # L1
    ["store_id", "product_id", "hour", "day_type"],  # L2
    ["store_id", "product_id", "hour"],  # L3
]


def parse_out_dir(default_out, description):
    """Read --out-dir from the command line and create the folder."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out-dir", default=default_out,
                        help="folder for the output CSV files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Output folder:", out_dir)
    return out_dir


def load_data():
    """Download the dataset and keep the 29 products with complete records."""
    # Imported here so that m4_store_summary.py runs without the datasets package
    from datasets import load_dataset

    dataset = load_dataset("Dingdong-Inc/FreshRetailNet-50K", revision="c374e85975c82816c495acfa904cc55ab14a47d3")

    df = dataset["train"].filter(
        lambda batch: [
            city == CITY_ID and store in STORES
            for city, store in zip(batch["city_id"], batch["store_id"])
        ],
        batched=True,
    ).to_pandas()

    # Products in categories 25 and 28 with 90 days of records in all three stores
    df_cat = df[df["second_category_id"].isin(CATEGORIES)]
    coverage = (
        df_cat.groupby(["second_category_id", "product_id", "store_id"])["dt"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(columns=STORES, fill_value=0)
    )
    complete = coverage[(coverage == 90).all(axis=1)].reset_index()
    product_ids = complete["product_id"].tolist()

    df_selected = df[df["product_id"].isin(product_ids)].copy()

    print("Products by category:",
          complete.groupby("second_category_id")["product_id"].nunique().to_dict())
    print("Total products:", len(product_ids), "| Training rows:", len(df_selected))
    assert len(product_ids) == 29
    assert len(df_selected) == 3 * 29 * 90 == 7830

    return dataset, df_selected, product_ids


def to_hourly(daily):
    """Return one row per store-product-day-hour for hours 6-21."""
    base = daily.reset_index(drop=True)
    sales = np.stack(base["hours_sale"].to_numpy())
    status = np.stack(base["hours_stock_status"].to_numpy())

    out = base.loc[
        base.index.repeat(16),
        ["store_id", "product_id", "dt", "activity_flag"],
    ].reset_index(drop=True)

    out["hour"] = np.tile(np.arange(6, 22), len(base))
    out["sales"] = sales[:, 6:22].reshape(-1)
    out["stockout"] = status[:, 6:22].reshape(-1)
    out["dt"] = pd.to_datetime(out["dt"])
    out["day_type"] = np.where(out["dt"].dt.dayofweek < 5, "workday", "weekend")
    return out


def add_reference_stats(target, reference):
    """Attach the mean and count of in-stock reference sales at each level."""
    for i, cols in enumerate(LEVELS, 1):
        stats = (
            reference.groupby(cols)["sales"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": f"mean_{i}", "count": f"n_{i}"})
        )
        target = target.merge(stats, on=cols, how="left")
    return target


def day_type_prediction(target, k=K_MIN):
    """Use the first level with enough matches: L1 >= k, L2 >= k, L3 >= 1."""
    conditions = [target["n_1"] >= k, target["n_2"] >= k, target["n_3"] >= 1]
    pred = np.select(conditions,
                     [target["mean_1"], target["mean_2"], target["mean_3"]],
                     default=np.nan)
    level = np.select(conditions, ["L1", "L2", "L3"], default="unmatched")
    return pred, level


def recover_daily(hourly_part, daily_sales, reference):
    """Add estimated lost demand from stockout hours to observed daily sales."""
    missing = hourly_part[hourly_part["stockout"] == 1].copy()
    missing = add_reference_stats(missing, reference)
    missing["reference_mean"], missing["level"] = day_type_prediction(missing)

    unmatched = missing["reference_mean"].isna().sum()
    if unmatched > 0:
        raise ValueError(f"{unmatched} unmatched stockout hours")

    missing["estimated_demand"] = np.maximum(missing["sales"], missing["reference_mean"])
    missing["lost_demand"] = missing["estimated_demand"] - missing["sales"]

    lost_daily = missing.groupby(KEYS, as_index=False)["lost_demand"].sum()

    result = daily_sales.merge(lost_daily, on=KEYS, how="left", validate="one_to_one")
    result["lost_demand"] = result["lost_demand"].fillna(0)
    result["demand"] = result["sale_amount"] + result["lost_demand"]
    result = result[OUT_COLS].sort_values(KEYS).reset_index(drop=True)

    levels = {k: int(v) for k, v in missing["level"].value_counts().items()}
    return result, levels


def recover_day_type(hourly, df_selected, cutoff):
    """Recover training demand using only data available by the cutoff."""
    cutoff = pd.Timestamp(cutoff)
    h = hourly[hourly["dt"] <= cutoff].copy()
    reference = h[h["stockout"] == 0]

    d = df_selected[["store_id", "product_id", "dt", "sale_amount"]].copy()
    d["dt"] = pd.to_datetime(d["dt"])
    d = d[d["dt"] <= cutoff].copy()

    return recover_daily(h, d, reference)


def check_output(result, start, end):
    """Check row count, date range, missing values, duplicates and demand >= sales."""
    expected_rows = ((end - start).days + 1) * 3 * 29
    assert len(result) == expected_rows
    assert result["dt"].min() == start and result["dt"].max() == end
    assert not result.isna().any().any()
    assert not result.duplicated(KEYS).any()
    assert (result["demand"] >= result["sale_amount"] - 1e-10).all()


def save_training_cutoffs(hourly, df_selected, cutoff_files, out_dir):
    """Recover, check and save one file per cutoff."""
    for cutoff, filename in cutoff_files.items():
        result, levels = recover_day_type(hourly, df_selected, cutoff)
        check_output(result, TRAIN_START, pd.Timestamp(cutoff))
        result.to_csv(out_dir / filename, index=False)
        print(f"{filename:<28} rows={len(result):>5}  "
              f"sales={result['sale_amount'].sum():9.2f}  "
              f"demand={result['demand'].sum():10.2f}  levels={levels}")


def round_half_up(x, nd=2):
    """Round half up, so that 39.305 becomes 39.31 as in the reports."""
    return float(Decimal(str(round(x, 10))).quantize(Decimal(10) ** -nd,
                                                     rounding=ROUND_HALF_UP))

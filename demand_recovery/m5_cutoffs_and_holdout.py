"""Milestone 5: cutoff files for Monte Carlo calibration and holdout demand.

Outputs (default folder: outputs/M5):
    demand_cutoff_april30.csv ... demand_cutoff_june4.csv   6 cutoff files
    eval_recovered_demand_609.csv                           holdout, Jun 26 - Jul 2
    eval_recovered_demand_plus25_609.csv                    +25% lost-demand stress test

The Monte Carlo calibration uses eight weekly origins (Apr 30 - Jun 18).
The other two origins, demand_cutoff_june11.csv and demand_cutoff_june18.csv,
are produced by m3_demand_recovery.py and are not duplicated here.

Usage:
    python m5_cutoffs_and_holdout.py [--out-dir outputs/M5]
"""

import numpy as np
import pandas as pd

from recovery_common import (
    CITY_ID,
    KEYS,
    STORES,
    TRAIN_END,
    check_output,
    load_data,
    parse_out_dir,
    recover_daily,
    save_training_cutoffs,
    to_hourly,
)

CUTOFF_FILES = {
    "2024-04-30": "demand_cutoff_april30.csv",
    "2024-05-07": "demand_cutoff_may7.csv",
    "2024-05-14": "demand_cutoff_may14.csv",
    "2024-05-21": "demand_cutoff_may21.csv",
    "2024-05-28": "demand_cutoff_may28.csv",
    "2024-06-04": "demand_cutoff_june4.csv",
}
EVAL_START = pd.Timestamp("2024-06-26")
EVAL_END = pd.Timestamp("2024-07-02")


def load_eval(dataset, product_ids):
    """Select the 609 holdout records and check them against the hourly fields."""
    eval_selected = dataset["eval"].filter(
        lambda batch: [
            c == CITY_ID and s in STORES and p in product_ids
            for c, s, p in zip(batch["city_id"], batch["store_id"], batch["product_id"])
        ],
        batched=True,
    ).to_pandas()
    eval_selected["dt"] = pd.to_datetime(eval_selected["dt"])

    assert len(eval_selected) == 609
    assert not eval_selected.duplicated(KEYS).any()
    sales = np.stack(eval_selected["hours_sale"].to_numpy())
    status = np.stack(eval_selected["hours_stock_status"].to_numpy())
    assert np.allclose(sales.sum(axis=1), eval_selected["sale_amount"])
    assert ((status[:, 6:22] == 1).sum(axis=1)
            == eval_selected["stock_hour6_22_cnt"].to_numpy()).all()
    return eval_selected


def holdout_summary(d):
    """Totals for the holdout recovery table."""
    sales, demand = d["sale_amount"].sum(), d["demand"].sum()
    return {"Observed sales": sales,
            "Recovered demand": demand,
            "Estimated lost demand": demand - sales,
            "Increase over observed sales (%)": (demand / sales - 1) * 100}


def main():
    out_dir = parse_out_dir("outputs/M5", "Milestone 5 cutoff files and holdout demand")
    dataset, df_selected, product_ids = load_data()
    hourly = to_hourly(df_selected)

    # Cutoff-specific recovery files for Monte Carlo calibration
    print("\nCutoff files")
    save_training_cutoffs(hourly, df_selected, CUTOFF_FILES, out_dir)

    # Holdout recovery, using only training-period in-stock hours as references
    eval_selected = load_eval(dataset, product_ids)
    eval_hourly = to_hourly(eval_selected)
    reference = hourly[(hourly["dt"] <= TRAIN_END) & (hourly["stockout"] == 0)]

    eval_daily_sales = eval_selected[["store_id", "product_id", "dt", "sale_amount"]].copy()
    eval_recovered, eval_levels = recover_daily(eval_hourly, eval_daily_sales, reference)
    check_output(eval_recovered, EVAL_START, EVAL_END)
    eval_recovered.to_csv(out_dir / "eval_recovered_demand_609.csv", index=False)

    print("\nHoldout stockout hours:", (eval_hourly["stockout"] == 1).sum(),
          "| matching levels:", eval_levels)

    # +25% adjustment: D_adj = Y + 1.25 * (D_hat - Y)
    eval_plus25 = eval_recovered.copy()
    eval_plus25["demand"] = (
        eval_plus25["sale_amount"]
        + 1.25 * (eval_plus25["demand"] - eval_plus25["sale_amount"])
    )
    check_output(eval_plus25, EVAL_START, EVAL_END)
    eval_plus25.to_csv(out_dir / "eval_recovered_demand_plus25_609.csv", index=False)

    print("\nHoldout demand recovery and +25% adjustment")
    print(pd.DataFrame({"Original Recovery": holdout_summary(eval_recovered),
                        "+25% Adjustment": holdout_summary(eval_plus25)}).round(2))

    print("\nAll CSV files saved in:", out_dir)


if __name__ == "__main__":
    main()

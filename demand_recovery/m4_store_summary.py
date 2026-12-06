"""Milestone 4: store-level demand summary.

M4 introduces no new demand files; it uses recovered_demand.csv from M3.
This script reproduces the observed-sales and recovered-demand columns of
M4/M5 Table 1 and the +19.4% regional uplift. No dataset download is needed.

Usage:
    python m4_store_summary.py [--input outputs/M3/recovered_demand.csv]
"""

import argparse

import pandas as pd

from recovery_common import round_half_up


def main():
    parser = argparse.ArgumentParser(description="Milestone 4 store summary")
    parser.add_argument("--input", default="outputs/M3/recovered_demand.csv",
                        help="recovered_demand.csv produced by m3_demand_recovery.py")
    args = parser.parse_args()

    final_demand = pd.read_csv(args.input)
    n_days = final_demand["dt"].nunique()
    assert len(final_demand) == 7830 and n_days == 90

    store_means = final_demand.groupby("store_id")[["sale_amount", "demand"]].sum() / n_days
    store_means.columns = ["Observed sales daily mean", "Recovered demand daily mean"]
    print("M4/M5 Table 1: historical daily means by store")
    print(store_means.map(round_half_up))

    total_sales = final_demand["sale_amount"].sum() / n_days
    total_demand = final_demand["demand"].sum() / n_days
    print(f"\nRegion daily mean: sales {total_sales:.2f} -> demand {total_demand:.2f} "
          f"(+{(total_demand / total_sales - 1) * 100:.1f}%)")


if __name__ == "__main__":
    main()

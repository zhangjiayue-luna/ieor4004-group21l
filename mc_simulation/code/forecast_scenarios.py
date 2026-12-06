#!/usr/bin/env python3
"""Section 2.3: seven-day forecast, leak-free validation, and demand scenarios.

Input CSVs (long format, one row per store-product-day):
    store_id, product_id, dt, demand
where `demand` is recovered (stockout-adjusted) demand from Section 2.2.

Typical run with the 2.2 owner's three files:
    python3 forecast_scenarios.py recovered_demand.csv \
        --backtest demand_cutoff_june11.csv:2024-06-11 \
        --backtest demand_cutoff_june18.csv:2024-06-18 \
        --outdir out

How it works
  * Final forecast: recovered_demand.csv (data through 2024-06-25) -> 609 point forecasts
    for 2024-06-26..07-02 (default indexed7: last-7-day mean x store weekday index).
  * Validation: for each --backtest FILE:CUTOFF, forecast the 7 days after CUTOFF using ONLY
    that cutoff-specific file, then compare with the full recovered demand for those days.
    The cutoff files must have been built from data available at their cutoff (2.2 owner).
  * Scenario multipliers: 10th/50th/90th percentiles of the store-level weekly ratios
    (realized / forecast) from the validation weeks; weights 0.3/0.4/0.3.
  * Without --backtest the script falls back to rolling origins inside the single file.
    That fallback is only a rough check: the recovered demand for earlier origins then
    uses later information.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

STORES = [18, 145, 235]
HIST_DAYS = 28          # four same-weekday occurrences
HORIZON = 7
QUANTILES = (10, 50, 90)    # low / typical / high
WEIGHTS = (0.3, 0.4, 0.3)   # three-point (30-40-30) approximation weights
NAMES = ["low", "typical", "high"]


def load(path):
    df = pd.read_csv(path, parse_dates=["dt"])
    missing = {"store_id", "product_id", "dt", "demand"} - set(df.columns)
    if missing:
        sys.exit(f"ERROR: {path} is missing columns {sorted(missing)}")
    if df["demand"].isna().any() or (df["demand"] < 0).any():
        sys.exit(f"ERROR: {path} has missing or negative demand values.")
    return df


def weekday_forecast(df, origin, rule="weekday"):
    """Forecast origin+1..origin+7 using only data up to and including origin.

    rule="weekday": mean demand on the same weekday over the last 28 days (4 points/series).
        Fallback if a series has no same-weekday observation: its 28-day mean.
    rule="indexed7": last-7-day mean of each series x the same store weekday index (Section 2.3 rule).
    rule="indexed": series 28-day mean x store-level weekday index, where the index is
        (store total on that weekday) / (store total, all days), averaged over the same 28 days
        and pooled across products. Keeps the weekday pattern but avoids 4-point averages.
    """
    origin = pd.Timestamp(origin)
    hist = df[(df["dt"] > origin - pd.Timedelta(days=HIST_DAYS)) & (df["dt"] <= origin)].copy()
    hist["wd"] = hist["dt"].dt.weekday
    by_wd = hist.groupby(["store_id", "product_id", "wd"])["demand"].mean().rename("fc")
    by_series = hist.groupby(["store_id", "product_id"])["demand"].mean().rename("fc_series")

    series = by_series.reset_index()[["store_id", "product_id"]]
    dates = pd.DataFrame({"dt": pd.date_range(origin + pd.Timedelta(days=1), periods=HORIZON)})
    dates["t"] = np.arange(1, HORIZON + 1)
    dates["wd"] = dates["dt"].dt.weekday
    grid = series.merge(dates, how="cross")
    grid = grid.merge(by_wd.reset_index(), on=["store_id", "product_id", "wd"], how="left")
    grid = grid.merge(by_series.reset_index(), on=["store_id", "product_id"], how="left")
    grid["fallback"] = grid["fc"].isna()
    grid["fc"] = grid["fc"].fillna(grid["fc_series"]).fillna(0.0)
    if rule == "indexed":
        sd = hist.groupby(["store_id", "dt"])["demand"].sum().reset_index()
        sd["wd"] = sd["dt"].dt.weekday
        idx = (sd.groupby(["store_id", "wd"])["demand"].mean()
               / sd.groupby("store_id")["demand"].mean()).rename("idx").reset_index()
        grid = grid.merge(idx, on=["store_id", "wd"], how="left")
        grid["fallback"] = grid["idx"].isna()
        grid["fc"] = (grid["fc_series"] * grid["idx"].fillna(1.0)).fillna(0.0)
    elif rule == "indexed7":
        # level = mean of the last 7 days (per series); store weekday index from the last 28 days
        h7 = df[(df["dt"] > origin - pd.Timedelta(days=7)) & (df["dt"] <= origin)]
        lvl = h7.groupby(["store_id", "product_id"])["demand"].mean().rename("lvl").reset_index()
        sd = hist.groupby(["store_id", "dt"])["demand"].sum().reset_index()
        sd["wd"] = sd["dt"].dt.weekday
        idx = (sd.groupby(["store_id", "wd"])["demand"].mean()
               / sd.groupby("store_id")["demand"].mean()).rename("idx").reset_index()
        grid = grid.merge(lvl, on=["store_id", "product_id"], how="left").merge(idx, on=["store_id", "wd"], how="left")
        grid["fallback"] = grid["lvl"].isna() | grid["idx"].isna()
        grid["fc"] = (grid["lvl"] * grid["idx"].fillna(1.0)).fillna(0.0)
    elif rule != "weekday":
        sys.exit(f"ERROR: unknown rule {rule}")
    return grid[["store_id", "product_id", "t", "dt", "fc", "fallback"]]


def naive_forecast(df, origin):
    """Comparison rule: flat mean of the last 7 days, no weekday pattern."""
    origin = pd.Timestamp(origin)
    hist = df[(df["dt"] > origin - pd.Timedelta(days=7)) & (df["dt"] <= origin)]
    m = hist.groupby(["store_id", "product_id"])["demand"].mean().rename("naive").reset_index()
    return m.merge(pd.DataFrame({"t": np.arange(1, HORIZON + 1)}), how="cross")


def score_origin(fc_df, nv_df, actual, origin, label):
    """Ratios (store-week) and accuracy metrics for one forecast origin."""
    origin = pd.Timestamp(origin)
    win = actual[(actual["dt"] > origin) & (actual["dt"] <= origin + pd.Timedelta(days=HORIZON))].copy()
    win["t"] = (win["dt"] - origin).dt.days
    m = fc_df.merge(win[["store_id", "product_id", "t", "demand"]], on=["store_id", "product_id", "t"], how="left")
    m = m.merge(nv_df, on=["store_id", "product_id", "t"], how="left")
    n_missing = int(m["demand"].isna().sum())
    if n_missing:
        print(f"WARNING: {label}: {n_missing} of {len(m)} validation rows have no actual demand; "
              f"ratios/metrics use available rows only", file=sys.stderr)
        m = m.dropna(subset=["demand"])
    ratios = []
    for s in STORES:
        ms = m[m.store_id == s]
        f, a = ms["fc"].sum(), ms["demand"].sum()
        ratios.append({"origin": origin.date(), "store_id": s, "actual": a, "forecast": f,
                       "ratio": a / f if f > 0 else np.nan})
    wk = m.groupby(["store_id", "product_id"])[["fc", "naive", "demand"]].sum()
    total = m["demand"].sum()
    metrics = {
        "origin": origin.date(),
        "bias_weekly_total": (m["fc"].sum() - total) / total,
        "wape_store_product_week": (wk["fc"] - wk["demand"]).abs().sum() / wk["demand"].sum(),
        "wape_naive_store_product_week": (wk["naive"] - wk["demand"]).abs().sum() / wk["demand"].sum(),
        "wape_store_product_day": (m["fc"] - m["demand"]).abs().sum() / total,
        "wape_naive_store_product_day": (m["naive"] - m["demand"]).abs().sum() / total,
    }
    return ratios, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="full recovered demand through the cutoff")
    ap.add_argument("--backtest", action="append", default=[],
                    help="FILE:CUTOFF (repeatable); file built only from data through CUTOFF")
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--cutoff", default="2024-06-25")
    ap.add_argument("--rule", default="indexed7", choices=["weekday", "indexed", "indexed7"])
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    cutoff = pd.Timestamp(args.cutoff)
    df = load(args.csv)
    if df["dt"].max() > cutoff:
        sys.exit(f"ERROR: data contain dates after the cutoff {cutoff.date()}; remove the evaluation week.")
    if set(df["store_id"].unique()) != set(STORES):
        sys.exit(f"ERROR: stores in data {sorted(df['store_id'].unique())} != {STORES}")
    n_products = df["product_id"].nunique()
    print(f"products: {n_products} (expected 29); days: {df['dt'].nunique()} (expected 90); "
          f"rows: {len(df)} (expected 7,830)")

    # 1. final point forecast for the 7 planning days
    fc = weekday_forecast(df, cutoff, args.rule)
    assert len(fc) == len(STORES) * n_products * HORIZON
    print(f"point forecast rows: {len(fc)} (expected 609); rows using 28-day-mean fallback: {int(fc.fallback.sum())}")

    # 2. validation: leak-free cutoff files if given, otherwise rolling origins in one file
    ratio_rows, metric_rows = [], []
    if args.backtest:
        for spec in args.backtest:
            path, cut = spec.rsplit(":", 1)
            d = load(path)
            if d["dt"].max() > pd.Timestamp(cut):
                sys.exit(f"ERROR: {path} contains dates after its cutoff {cut}.")
            f_o = weekday_forecast(d, cut, args.rule)
            n_o = naive_forecast(d, cut)
            r, m = score_origin(f_o, n_o, df, cut, path)
            ratio_rows += r
            metric_rows.append(m)
    else:
        print("NOTE: no --backtest files given; using rolling origins inside the single file "
              "(rough check only).", file=sys.stderr)
        origin = cutoff - pd.Timedelta(days=HORIZON)
        while origin - pd.Timedelta(days=HIST_DAYS - 1) >= df["dt"].min():
            r, m = score_origin(weekday_forecast(df, origin, args.rule), naive_forecast(df, origin), df, origin, str(origin.date()))
            ratio_rows += r
            metric_rows.append(m)
            origin -= pd.Timedelta(days=HORIZON)

    bt = pd.DataFrame(ratio_rows)
    mt = pd.DataFrame(metric_rows)
    ratios = bt["ratio"].dropna().values
    kappa = np.percentile(ratios, QUANTILES)   # linear interpolation
    print(f"\nvalidation origins: {mt['origin'].astype(str).tolist()}; store-week ratios: n={len(ratios)}; "
          f"min={ratios.min():.3f} max={ratios.max():.3f}")
    print("accuracy of the weekday rule vs. flat 7-day-mean comparison:")
    print(mt.round(4).to_string(index=False))
    print("multipliers:", {n: round(float(k), 3) for n, k in zip(NAMES, kappa)}, "weights:", dict(zip(NAMES, WEIGHTS)))
    if len(ratios) < 10:
        print(f"CAUTION: only {len(ratios)} ratios, so the 10th/90th percentiles are close to the smallest/largest "
              "observed values; describe the multipliers as rough.", file=sys.stderr)
    assert abs(sum(WEIGHTS) - 1) < 1e-12

    # 3. scenarios: d_{spt,omega} = kappa_omega * point forecast
    parts = []
    for n, k, w in zip(NAMES, kappa, WEIGHTS):
        sc = fc[["store_id", "product_id", "t", "dt"]].copy()
        sc["scenario"] = n
        sc["weight"] = w
        sc["demand"] = k * fc["fc"].values
        parts.append(sc)
    scen = pd.concat(parts, ignore_index=True)
    assert len(scen) == 1827, len(scen)
    assert (scen["demand"] >= 0).all()

    fc.to_csv(os.path.join(args.outdir, "point_forecast_609.csv"), index=False)
    bt.to_csv(os.path.join(args.outdir, "backtest_ratios.csv"), index=False)
    mt.to_csv(os.path.join(args.outdir, "backtest_metrics.csv"), index=False)
    scen.to_csv(os.path.join(args.outdir, "scenarios_1827.csv"), index=False)

    reg = scen.groupby(["scenario", "t"])["demand"].sum().unstack(0)
    print("\nRegion total demand by planning day and scenario:")
    print(reg[NAMES].round(2))
    print("\nChecks passed: 609 forecast rows, 1,827 scenario rows, weights sum to 1, no negatives.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Milestone 5, Part 1: demand uncertainty by Monte Carlo simulation.

Builds on forecast_scenarios.py (Section 2.3). Inputs are the three recovered-demand files
(columns store_id, product_id, dt, demand):

    python3 monte_carlo.py --full recovered_demand.csv \
        --cut 2024-06-11:demand_cutoff_june11.csv --cut 2024-06-18:demand_cutoff_june18.csv \
        --outdir mc_out [--n 2000] [--seed 21]

Model. For every backtest origin (weekly, stepping back from June 18) we forecast the next seven
days with the Section 2.3 rule and split the realized/forecast ratio into three nested pieces:

    actual_spt = forecast_spt * R_sw * D_stw * rho_sptw

    R_sw   store-week ratio (all products, all days)        -> parametric: log R = mu + f_w + e_sw
    D_stw  store-day ratio relative to the store-week ratio -> bootstrapped per store
    rho    product-day ratio relative to the store-day ratio-> bootstrapped per store-product

f_w is a week effect shared by the three stores, e_sw a store deviation. mu is also drawn from its
estimation error (only 8 weeks). The D and rho pools are rescaled to mean one, so they add noise
but do not move the level. Simulated paths apply the same structure to the FINAL forecast
for June 26-July 2. The documented command supplies cutoff files for all eight origins. A missing --cut
would fall back to the full recovered file, so use the complete command or root wrapper.
Realized validation demand is estimated from full-period recovered demand.

Load the paths:  z = np.load("mc_out/mc_paths.npz");  z["demand"]  # (N, 609) float32
                 keys: z["store_id"], z["product_id"], z["t"], z["dt"]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forecast_scenarios as F  # noqa: E402

STORES = F.STORES
H = 7
RULE = "indexed7"
BASE_R = 144.43  # Section 3.3 baseline regional supply proxy (observed-sales P90)
RECAL_R = 170.06  # P90 of recovered-demand regional daily totals


def backtest(full, cuts, n_origins, last_cutoff, rule):
    rows = []
    last = pd.Timestamp(last_cutoff) - pd.Timedelta(days=H)
    for k in range(n_origins):
        o = last - pd.Timedelta(days=H * k)
        key = o.strftime("%Y-%m-%d")
        src = cuts.get(key, full)
        if o - pd.Timedelta(days=F.HIST_DAYS - 1) < full["dt"].min():
            sys.exit(f"origin {key} has less than 28 days of history")
        fc = F.weekday_forecast(src, o, rule)
        act = full[(full.dt > o) & (full.dt <= o + pd.Timedelta(days=H))][
            ["store_id", "product_id", "dt", "demand"]].rename(columns={"demand": "actual"})
        m = fc.merge(act, on=["store_id", "product_id", "dt"], how="left")
        if m["actual"].isna().any():
            sys.exit(f"origin {key}: missing actual demand")
        m["origin"] = o
        m["leak_free"] = key in cuts
        rows.append(m)
    return pd.concat(rows, ignore_index=True)


def decompose(bt):
    """Add R (store-week), D (store-day vs. week), rho (product-day vs. store-day)."""
    bt = bt[bt.fc > 0].copy()
    w = bt.groupby(["origin", "store_id"])[["fc", "actual"]].sum()
    w["R"] = w.actual / w.fc
    d = bt.groupby(["origin", "store_id", "t"])[["fc", "actual"]].sum()
    d["Q"] = d.actual / d.fc
    bt = bt.merge(w[["R"]].reset_index(), on=["origin", "store_id"])
    bt = bt.merge(d[["Q"]].reset_index(), on=["origin", "store_id", "t"])
    bt["D"] = bt.Q / bt.R
    bt["rho"] = bt.actual / (bt.fc * bt.Q)
    return bt


def fit(bt, origins):
    """Fit the three levels using only the given origins."""
    b = bt[bt.origin.isin(origins)]
    R = b.groupby(["origin", "store_id"]).R.first().unstack()          # W x S
    L = np.log(R[STORES].values)
    W, S = L.shape
    mu = L.mean()
    wk = L.mean(axis=1)
    s2e = ((L - wk[:, None]) ** 2).sum() / (W * (S - 1))
    s2f = max(0.0, wk.var(ddof=1) - s2e / S)
    se_mu = np.sqrt(s2f / W + s2e / (W * S))
    # Pools are rescaled to mean one: the level of the simulation is carried by the store-week
    # factor alone. Without this, product pools average about 1.03 (a high forecast tends to be
    # followed by a lower ratio, and sampling the ratio independently of the forecast level
    # loses that link), which would shift every simulated total up by about 3%.
    def unit_mean(x):
        m = x.mean()
        return x / m if m > 0 else np.ones_like(x)
    Dpool = {s: unit_mean(b[b.store_id == s].drop_duplicates(["origin", "t"]).D.values) for s in STORES}
    rpool = {k: unit_mean(g.rho.values) for k, g in b.groupby(["store_id", "product_id"])}
    return dict(mu=mu, sig_f=np.sqrt(s2f), sig_e=np.sqrt(s2e), se_mu=se_mu, W=W, Dpool=Dpool, rpool=rpool)


def simulate(fc, P, N, rng):
    """fc: DataFrame (store_id, product_id, t, fc). Returns (N, len(fc)) demand paths."""
    s_pos = fc.store_id.map({s: i for i, s in enumerate(STORES)}).values
    t_pos = fc.t.values - 1
    mu = rng.normal(P["mu"], P["se_mu"], N)
    f = rng.normal(0, P["sig_f"], N)
    e = rng.normal(0, P["sig_e"], (N, len(STORES)))
    m = np.exp(mu[:, None] + f[:, None] + e)                                  # N x S
    D = np.stack([rng.choice(P["Dpool"][s], size=(N, H)) for s in STORES], 1)  # N x S x H
    rho = np.empty((N, len(fc)))
    for (s, p), idx in fc.groupby(["store_id", "product_id"]).indices.items():
        pool = P["rpool"][(s, p)]
        rho[:, idx] = rng.choice(pool, size=(N, len(idx)))
    return fc.fc.values[None, :] * m[:, s_pos] * D[:, s_pos, t_pos] * rho


def pct(x, q):
    return np.percentile(x, q, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--cut", action="append", default=[], help="CUTOFF:FILE, repeatable")
    ap.add_argument("--outdir", default="mc_out")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--origins", type=int, default=8)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--scenarios", default=None, help="scenarios_1827.csv to compare against")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    full = F.load(a.full)
    cuts = {}
    for spec in a.cut:
        c, p = spec.split(":", 1)
        d = F.load(p)
        if d.dt.max() > pd.Timestamp(c):
            sys.exit(f"{p} has dates after its cutoff {c}")
        cuts[c] = d
    cutoff = pd.Timestamp("2024-06-25")
    if full.dt.max() > cutoff:
        sys.exit("full file extends past the June 25 cutoff")

    bt = decompose(backtest(full, cuts, a.origins, cutoff, RULE))
    origins = sorted(bt.origin.unique())
    P = fit(bt, origins)
    fc = F.weekday_forecast(full, cutoff, RULE).sort_values(["store_id", "product_id", "t"]).reset_index(drop=True)
    assert len(fc) == 609
    paths = simulate(fc, P, a.n, rng)
    assert paths.shape == (a.n, 609) and np.isfinite(paths).all() and (paths >= 0).all()

    # ---- backtest tables ----
    ratios = bt.groupby(["origin", "store_id"]).agg(R=("R", "first"), leak_free=("leak_free", "first")).reset_index()
    ratios.to_csv(os.path.join(a.outdir, "mc_backtest_ratios.csv"), index=False)
    per_origin = []
    for o, g in bt.groupby("origin"):
        wk = g.groupby(["store_id", "product_id"])[["fc", "actual"]].sum()
        tot = g.actual.sum()
        per_origin.append(dict(origin=o.date(), leak_free=bool(g.leak_free.iloc[0]),
                               bias=(g.fc.sum() - tot) / tot,
                               wape_week=(wk.fc - wk.actual).abs().sum() / tot,
                               wape_day=(g.fc - g.actual).abs().sum() / tot))
    pd.DataFrame(per_origin).to_csv(os.path.join(a.outdir, "mc_forecast_accuracy_by_origin.csv"), index=False)

    # ---- simulation summaries ----
    s_idx = {s: np.where(fc.store_id.values == s)[0] for s in STORES}
    reg_tot = paths.sum(1)
    base_tot = fc.fc.sum()
    qs = [5, 10, 25, 50, 75, 90, 95]
    rows = [dict(item="region week total", **{f"P{q}": v for q, v in zip(qs, pct(reg_tot, qs))},
                 mean=reg_tot.mean(), point_forecast=base_tot)]
    for s in STORES:
        x = paths[:, s_idx[s]].sum(1)
        rows.append(dict(item=f"store {s} week total", **{f"P{q}": v for q, v in zip(qs, pct(x, qs))},
                         mean=x.mean(), point_forecast=fc.fc.values[s_idx[s]].sum()))
    for t in range(1, H + 1):
        ix = np.where(fc.t.values == t)[0]
        x = paths[:, ix].sum(1)
        rows.append(dict(item=f"region day {t}", **{f"P{q}": v for q, v in zip(qs, pct(x, qs))},
                         mean=x.mean(), point_forecast=fc.fc.values[ix].sum()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(a.outdir, "mc_summary.csv"), index=False)

    # ---- how the 3 scenarios sit in the simulated distribution ----
    scen_rows = []
    if a.scenarios:
        sc = pd.read_csv(a.scenarios)
        for n in ["low", "typical", "high"]:
            tot = sc[sc.scenario == n].demand.sum()
            scen_rows.append(dict(scenario=n, week_total=tot, multiplier=tot / base_tot,
                                  sim_percentile=100 * (reg_tot < tot).mean()))
        pd.DataFrame(scen_rows).to_csv(os.path.join(a.outdir, "mc_scenario_positions.csv"), index=False)

    # ---- capacity exposure ----
    day_reg = np.stack([paths[:, np.where(fc.t.values == t)[0]].sum(1) for t in range(1, H + 1)], 1)  # N x 7
    cap = dict(
        p_week_above_7R_base=(reg_tot > 7 * BASE_R).mean(),
        p_week_above_7R_recal=(reg_tot > 7 * RECAL_R).mean(),
        mean_unmet_share_base=np.maximum(reg_tot - 7 * BASE_R, 0).mean() / reg_tot.mean(),
        mean_unmet_share_recal=np.maximum(reg_tot - 7 * RECAL_R, 0).mean() / reg_tot.mean(),
        mean_days_above_R_base=(day_reg > BASE_R).sum(1).mean(),
        mean_days_above_R_recal=(day_reg > RECAL_R).sum(1).mean(),
    )
    pd.Series(cap).to_csv(os.path.join(a.outdir, "mc_capacity_exposure.csv"), header=["value"])

    # ---- alternative 3-point scenarios from the simulated distribution (same format as Section 2.3) ----
    mcq = np.percentile(reg_tot / base_tot, [10, 50, 90])
    parts = []
    for n, k, wgt in zip(F.NAMES, mcq, F.WEIGHTS):
        s2 = fc[["store_id", "product_id", "t", "dt"]].copy()
        s2["scenario"], s2["weight"], s2["demand"] = n, wgt, k * fc.fc.values
        parts.append(s2)
    mc_sc = pd.concat(parts, ignore_index=True)
    assert len(mc_sc) == 1827 and (mc_sc.demand >= 0).all()
    mc_sc.to_csv(os.path.join(a.outdir, "mc_scenarios_1827.csv"), index=False)

    # ---- leave-one-week-out calibration of the week totals ----
    loo = []
    for o in origins:
        Pk = fit(bt, [x for x in origins if x != o])
        g = bt[bt.origin == o].sort_values(["store_id", "product_id", "t"]).reset_index(drop=True)
        sim = simulate(g[["store_id", "product_id", "t", "fc"]], Pk, a.n, rng)
        for s in STORES:
            ix = np.where(g.store_id.values == s)[0]
            x = sim[:, ix].sum(1); act = g.actual.values[ix].sum()
            loo.append(dict(origin=o.date(), unit=f"store {s}", actual=act, forecast=g.fc.values[ix].sum(),
                            sim_P10=np.percentile(x, 10), sim_P90=np.percentile(x, 90), pit=(x < act).mean()))
        x = sim.sum(1); act = g.actual.sum()
        loo.append(dict(origin=o.date(), unit="region", actual=act, forecast=g.fc.sum(),
                        sim_P10=np.percentile(x, 10), sim_P90=np.percentile(x, 90), pit=(x < act).mean()))
    loo = pd.DataFrame(loo)
    loo["inside_80"] = (loo.pit >= 0.1) & (loo.pit <= 0.9)
    loo.to_csv(os.path.join(a.outdir, "mc_loo_calibration.csv"), index=False)

    # ---- sensitivity: all origins from the full file (no leak-free forecasts) ----
    bt_full = decompose(backtest(full, {}, a.origins, cutoff, RULE))
    P2 = fit(bt_full, sorted(bt_full.origin.unique()))
    sim2 = simulate(fc, P2, a.n, rng).sum(1)

    # ---- save paths ----
    np.savez_compressed(os.path.join(a.outdir, "mc_paths.npz"), demand=paths.astype(np.float32),
                        store_id=fc.store_id.values, product_id=fc.product_id.values, t=fc.t.values,
                        dt=fc.dt.dt.strftime("%Y-%m-%d").values, weight=np.full(a.n, 1.0 / a.n))
    pd.DataFrame([dict(mu=P["mu"], sig_f=P["sig_f"], sig_e=P["sig_e"], se_mu=P["se_mu"], n_weeks=P["W"],
                       exp_mu=np.exp(P["mu"]), n_paths=a.n, seed=a.seed,
                       sens_full_only_P10=np.percentile(sim2, 10) / base_tot,
                       sens_full_only_P50=np.percentile(sim2, 50) / base_tot,
                       sens_full_only_P90=np.percentile(sim2, 90) / base_tot)]).to_csv(
        os.path.join(a.outdir, "mc_params.csv"), index=False)

    # ---- console report ----
    pd.set_option("display.width", 200)
    print(f"origins ({len(origins)}):", [str(o.date()) for o in origins], "| leak-free:",
          [str(o.date()) for o in origins if bt[bt.origin == o].leak_free.iloc[0]])
    print(f"fit: mu={P['mu']:.4f} (exp={np.exp(P['mu']):.3f})  sig_f={P['sig_f']:.4f}  sig_e={P['sig_e']:.4f}  se_mu={P['se_mu']:.4f}")
    print("\nstore-week ratios:\n", ratios.pivot(index="origin", columns="store_id", values="R").round(3).to_string())
    print("\nforecast accuracy by origin:\n", pd.DataFrame(per_origin).round(4).to_string(index=False))
    print("\nsimulated summary (normalized units):\n", summ.round(1).to_string(index=False))
    print("\nregion week total / point forecast: P10 %.3f P50 %.3f P90 %.3f (mean %.3f)" % (
        np.percentile(reg_tot, 10) / base_tot, np.percentile(reg_tot, 50) / base_tot,
        np.percentile(reg_tot, 90) / base_tot, reg_tot.mean() / base_tot))
    print("alternative scenario multipliers (simulated P10/P50/P90): %s, weights %s" % (np.round(mcq, 3), F.WEIGHTS))
    print("sensitivity (all origins from full file): P10 %.3f P50 %.3f P90 %.3f" % (
        np.percentile(sim2, 10) / base_tot, np.percentile(sim2, 50) / base_tot, np.percentile(sim2, 90) / base_tot))
    if scen_rows:
        print("\nthree scenarios inside the simulated distribution:\n", pd.DataFrame(scen_rows).round(3).to_string(index=False))
    print("\ncapacity exposure:", {k: round(float(v), 3) for k, v in cap.items()})
    print("\nleave-one-week-out calibration (PIT = share of simulations below the realized total):")
    print(loo.round(3).to_string(index=False))
    print("inside central 80%% interval: region %d/%d, store-weeks %d/%d" % (
        loo[loo.unit == "region"].inside_80.sum(), (loo.unit == "region").sum(),
        loo[loo.unit != "region"].inside_80.sum(), (loo.unit != "region").sum()))


if __name__ == "__main__":
    main()

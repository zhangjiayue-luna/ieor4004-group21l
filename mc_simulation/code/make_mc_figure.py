#!/usr/bin/env python3
"""Two-panel figure for the Monte Carlo section. Usage: python3 make_mc_figure.py mc_out"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "mc_out"
SURF, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {18: "#2a78d6", 145: "#eb6834", 235: "#1baf7a"}
BAND = "#efeeea"
BASE_R = 144.43

z = np.load(f"{out}/mc_paths.npz", allow_pickle=True)
reg = z["demand"].astype(float).sum(1)
pos = pd.read_csv(f"{out}/mc_scenario_positions.csv").set_index("scenario")
rat = pd.read_csv(f"{out}/mc_backtest_ratios.csv", parse_dates=["origin"])


def ordinal(k):
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.edgecolor": BASE,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURF, gridspec_kw={"width_ratios": [1, 1.05]})


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9)


# ---------- Panel A ----------
style(a)
bins = np.linspace(reg.min(), reg.max(), 41)
a.hist(reg, bins=bins, weights=np.full(len(reg), 100.0 / len(reg)), color=SERIES[18], edgecolor=SURF, linewidth=1.2)
a.set_ylim(0, 10.4)
a.set_yticks([0, 2, 4, 6, 8])
ymax = a.get_ylim()[1]
x7 = 7 * BASE_R
a.axvline(x7, color=INK, lw=1.4)
a.text(x7 - 8, 5.0, f"Supply limit now\n(7R) {x7:,.0f}", ha="right", va="center", fontsize=8.5, color=INK2)
for lab in ("low", "typical", "high"):
    x = pos.loc[lab, "week_total"]
    k = int(round(pos.loc[lab, "sim_percentile"]))
    a.axvline(x, color=INK2, lw=1.4, ls="--")
    a.text(x + 6, ymax * 0.985, f"{lab} {x:,.0f}\n{ordinal(k)} pct.", ha="left", va="top", fontsize=8.5, color=INK2)
a.set_xlabel("Region demand, June 26 to July 2 (normalized units)\nDashed: scenarios. pct. = percentile of simulated weeks", fontsize=9.5)
a.set_ylabel("% of 2,000 simulated weeks", fontsize=9.5)
a.set_title("A.  Simulated weekly demand against the three scenarios", loc="left", fontsize=10.5, fontweight="bold", pad=10)

# ---------- Panel B ----------
style(b)
origins = sorted(rat.origin.unique())
x = {o: i for i, o in enumerate(origins)}
clean = [x[o] for o in origins if rat[rat.origin == o].leak_free.iloc[0]]
all_clean = len(clean) == len(origins)
if not all_clean:
    b.axvspan(min(clean) - 0.5, max(clean) + 0.5, color=BAND, lw=0, zorder=0)
mult = {"high": 1.175, "typical": 1.045, "low": 0.943}
for lab, v in mult.items():
    b.axhline(v, color=MUTED, lw=1.0, ls="--", zorder=1)
b.axhline(1.0, color=BASE, lw=1.0, zorder=1)
last = {}
for s, c in SERIES.items():
    d = rat[rat.store_id == s].sort_values("origin")
    xs = [x[o] for o in d.origin]
    b.plot(xs, d.R, color=c, lw=1.6, zorder=3)
    b.scatter(xs, d.R, s=46, color=c, edgecolor=SURF, linewidth=1.4, zorder=4)
    last[s] = d.R.iloc[-1]
ys = dict(last)
order = sorted(ys, key=ys.get)
for i in range(1, len(order)):
    gap = 0.03 - (ys[order[i]] - ys[order[i - 1]])
    if gap > 0:
        ys[order[i]] += gap / 2
        ys[order[i - 1]] -= gap / 2
for s in order:
    b.text(len(origins) - 1 + 0.18, ys[s], f"store {s}", color=INK2, fontsize=8.5, va="center", ha="left")
b.set_xlim(-0.5, len(origins) - 1 + 1.15)
b.set_ylim(0.87, 1.28)
b.set_xticks(range(len(origins)))
b.set_xticklabels([(o + pd.Timedelta(days=1)).strftime("%b %-d") for o in origins], fontsize=8.5)
b.set_xlabel("First day of the forecast week", fontsize=9.5)
b.set_ylabel("Actual ÷ forecast (weekly store total)", fontsize=9.5)
if not all_clean:
    b.text(np.mean(clean), 1.265, "no look-ahead", ha="center", va="center", fontsize=8.5, color=INK2)
r = b.secondary_yaxis("right")
r.set_yticks(list(mult.values()))
r.set_yticklabels([f"{k} {v:.3f}" for k, v in mult.items()], fontsize=8.5)
r.tick_params(length=0, colors=INK2)
r.spines["right"].set_visible(False)
b.set_title("B.  How far each store's week missed the forecast", loc="left", fontsize=10.5, fontweight="bold", pad=10)

fig.tight_layout(w_pad=3)
fig.savefig(f"{out}/mc_figure.png", dpi=200, facecolor=SURF)
print("saved", f"{out}/mc_figure.png")

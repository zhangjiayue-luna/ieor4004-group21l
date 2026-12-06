# Demand recovery and holdout data preparation

These scripts rebuild all demand input files from the public FreshRetailNet-50K dataset
(Hugging Face: `Dingdong-Inc/FreshRetailNet-50K`), split by milestone.

| Script | Milestone | What it does |
|---|---|---|
| `recovery_common.py` | — | Shared code (data loading, Day Type Matching, output checks). Not run directly. |
| `m3_demand_recovery.py` | M3 | Descriptive statistics, recovery validation, training demand files |
| `m4_store_summary.py` | M4 | Store-level summary from the M3 file (no new files) |
| `m5_cutoffs_and_holdout.py` | M5 | Six extra cutoff files for MC calibration, holdout demand files |

Keep all four `.py` files in the same folder.

## Requirements

```bash
pip install pandas numpy datasets
```

No Gurobi license is needed. M3 and M5 download the dataset (internet access required).

## How to run

Run from the folder that holds the scripts, in this order:

```bash
python m3_demand_recovery.py
python m4_store_summary.py
python m5_cutoffs_and_holdout.py
```

M3 and M5 print their output folder at the start and the end. Default folders:

```
outputs/M3/   recovered_demand.csv, demand_cutoff_june11.csv, demand_cutoff_june18.csv
outputs/M5/   demand_cutoff_april30.csv ... demand_cutoff_june4.csv,
              eval_recovered_demand_609.csv, eval_recovered_demand_plus25_609.csv
```

M4 reads `outputs/M3/recovered_demand.csv`, so run M3 first
(or pass another file with `--input`).

## Outputs

| File | Rows | Dates | Script | Purpose |
|---|---|---|---|---|
| `recovered_demand.csv` | 7,830 | Mar 28 – Jun 25 | M3 | Final training demand (forecast, scenarios, MILP, baseline) |
| `demand_cutoff_june11.csv` | 6,612 | Mar 28 – Jun 11 | M3 | Validation-week forecast (M3); MC origin (M5) |
| `demand_cutoff_june18.csv` | 7,221 | Mar 28 – Jun 18 | M3 | Validation-week forecast (M3); MC origin (M5) |
| `demand_cutoff_april30.csv` | 2,958 | Mar 28 – Apr 30 | M5 | MC calibration origin |
| `demand_cutoff_may7.csv` | 3,567 | Mar 28 – May 7 | M5 | MC calibration origin |
| `demand_cutoff_may14.csv` | 4,176 | Mar 28 – May 14 | M5 | MC calibration origin |
| `demand_cutoff_may21.csv` | 4,785 | Mar 28 – May 21 | M5 | MC calibration origin |
| `demand_cutoff_may28.csv` | 5,394 | Mar 28 – May 28 | M5 | MC calibration origin |
| `demand_cutoff_june4.csv` | 6,003 | Mar 28 – Jun 4 | M5 | MC calibration origin |
| `eval_recovered_demand_609.csv` | 609 | Jun 26 – Jul 2 | M5 | Holdout evaluation |
| `eval_recovered_demand_plus25_609.csv` | 609 | Jun 26 – Jul 2 | M5 | +25% lost-demand stress test |

The M5 Monte Carlo calibration uses eight origins (Apr 30 – Jun 18). The June 11 and
June 18 files are produced only by the M3 script and are not duplicated in `outputs/M5/`.

Columns in every file: `store_id, product_id, dt, sale_amount, demand`.
Each cutoff file uses only in-stock hours up to its own cutoff as matching references.
The holdout files use only training-period (Mar 28 – Jun 25) in-stock hours.

## Expected totals (check against the submitted files)

| File | Sum of `sale_amount` | Sum of `demand` |
|---|---|---|
| `recovered_demand.csv` | 11,115.15 | 13,272.11 |
| `demand_cutoff_june11.csv` | 9,299.67 | 11,111.09 |
| `demand_cutoff_june18.csv` | 10,126.91 | 12,118.70 |
| `demand_cutoff_april30.csv` | 3,991.85 | 5,037.29 |
| `demand_cutoff_may7.csv` | 4,851.34 | 6,042.85 |
| `demand_cutoff_may14.csv` | 5,745.62 | 7,100.10 |
| `demand_cutoff_may21.csv` | 6,621.81 | 8,083.09 |
| `demand_cutoff_may28.csv` | 7,521.35 | 9,083.89 |
| `demand_cutoff_june4.csv` | 8,404.03 | 10,059.99 |
| `eval_recovered_demand_609.csv` | 913.17 | 1,106.75 |
| `eval_recovered_demand_plus25_609.csv` | 913.17 | 1,155.15 |

## Script-to-report mapping

| Script | Report results it reproduces |
|---|---|
| `m3_demand_recovery.py` | M3 Table 1 (descriptive statistics by store); M3 Table 3 (demand estimation validation); k selection check for the matching threshold |
| `m4_store_summary.py` | M4/M5 Table 1 (observed sales and recovered demand daily means by store); +19.4% regional uplift |
| `m5_cutoffs_and_holdout.py` | M5 Section 7.2 holdout totals; Holdout Demand Recovery and +25% Adjustment table (final report) |

## Integrated repository reproduction

From the repository root, run `python reproduce_project.py` to rebuild the full data chain and verify saved-plan analyses. `python run_upstream.py` runs only data rebuilding and common-path scoring. Both use a separate `reproduction_runs/upstream/` folder and preserve submitted inputs. The public raw source is pinned to revision `c374e85975c82816c495acfa904cc55ab14a47d3`.

# IEOR E4004 — Group 21L — Final Report

Jiayue Zhang, Yue Peng, Andrew Bian, Langzhuo Liu, Hang Seo Cho

The final report carries forward the complete optimization model and sensitivity
analysis, then responds to feedback with controlled assortment/delivery diagnostics,
matched-total demand counterfactuals, a common physical receiving rule, loss
attribution and hypothetical value-weighted service. The updated report also reoptimizes the MILP under all six predefined product-value profiles against a value-aware ranking baseline. All M5 primary inputs are retained.

## Start here

This repository contains code, data and computational results. The report PDF is submitted separately through Canvas; report PDFs and LaTeX sources are not included in the current repository tree.

- `Group21L_M6_Results.ipynb`: executed final-results notebook.
- `REPRODUCIBILITY.txt`: detailed setup, commands, mappings, assumptions and limits.
- `data/`: retained inputs plus explicitly hypothetical product-value weights.
- `value_optimization.py`: value-aware objective extension, six MILP solves, matched value-aware baselines and saved-plan replay.
- `diagnostics/value_optimization/`: complete case designs, plans, logs, scores and plots for all six profiles.
- `diagnostics/`: reproducible M6 analyses, saved fixed-assortment solves, figures,
  paired comparisons and record-level outputs.
- `gurobi_model.py`, `sensitivity_analysis.py`, original notebook/results and
  `evaluation/code/`: original model and common evaluation implementations.
- `archive/`: superseded supplementary computational records, not active results.

## Reproduce the complete data and scoring chain

```bash
python -m pip install -r requirements.txt
python reproduce_project.py
```

This downloads the pinned public FreshRetailNet revision on the first run, rebuilds recovered demand, all eight cutoff files and both holdout files, regenerates forecasts and MC paths, checks them against submitted inputs, and verifies all saved-plan scores and diagnostics. No solver license is required for this workflow. Generated upstream files are written to `reproduction_runs/upstream/`; submitted inputs remain unchanged. A successful run writes `project_verification.json`. New optimization solves are separate and require a personal Gurobi license.

- `demand_recovery/`: shared recovery code, M3/M4/M5 scripts and running instructions.
- `mc_simulation/code/`: forecast, MC generation and figure scripts.
- `mc_simulation/data/`: all eight cutoff files, recovered training demand, both holdout files and planning-scenario snapshot.
- `mc_simulation/README_run.md`: standalone MC commands.
- `run_upstream.py`: rebuild and validate upstream data and common-path scoring.
- `audit/complete_project_reproduction.json`: recorded full-chain verification.

## Reproduce recorded results only

From this root folder:

```bash
python -m pip install -r requirements.txt
python verify_submission.py
python reproduce_m6.py
```

The recorded-result pipeline does not require a new solve or Gurobi license. It
writes `m6_verification.json`. A personal license is required only for new Gurobi
experiments. `input_manifest.csv` checks immutable inputs and saved plans.

Optional fixed-assortment re-solves preserve reported snapshots:

```bash
python diagnostics/diagnostic_audit.py --repo . --solve-fixed --time-limit 180
```

Optional value-aware re-solves also preserve reported snapshots:

```bash
python value_optimization.py --solve --time-limit 60
```

Their outputs go to `diagnostics/value_optimization_new/`. Fixed-assortment outputs go to `diagnostics/new_fixed_experiment/`. New incumbents may differ across
machines; compare solver bounds and gaps as well as loss. See the guide before
running original M4 scripts, which write into original result directories.

## Key interpretation limits

Losses are relative penalty points. Hypothetical value weights are not real
prices or currency. The hybrid uses MILP selection with rule-based deliveries;
its improvements on reused evaluation paths require independent validation. The report explicitly treats optimization as a possible contributor through decision modules; the complete fixed-delivery policy requires further improvement.
A common arrival-rejection rule enforces physical capacity for all policies.

The upstream recovery and MC-generation code and all eight cutoff snapshots are now included. Public raw data are pinned to revision `c374e85975c82816c495acfa904cc55ab14a47d3`. MC generation uses seed 21, all eight origin-specific recovery files, and 2,000 paths. The scoring representation rounds float32 NPZ demand to four decimal places after float64 conversion, matching the submitted CSV. Paths 1–10 are reserved; 1,990 paths are scored. Recovered demand is an estimate, not observed uncensored demand. The eight-week calibration is small, and fresh-week policy validation is still needed. Superseded ten-path artifacts remain historical only.

AI assisted coding, diagnostics, checks, figures and writing. Team members retain
responsibility for submitted methods, assumptions, interpretation and code.

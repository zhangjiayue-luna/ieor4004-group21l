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

## Reproduce recorded results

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

This package replays retained forecasts and supplied MC paths. The upstream
MC-generation script and all eight cutoff recovery files were not supplied;
independent reconstruction of those upstream inputs is not claimed. Old ten-path
supplementary artifacts are segregated with provenance notes; central report
results do not rely on them.

AI assisted coding, diagnostics, checks, figures and writing. Team members retain
responsibility for submitted methods, assumptions, interpretation and code.

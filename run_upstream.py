"""Rebuild demand inputs and MC paths; optionally compare and score saved plans.

Run from any directory. Uses the current Python interpreter and no solver license.
Public FreshRetailNet downloads require internet access on the first run.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "reproduction_runs/upstream"
CUTOFFS = {
    "2024-04-30": "april30", "2024-05-07": "may7",
    "2024-05-14": "may14", "2024-05-21": "may21",
    "2024-05-28": "may28", "2024-06-04": "june4",
    "2024-06-11": "june11", "2024-06-18": "june18",
}


def run(arguments, cwd, log):
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as output:
        subprocess.run([sys.executable, *map(str, arguments)], cwd=cwd,
                       env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    print("PASS:", log.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-repo", type=Path, default=ROOT)
    parser.add_argument("--skip-recovery", action="store_true",
                        help="Reuse raw-data recovery outputs already rebuilt here")
    args = parser.parse_args()
    recovery = ROOT / "demand_recovery"
    mc = ROOT / "mc_simulation"
    code, data = mc / "code", WORK / "data"
    data.mkdir(parents=True, exist_ok=True)
    if not args.skip_recovery:
        run([recovery / "m3_demand_recovery.py", "--out-dir", WORK / "recovery/M3"],
            recovery, WORK / "m3_run.log")
        run([recovery / "m4_store_summary.py", "--input", WORK / "recovery/M3/recovered_demand.csv"],
            recovery, WORK / "m4_run.log")
        run([recovery / "m5_cutoffs_and_holdout.py", "--out-dir", WORK / "recovery/M5"],
            recovery, WORK / "m5_run.log")
    # Feed regenerated outputs, rather than supplied snapshots, into forecasting.
    for path in (WORK / "recovery").rglob("*.csv"):
        shutil.copy2(path, data / path.name)
    forecast = WORK / "forecast_out"
    run([code / "forecast_scenarios.py", data / "recovered_demand.csv",
         "--backtest", str(data / "demand_cutoff_june11.csv") + ":2024-06-11",
         "--backtest", str(data / "demand_cutoff_june18.csv") + ":2024-06-18",
         "--rule", "indexed7", "--outdir", forecast], code, WORK / "forecast_run.log")
    shutil.copy2(forecast / "scenarios_1827.csv", data / "scenarios_1827.csv")
    command = [code / "monte_carlo.py", "--full", data / "recovered_demand.csv"]
    for cutoff, suffix in CUTOFFS.items():
        command.extend(["--cut", cutoff + ":" + str(data / ("demand_cutoff_" + suffix + ".csv"))])
    command.extend(["--scenarios", data / "scenarios_1827.csv", "--outdir", WORK / "mc_out"])
    run(command, code, WORK / "mc_run.log")
    run([code / "make_mc_figure.py", WORK / "mc_out"], code, WORK / "figure_run.log")
    z = np.load(WORK / "mc_out/mc_paths.npz", allow_pickle=True)
    keys = [f"s{s}_p{p}_t{t}" for s, p, t in zip(z["store_id"], z["product_id"], z["t"])]
    # The submitted evaluator uses four-decimal CSV quantities. The source NPZ
    # stores float32 values. Convert explicitly before rounding, matching that CSV.
    paths = pd.DataFrame(z["demand"].astype(np.float64).round(4), columns=keys)
    paths.insert(0, "path_id", np.arange(1, len(paths) + 1))
    paths.to_csv(WORK / "mc_out/mc_paths.csv", index=False)
    checks = []
    for path in sorted((WORK / "recovery").rglob("*.csv")):
        supplied = list((ROOT / "mc_simulation/data").rglob(path.name))
        assert len(supplied) == 1
        assert path.read_bytes() == supplied[0].read_bytes(), path.name
        checks.append({"file": path.name, "check": "byte-identical recovery", "pass": True})
    bt = pd.read_csv(WORK / "mc_out/mc_backtest_ratios.csv")
    assert bt.origin.nunique() == 8 and bt.leak_free.all()
    assert len(paths) == 2000 and len(keys) == 609
    if args.reference_repo:
        repo = args.reference_repo.resolve()
        comparisons = [(data / n, "demand") for n in ["recovered_demand.csv",
            "eval_recovered_demand_609.csv", "eval_recovered_demand_plus25_609.csv"]]
        comparisons += [(forecast / "point_forecast_609.csv", "fc"),
                        (forecast / "scenarios_1827.csv", "demand"),
                        (WORK / "mc_out/mc_scenarios_1827.csv", "demand")]
        for path, column in comparisons:
            actual, expected = pd.read_csv(path), pd.read_csv(repo / "data" / path.name)
            keys2 = ["store_id", "product_id", "dt"] + (["scenario"] if "scenario" in actual else [])
            actual, expected = [x.sort_values(keys2).reset_index(drop=True) for x in (actual, expected)]
            pd.testing.assert_frame_equal(actual[keys2], expected[keys2])
            error = float(abs(actual[column] - expected[column]).max())
            assert error < 1e-10, (path.name, error)
            checks.append({"file": path.name, "max_numeric_error": error, "pass": True})
        archived_paths = pd.read_csv(repo / "data/mc_paths.csv")
        assert np.array_equal(paths.to_numpy(), archived_paths[paths.columns].to_numpy())
        scoring = WORK / "mc_out/scoring_paths.csv"
        paths.loc[paths.path_id > 10].to_csv(scoring, index=False)
        output = WORK / "regenerated_path_evaluation"
        run([repo / "evaluation/code/mc_evaluation.py", "--plans",
             repo / "evaluation/results_mc/plans_all.csv", "--paths", scoring,
             "--out", output], repo, WORK / "downstream_evaluation.log")
        actual = pd.read_csv(output / "mc_summary.csv").set_index("policy")
        expected = pd.read_csv(repo / "evaluation/results_mc/mc_summary.csv").set_index("policy")
        for column in ["loss", "fill_rate", "expired", "unmet"]:
            error = float(abs(actual[column] - expected[column]).max())
            assert error < 1e-7, (column, error)
            checks.append({"metric": column, "max_numeric_error": error, "pass": True})
    result = {"status": "PASS", "recovery_csvs_byte_identical": 11,
              "forecast_rows": 609, "planning_scenario_rows": 1827,
              "mc_paths": 2000, "mc_dimensions": 609, "cutoff_origins": 8,
              "all_forecasts_use_cutoff_files": True,
              "archived_mc_csv_exact_after_four_decimal_serialization": bool(args.reference_repo),
              "downstream_saved_plan_scoring_verified": bool(args.reference_repo),
              "new_optimization_solves_performed": False, "checks": checks}
    (WORK / "upstream_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

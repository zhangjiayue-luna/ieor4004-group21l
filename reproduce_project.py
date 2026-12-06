"""Rebuild upstream data and verify all recorded decision scores; no new solves."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    for name in ["run_upstream.py", "reproduce_m6.py"]:
        subprocess.run([sys.executable, str(ROOT / name)], cwd=ROOT, check=True)
    upstream = json.loads((ROOT / "reproduction_runs/upstream/upstream_verification.json").read_text())
    downstream = json.loads((ROOT / "m6_verification.json").read_text())
    if upstream["status"] != "PASS" or downstream["status"] != "PASS":
        raise RuntimeError("A reproduction stage did not pass")
    record = {
        "status": "PASS",
        "upstream_forecast_and_mc_generation_reproduced": True,
        "new_optimization_solves_performed": False,
        "scope": "Pinned public raw data to recovered inputs, forecasts, MC paths, saved-plan scoring and all M6 diagnostics",
        "upstream": upstream,
        "downstream": downstream,
    }
    (ROOT / "project_verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))

if __name__ == "__main__":
    main()

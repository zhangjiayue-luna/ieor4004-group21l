"""Reproduce final-report analysis from retained inputs and saved feasible plans.

No new solve or Gurobi license is needed. New fixed-assortment experiments are
available separately; they do not overwrite the reported plan snapshots.
"""
from pathlib import Path
import subprocess
import sys
import json
import pandas as pd
ROOT=Path(__file__).resolve().parent

def main():
    import verify_submission
    verification=verify_submission.main()
    for command in [
        ['optimization_analysis.py'],
        ['reproduce_m5.py'],
        ['diagnostics/diagnostic_audit.py','--repo',str(ROOT)],
        ['diagnostics/make_diagnostic_figures.py'],
        ['value_optimization.py'],
    ]:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)
    s=pd.read_csv(ROOT/'diagnostics/tables/performance_summary.csv')
    # Full-precision targets are distributed separately for every report diagnostic.
    reference=json.loads((ROOT/'diagnostics/expected_metrics.json').read_text())
    maximum=0.
    for record in reference:
        g=s[(s.dataset==record['dataset'])&(s.regime==record['regime'])&(s.policy==record['policy'])]
        if len(g)!=1:raise ValueError('Missing or duplicate diagnostic record')
        for col in ['loss','fill_rate','expired','rejected']:
            error=abs(float(g.iloc[0][col])-record[col]);maximum=max(maximum,error)
            if error>1e-7:raise ValueError(f'Diagnostic result differs: {record["policy"]}, {col}, {error}')
    values=pd.read_csv(ROOT/'diagnostics/value_optimization/tables/performance_summary.csv')
    value_reference=json.loads((ROOT/'diagnostics/value_optimization/expected_metrics.json').read_text())
    for record in value_reference:
        g=values[(values.case==record['case'])&(values.dataset==record['dataset'])&(values.regime==record['regime'])&(values.policy==record['policy'])]
        if len(g)!=1:raise ValueError('Missing value-optimization record')
        for col in ['value_loss','value_fill','value_unmet','expired','rejected']:
            err=abs(float(g.iloc[0][col])-record[col]);maximum=max(maximum,err)
            if err>1e-7:raise ValueError('Value optimization score differs')
    verification.update(archived_mc_reproduced=True,final_diagnostic_records_verified=len(reference),
                        value_optimization_records_verified=len(value_reference),
                        maximum_diagnostic_metric_error=maximum,
                        upstream_forecast_and_mc_generation_reproduced=False,
                        reproduction_scope='Retained forecasts, scenarios, MC paths and feasible plans to report results',
                        status='PASS')
    (ROOT/'m6_verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()

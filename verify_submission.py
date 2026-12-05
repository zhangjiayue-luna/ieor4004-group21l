"""Verify immutable inputs, model layouts and the causal receiving simulator."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent

def main():
    checked=0
    with (ROOT/'input_manifest.csv').open() as f:
        for row in csv.DictReader(f):
            p=ROOT/row['path']
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
                raise ValueError('Immutable file differs: '+row['path'])
            checked+=1
    sys.path[:0]=[str(ROOT),str(ROOT/'evaluation/code'),str(ROOT/'diagnostics')]
    import evaluation as ev
    import gurobi_model as gm
    from diagnostic_audit import simulate
    data=gm.load_and_audit_inputs(ROOT/'data',ev.STORES,ev.PRODUCTS,ev.DATES)
    assert data['forecast_method_max_difference']<1e-9
    a=pd.read_csv(ROOT/'data/eval_recovered_demand_609.csv')
    b=pd.read_csv(ROOT/'data/eval_recovered_demand_plus25_609.csv')
    keys=['store_id','product_id','dt']
    assert len(a)==len(b)==609 and not a.duplicated(keys).any() and not b.duplicated(keys).any()
    merged=a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
    assert np.max(np.abs(merged.demand_b-(merged.sale_amount_a+1.25*(merged.demand_a-merged.sale_amount_a))))<1e-9
    paths=pd.read_csv(ROOT/'data/mc_paths.csv')
    assert paths.shape==(2000,610) and sorted(paths.path_id)==list(range(1,2001))
    assert np.isfinite(paths.to_numpy()).all() and (paths.iloc[:,1:].to_numpy()>=0).all()
    # Independent mass-balance example: seven daily requests of 10 units, zero demand,
    # capacity 6. Accept 6 on days 1,3,5,7; reject the remaining requests.
    q=np.zeros((3,29,7));q[0,0,:]=10
    m,_=simulate(q,np.ones((3,29)),np.zeros((1,3,29,7)),np.array([6.,6.,6.]),True)
    for k,v in [('accepted',24),('rejected',46),('expired',18),('terminal',6),('cap_days_over',0)]:
        assert abs(float(m[k].iloc[0])-v)<1e-9,(k,m[k].iloc[0],v)
    archive=pd.read_csv(ROOT/'evaluation/results_mc/plans_all.csv')
    for label,ref in [('C_opt_zB','B-rec'),('E_opt_zM','M-rec')]:
        saved=np.load(ROOT/'diagnostics/fixed_solves'/(label+'.npz'))
        q,z=saved['q'],saved['z']
        scenarios={w:ev.to_array(g,'demand') for w,g in data['scenarios'].groupby('scenario')}
        ev.check_feasible(q,z,scenarios)
        sel=archive[archive.policy==ref].groupby(['store_id','product_id']).selected.first()
        target=sel.reindex(pd.MultiIndex.from_product([ev.STORES,ev.PRODUCTS])).to_numpy().reshape(3,29)
        assert np.array_equal(z,target)
        obj=sum(data['pi'][w]*ev.metrics(q,z,d)['loss'] for w,d in scenarios.items())
        record=json.loads((ROOT/'diagnostics/fixed_solves'/(label+'.json')).read_text())
        assert abs(obj-record['objective'])<1e-7
    import value_optimization as vo
    weights_frame=pd.read_csv(ROOT/'data/product_value_weights.csv')
    totals=ev.ranking_totals(pd.read_csv(ROOT/'data/recovered_demand.csv'),'demand')
    fc=ev.to_array(pd.read_csv(ROOT/'data/point_forecast_609.csv'),'fc')
    capacity=np.array([ev.BASE['C'][s] for s in ev.STORES])
    cases=[c for c in sorted(weights_frame.case.unique()) if c!='uniform']
    assert len(cases)==6
    for case in cases:
        folder=ROOT/'diagnostics/value_optimization/cases'/case
        plan=np.load(folder/'plans.npz')
        eta=weights_frame[weights_frame.case==case].set_index('product_id').weight.reindex(ev.PRODUCTS).to_numpy(float)
        assert np.allclose(plan['weights'],eta,rtol=0,atol=1e-12)
        zb=np.zeros((3,29))
        for i in range(3):
            rank=sorted(range(29),key=lambda j:(-eta[j]*totals[i,j],ev.PRODUCTS[j]))
            zb[i,rank[:20]]=1
        assert np.array_equal(zb,plan['z_baseline'])
        qb=vo.baseline_with_z(ev,zb,fc,scenarios)
        assert np.allclose(qb,plan['q_baseline'],rtol=0,atol=1e-9)
        for q,z in [(qb,zb),(plan['q_milp'],plan['z_milp'])]:ev.check_feasible(q,z,scenarios)
        obj=sum(data['pi'][w]*vo.score(plan['q_milp'],plan['z_milp'],d[None,...],capacity,eta,False).value_loss.iloc[0] for w,d in scenarios.items())
        base_obj=sum(data['pi'][w]*vo.score(qb,zb,d[None,...],capacity,eta,False).value_loss.iloc[0] for w,d in scenarios.items())
        record=json.loads((folder/'solver.json').read_text())
        assert abs(obj-record['objective'])<1e-6
        assert obj<=base_obj+1e-5
    result=dict(immutable_files_verified=checked,forecast_rows=609,planning_scenario_rows=1827,
                mc_paths=2000,scoring_paths=1990,receiving_mass_balance_test='PASS',
                input_schema_checks='PASS',fixed_solves_feasibility_and_objective='PASS',value_optimization_cases_verified=6)
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':main()

"""Value-aware MILP versus value-aware ranking baseline, with six predefined cases.

Default: replay saved plans without a solve. --solve defaults to a separate folder;
use --out explicitly to create the reported snapshot. No evaluation data enter
selection, warm starts, forecasts, weights or solver settings.
"""
from pathlib import Path
import argparse
import json
import sys
import os
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'evaluation/code'),str(ROOT/'diagnostics')]
import evaluation as ev
import mc_evaluation as mc
from diagnostic_audit import baseline_with_z, simulate


def score(q,z,X,cap,weights,reject):
    metrics,U=simulate(q,z,X,cap,reject)
    vu=(U*weights[None,None,:,None]).sum(axis=(1,2,3))
    vd=(X*weights[None,None,:,None]).sum(axis=(1,2,3))
    metrics['value_demand']=vd
    metrics['value_unmet']=vu
    metrics['value_fill']=1-vu/vd
    metrics['value_loss']=metrics.loss+5*(vu-metrics.unmet)
    metrics['value_loss_reject_1']=metrics.value_loss+metrics.rejected
    return metrics


def solve_value(data,settings,weights,baseline,alternative,seconds,folder):
    import gurobipy as gp
    import gurobi_model as gm
    par=gm.parameters(data,settings)
    scenarios={w:ev.to_array(g,'demand') for w,g in data['scenarios'].groupby('scenario')}
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag',0);env.start()
        m,v=gm.build_model(data,par,env)
        try:
            extra=gp.quicksum(par['pi'][w]*settings['alpha']*(weights[j]-1)*v['U'][s,p,t,w]
                             for i,s in enumerate(ev.STORES) for j,p in enumerate(ev.PRODUCTS)
                             for t in ev.T for w in ev.OMEGA)
            m.setObjective(m.getObjective()+extra,gp.GRB.MINIMIZE)
            m.NumStart=2;m.update()
            for number,(q0,z0) in enumerate([baseline,alternative]):
                ev.check_feasible(q0,z0,scenarios)
                m.Params.StartNumber=number
                for i,s in enumerate(ev.STORES):
                    for j,p in enumerate(ev.PRODUCTS):
                        v['z'][s,p].Start=float(z0[i,j])
                        for t in ev.T:v['q'][s,p,t].Start=float(q0[i,j,t-1])
                for w,d in scenarios.items():
                    flow=ev.simulate(q0,d)
                    for i,s in enumerate(ev.STORES):
                        for j,p in enumerate(ev.PRODUCTS):
                            for t in ev.T:
                                k=(s,p,t,w)
                                for name in gm.STATES:v[name][k].Start=float(flow[name][i,j,t-1])
                                v['bA'][k].Start=float(flow['V'][i,j,t-1]>d[i,j,t-1])
                                v['bO'][k].Start=float(flow['O'][i,j,t-1]>d[i,j,t-1])
            m.Params.TimeLimit=seconds;m.Params.MIPGap=.001;m.Params.Seed=21;m.Params.Threads=4
            m.Params.OutputFlag=1;m.Params.LogToConsole=0;m.Params.LogFile=str(folder/'gurobi.log')
            m.optimize()
            if not m.SolCount:raise RuntimeError('No feasible incumbent')
            q=np.maximum(np.array([[[v['q'][s,p,t].X for t in ev.T] for p in ev.PRODUCTS] for s in ev.STORES]),0)
            z=np.array([[round(v['z'][s,p].X) for p in ev.PRODUCTS] for s in ev.STORES])
            ev.check_feasible(q,z,scenarios)
            cap=np.array([ev.BASE['C'][s] for s in ev.STORES])
            objective=sum(par['pi'][w]*score(q,z,d[None,...],cap,weights,False).value_loss.iloc[0] for w,d in scenarios.items())
            error=abs(objective-float(m.ObjVal))
            if error>1e-6:raise ValueError('Weighted objective reconciliation failed')
            if max(float(m.ConstrVio),float(m.BoundVio),float(m.IntVio))>1e-5:
                raise ValueError('Model constraint audit failed')
            info=dict(status=int(m.Status),objective=float(m.ObjVal),bound=float(m.ObjBound),gap=float(m.MIPGap),
                      runtime=float(m.Runtime),time_limit=seconds,seed=21,threads=4,requested_gap=.001,
                      objective_reconciliation_error=error,max_constraint_violation=float(m.ConstrVio),
                      baseline_warm_start=True,alternative_start='archived original Gurobi plan',
                      unit='relative value-weighted loss points; not currency')
            (folder/'solver.json').write_text(json.dumps(info,indent=2)+'\n')
            return q,z,info
        finally:m.dispose()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--solve',action='store_true')
    ap.add_argument('--time-limit',type=float,default=60)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    out=args.out.resolve() if args.out else ROOT/'diagnostics'/('value_optimization_new' if args.solve else 'value_optimization')
    out.mkdir(parents=True,exist_ok=True);(out/'cases').mkdir(exist_ok=True);(out/'tables').mkdir(exist_ok=True)
    weights_df=pd.read_csv(ROOT/'data/product_value_weights.csv')
    cases={}
    for name,g in weights_df.groupby('case',sort=True):
        if name=='uniform':continue
        w=g.set_index('product_id').weight.reindex(ev.PRODUCTS).to_numpy(float)
        if not np.isfinite(w).all() or (w<=0).any() or not np.isclose(w.mean(),1):raise ValueError('Invalid weights')
        cases[name]=w
    if len(cases)!=6:raise ValueError('Expected all six predefined non-uniform value cases')
    history=pd.read_csv(ROOT/'data/recovered_demand.csv')
    fc=ev.to_array(pd.read_csv(ROOT/'data/point_forecast_609.csv'),'fc')
    sc=pd.read_csv(ROOT/'data/scenarios_1827.csv')
    scenarios={w:ev.to_array(sc[sc.scenario==w],'demand') for w in ev.OMEGA}
    pi=sc.groupby('scenario').weight.first().to_dict()
    totals=ev.ranking_totals(history,'demand')
    cap=np.array([ev.BASE['C'][s] for s in ev.STORES])
    design=dict(cases=list(cases),choice='all six predefined rotating-group cases; no outcome filtering',
                objective='alpha*v_p*unmet + beta*expired + h*carryover + tau*terminal',
                unchanged_penalties=dict(alpha=5,beta=1,h=.2,tau=.5),
                baseline='top 20 by value times May29-Jun25 recovered demand; same forecast, proportional supply scaling and planning-capacity repair',
                data_cutoff='2024-06-25',evaluation_used_for_plan_construction=False,
                unit='hypothetical relative values, not observed prices or monetary profit')
    (out/'experiment_design.json').write_text(json.dumps(design,indent=2)+'\n')
    # Generate every plan before loading any holdout or MC demand.
    plans={}
    for case,w in cases.items():
        folder=out/'cases'/case;folder.mkdir(exist_ok=True)
        zB=np.zeros((3,29))
        for i in range(3):
            rank=sorted(range(29),key=lambda j:(-w[j]*totals[i,j],ev.PRODUCTS[j]))
            zB[i,rank[:20]]=1
        qB=baseline_with_z(ev,zB,fc,scenarios)
        if args.solve:
            import gurobi_model as gm
            import sensitivity_analysis as sa
            data=gm.load_and_audit_inputs(ROOT/'data',ev.STORES,ev.PRODUCTS,ev.DATES)
            qG,zG=ev.plan_from_repo(ROOT/'results/base_case')
            print('Solving value case',case,flush=True)
            qM,zM,info=solve_value(data,sa.BASE_SETTINGS,w,(qB,zB),(qG,zG),args.time_limit,folder)
            np.savez(folder/'plans.npz',q_baseline=qB,z_baseline=zB,q_milp=qM,z_milp=zM,weights=w)
            print(case,info,flush=True)
        elif not (folder/'plans.npz').exists():
            raise FileNotFoundError('Missing saved value plans; run --solve with --out first')
        saved=np.load(folder/'plans.npz')
        assert np.allclose(saved['q_baseline'],qB,atol=1e-9,rtol=0) and np.array_equal(saved['z_baseline'],zB)
        assert np.allclose(saved['weights'],w,atol=1e-12,rtol=0)
        qM,zM=saved['q_milp'],saved['z_milp'];ev.check_feasible(qM,zM,scenarios)
        info=json.loads((folder/'solver.json').read_text())
        obj=sum(pi[k]*score(qM,zM,d[None,...],cap,w,False).value_loss.iloc[0] for k,d in scenarios.items())
        assert abs(obj-info['objective'])<1e-6
        plans[case]=(w,{'baseline':(qB,zB),'MILP':(qM,zM)})
    ids,X=mc.load_paths(ROOT/'data/mc_paths.csv');keep=~np.isin(ids,np.arange(1,11));ids=ids[keep];X=X[keep]
    datasets={'planning':np.stack([scenarios[w] for w in ev.OMEGA]),'MC':X}
    for name,file in [('holdout','eval_recovered_demand_609.csv'),('holdout_plus25','eval_recovered_demand_plus25_609.csv')]:
        datasets[name]=ev.to_array(pd.read_csv(ROOT/'data'/file),'demand')[None,...]
    summaries=[];paired=[];path_records=[];decisions=[]
    for case,(w,policies) in plans.items():
        for dataset,XX in datasets.items():
            avg_weights=np.array([pi[k] for k in ev.OMEGA]) if dataset=='planning' else np.ones(len(XX))/len(XX)
            for reject in [False,True]:
                regime='reject_new_arrivals' if reject else 'overflow_permitted'
                frames={}
                for policy,(q,z) in policies.items():
                    a=score(q,z,XX,cap,w,reject);frames[policy]=a
                    numeric={c:float(np.dot(avg_weights,a[c])) for c in a.columns}
                    numeric['mean_path_fill_rate']=numeric['fill_rate']
                    numeric['mean_path_value_fill']=numeric['value_fill']
                    if dataset=='planning':
                        numeric['fill_rate']=1-numeric['unmet']/numeric['demand']
                        numeric['value_fill']=1-numeric['value_unmet']/numeric['value_demand']
                    summaries.append(dict(case=case,dataset=dataset,regime=regime,policy=policy,**numeric))
                    if dataset=='MC':
                        a=a.copy();a.insert(0,'path_id',ids);a.insert(0,'policy',policy);a.insert(0,'regime',regime);a.insert(0,'case',case);path_records.append(a)
                delta=frames['MILP'].value_loss-frames['baseline'].value_loss
                mean=float(np.dot(avg_weights,delta));se=float(delta.std(ddof=1)/np.sqrt(len(delta))) if dataset=='MC' else np.nan
                diff1=frames['MILP'].value_loss_reject_1-frames['baseline'].value_loss_reject_1
                paired.append(dict(case=case,dataset=dataset,regime=regime,mean_diff=mean,ci_low=mean-1.96*se,ci_high=mean+1.96*se,
                                   pct_of_baseline=100*mean/float(np.dot(avg_weights,frames['baseline'].value_loss)),
                                   mean_diff_reject_1=float(np.dot(avg_weights,diff1)),
                                   share_paths_milp_better=float((delta<0).mean())))
        for policy,(q,z) in policies.items():
            for i,s in enumerate(ev.STORES):
                for j,p in enumerate(ev.PRODUCTS):
                    decisions.append(dict(case=case,policy=policy,store_id=s,product_id=p,weight=w[j],selected=int(z[i,j]),delivery=q[i,j].sum()))
    pd.DataFrame(summaries).to_csv(out/'tables/performance_summary.csv',index=False)
    pd.DataFrame(paired).to_csv(out/'tables/paired_differences.csv',index=False)
    pd.DataFrame(decisions).to_csv(out/'tables/product_decisions.csv',index=False)
    pd.concat(path_records,ignore_index=True).to_csv(out/'tables/mc_pathwise.csv.gz',index=False)
    solver=pd.DataFrame([dict(case=c,**json.loads((out/'cases'/c/'solver.json').read_text())) for c in cases])
    solver.to_csv(out/'tables/solver_summary.csv',index=False)
    make_figure(pd.DataFrame(paired),out)
    print(pd.DataFrame(paired).query('dataset=="MC"').round(4).to_string(index=False),flush=True)


def make_figure(paired,out):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.1),layout='constrained')
    cases=sorted(paired.case.unique());x=np.arange(len(cases));width=.36
    for j,(regime,label,color) in enumerate([('overflow_permitted','Original evaluation','#234B73'),('reject_new_arrivals','Common arrival rejection','#D47A34')]):
        a=paired[(paired.dataset=='MC')&(paired.regime==regime)].set_index('case').loc[cases]
        ax.bar(x+(j-.5)*width,a.pct_of_baseline,width=width,label=label,color=color)
    ax.axhline(0,color='grey',lw=.8)
    ax.set(xticks=x,xticklabels=[c.replace('hypothetical_group','G').replace('_ratio',' / ') for c in cases],
           ylabel='Value-loss change (%)\nvs. value-aware baseline',title='All six predefined value-aware optimization cases')
    ax.set_ylim(float(paired[paired.dataset=='MC'].pct_of_baseline.min())-1, float(paired[paired.dataset=='MC'].pct_of_baseline.max())+1.8)
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='upper right')
    fig.savefig(out/'value_optimization.pdf');fig.savefig(out/'value_optimization.png',dpi=200);plt.close(fig)


if __name__=='__main__':main()

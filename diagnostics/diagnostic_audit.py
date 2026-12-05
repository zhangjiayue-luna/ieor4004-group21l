"""Controlled M6 diagnostics; preserve all M5 inputs and archived results.

Usage: python diagnostic_audit.py --repo ../M5_GitHub_Upload --solve-fixed --time-limit 180
Existing test paths are used for diagnosis, never to construct or tune the plans.
"""
from pathlib import Path
import argparse
import json
import sys
import os
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.matplotlib'))


def simulate(q, z, X, capacities, reject=False):
    """All policies share FIFO, two-day life and the same receiving rule.

    Reject only today's new deliveries, proportionally across products. Regional
    supply is consumed by planned dispatch, including subsequently rejected stock.
    Base loss excludes rejection; optional rejection charges are reported separately.
    """
    n = len(X)
    old = np.zeros_like(X[..., 0])
    U = np.zeros_like(X)
    W = np.zeros_like(X)
    L = np.zeros_like(X)
    rejected = np.zeros_like(X)
    accepted = np.zeros_like(X)
    overflow = np.zeros((n, 3, 7))
    for t in range(7):
        request = np.broadcast_to(q[..., t], old.shape)
        if reject:
            room = np.maximum(capacities[None, :] - old.sum(axis=2), 0)
            total = request.sum(axis=2)
            scale = np.minimum(1, room / np.maximum(total, 1e-30))
            new = request * scale[..., None]
        else:
            new = request
        available = old + new
        overflow[..., t] = np.maximum(available.sum(axis=2) - capacities, 0)
        sold_old = np.minimum(old, X[..., t])
        sold = np.minimum(available, X[..., t])
        left = np.maximum(new - (sold - sold_old), 0)
        U[..., t] = X[..., t] - sold
        W[..., t] = old - sold_old
        L[..., t] = left
        rejected[..., t] = request - new
        accepted[..., t] = new
        old = left
    if reject:
        assert overflow.max() < 1e-7
    demand = X.sum(axis=(1, 2, 3))
    unmet = U.sum(axis=(1, 2, 3))
    waste = W.sum(axis=(1, 2, 3))
    carry = L[..., :-1].sum(axis=(1, 2, 3))
    terminal = L[..., -1].sum(axis=(1, 2))
    rej = rejected.sum(axis=(1, 2, 3))
    df = pd.DataFrame(dict(demand=demand, unmet=unmet, expired=waste,
        carryover=carry, terminal=terminal, fill_rate=1-np.divide(unmet,demand,out=np.full_like(unmet,np.nan),where=demand>0),
        loss=5*unmet+waste+.2*carry+.5*terminal,
        rejected=rej, accepted=accepted.sum(axis=(1, 2, 3)),
        cap_days_over=(overflow>1e-6).sum(axis=(1, 2)),
        max_overflow=overflow.max(axis=(1, 2)),
        unmet_unselected=(X*(1-z)[None, :, :, None]).sum(axis=(1, 2, 3))))
    df['loss_reject_cost_1'] = df.loss + rej
    df['loss_reject_cost_2'] = df.loss + 2*rej
    return df, U


def baseline_with_z(ev, z, forecast, scenarios):
    q = forecast*z[..., None]
    q *= np.minimum(1, ev.BASE['R']/np.maximum(q.sum(axis=(0, 1)), 1e-30))
    for t in range(7):
        for i, s in enumerate(ev.STORES):
            total = q[i, :, t].sum()
            if total == 0:
                continue
            old = max(ev.simulate(q[..., :t+1], d[..., :t+1])['O'][i, :, t].sum()
                      for d in scenarios.values())
            q[i, :, t] *= max(0, min(1, (ev.BASE['C'][s]-old)/total))
    ev.check_feasible(q, z, scenarios)
    return q


def fixed_solve(repo, ev, data, settings, z, q0, out, seconds):
    import gurobipy as gp
    import gurobi_model as gm
    par = gm.parameters(data, settings)
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        m, v = gm.build_model(data, par, env)
        try:
            for i, s in enumerate(ev.STORES):
                for j, p in enumerate(ev.PRODUCTS):
                    v['z'][s, p].LB = v['z'][s, p].UB = int(z[i, j])
                    v['z'][s, p].Start = int(z[i, j])
            for k in v['q']:
                i,j,t = ev.STORES.index(k[0]), ev.PRODUCTS.index(k[1]), k[2]-1
                v['q'][k].Start = float(q0[i,j,t])
            for w, d in data['scenarios'].groupby('scenario'):
                arr=ev.to_array(d, 'demand')
                sim=ev.simulate(q0,arr)
                for i,s in enumerate(ev.STORES):
                    for j,p in enumerate(ev.PRODUCTS):
                        for t in range(7):
                            k=(s,p,t+1,w)
                            for name in gm.STATES:
                                v[name][k].Start=float(sim[name][i,j,t])
                            v['bA'][k].Start=float(sim['V'][i,j,t]>arr[i,j,t])
                            v['bO'][k].Start=float(sim['O'][i,j,t]>arr[i,j,t])
            m.Params.TimeLimit=seconds
            m.Params.MIPGap=.001
            m.Params.Seed=21
            m.Params.Threads=4
            m.Params.OutputFlag=1
            m.Params.LogToConsole=0
            m.Params.LogFile=str(out.with_suffix('.log'))
            m.optimize()
            if not m.SolCount:
                raise RuntimeError('No incumbent in fixed-assortment solve')
            q=np.array([[[v['q'][s,p,t].X for t in ev.T] for p in ev.PRODUCTS] for s in ev.STORES])
            ev.check_feasible(q,z,{w:ev.to_array(d,'demand') for w,d in data['scenarios'].groupby('scenario')})
            info=dict(status=int(m.Status),objective=float(m.ObjVal),bound=float(m.ObjBound),
                      gap=float(m.MIPGap),runtime=float(m.Runtime),assortment_fixed=True,
                      seed=21,threads=4,time_limit=seconds)
            np.savez(out.with_suffix('.npz'),q=q,z=z)
            out.with_suffix('.json').write_text(json.dumps(info,indent=2))
            return q,info
        finally:
            m.dispose()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=HERE.parent if (HERE.parent/'data').exists() else HERE.parent/'M5_GitHub_Upload')
    ap.add_argument('--out',type=Path,default=None,help='Output folder; new solves default to a separate new_fixed_experiment folder')
    ap.add_argument('--solve-fixed',action='store_true')
    ap.add_argument('--time-limit',type=float,default=180)
    args=ap.parse_args();repo=args.repo.resolve()
    sys.path[:0]=[str(repo/'evaluation/code'),str(repo)]
    import evaluation as ev
    import mc_evaluation as mc
    work=args.out.resolve() if args.out else (HERE/'new_fixed_experiment' if args.solve_fixed else HERE)
    work.mkdir(parents=True,exist_ok=True)
    tables=work/'tables';tables.mkdir(exist_ok=True)
    fixed=work/'fixed_solves';fixed.mkdir(exist_ok=True)
    plans_df=pd.read_csv(repo/'evaluation/results_mc/plans_all.csv')
    plans={}
    for label,policy in [('A_rule_zB','B-rec'),('D_archived_MILP','M-rec'),('G_archived_Gurobi','M-rec-Gurobi')]:
        sub=plans_df[plans_df.policy==policy]
        q=ev.to_array(sub,'delivery')
        z=(sub.groupby(['store_id','product_id']).selected.first()
           .reindex(pd.MultiIndex.from_product([ev.STORES,ev.PRODUCTS])).to_numpy().reshape(3,29))
        plans[label]=(q,z)
    sc=pd.read_csv(repo/'data/scenarios_1827.csv')
    scenarios={w:ev.to_array(sc[sc.scenario==w],'demand') for w in ev.OMEGA}
    pi=sc.groupby('scenario').weight.first().to_dict()
    forecast=ev.to_array(pd.read_csv(repo/'data/point_forecast_609.csv'),'fc')
    qb,zb=plans['A_rule_zB'];qm,zm=plans['D_archived_MILP']
    plans['B_rule_zM']=(baseline_with_z(ev,zm,forecast,scenarios),zm)
    # Match planned dispatch volume without using evaluation demand.
    plans['F_MILP_equal_volume']=(qm*(qb.sum()/qm.sum()),zm)
    if args.solve_fixed:
        import gurobi_model as gm
        import sensitivity_analysis as sa
        data=gm.load_and_audit_inputs(repo/'data',ev.STORES,ev.PRODUCTS,ev.DATES)
        for label,z,q0 in [('C_opt_zB',zb,qb),('E_opt_zM',zm,qm)]:
            print('Solving',label,flush=True)
            q,info=fixed_solve(repo,ev,data,sa.BASE_SETTINGS,z,q0,fixed/label,args.time_limit)
            print(label,info,flush=True)
    for label in ['C_opt_zB','E_opt_zM']:
        f=fixed/(label+'.npz')
        if f.exists():
            zq=np.load(f);plans[label]=(zq['q'],zq['z'])
    cap=np.array([ev.BASE['C'][s] for s in ev.STORES])
    ids,Xall=mc.load_paths(repo/'data/mc_paths.csv')
    mask=~np.isin(ids,np.arange(1,11));X=Xall[mask];ids=ids[mask]
    common=X.sum(axis=(1,2,3))[:,None,None,None]/forecast.sum()*forecast
    datasets={'MC_full':X,'MC_same_total_common_shape':common}
    for name,file in [('holdout','eval_recovered_demand_609.csv'),('holdout_plus25','eval_recovered_demand_plus25_609.csv')]:
        datasets[name]=ev.to_array(pd.read_csv(repo/'data'/file),'demand')[None,...]
    datasets['planning']=np.stack([scenarios[w] for w in ev.OMEGA])
    allrows=[];means=[];value_rows=[];product_rows=[]
    rng=np.random.default_rng(21);permutation=rng.permutation(29)
    assignments={'uniform':np.ones(29)}
    for g,group in enumerate(np.array_split(permutation,3),1):
        for ratio in [2,5]:
            w=np.ones(29);w[group]=ratio;w/=w.mean()
            assignments[f'hypothetical_group{g}_ratio{ratio}']=w
    value_file=repo/'data/product_value_weights.csv'
    if value_file.exists():
        vv_in=pd.read_csv(value_file)
        assignments={}
        for case,g in vv_in.groupby('case',sort=False):
            w=g.set_index('product_id').weight.reindex(ev.PRODUCTS).to_numpy(float)
            if len(g)!=29 or g.product_id.duplicated().any() or not np.isfinite(w).all() or (w<=0).any() or not np.isclose(w.mean(),1):
                raise ValueError('Invalid hypothetical value-weight vector')
            assignments[case]=w
    pd.DataFrame([dict(case=c,product_id=p,weight=float(w[j])) for c,w in assignments.items()
                  for j,p in enumerate(ev.PRODUCTS)]).to_csv(tables/'hypothetical_value_weights.csv',index=False)
    for name,XX in datasets.items():
        for policy,(q,z) in plans.items():
            for reject in [False,True]:
                regime='reject_new_arrivals' if reject else 'overflow_permitted'
                df,U=simulate(q,z,XX,cap,reject)
                df.insert(0,'path_id',ids if name.startswith('MC') else np.arange(len(XX)))
                df.insert(0,'policy',policy);df.insert(0,'regime',regime);df.insert(0,'dataset',name)
                allrows.append(df)
                numeric=df.select_dtypes('number').drop(columns='path_id')
                weights=np.array([pi[w] for w in ev.OMEGA]) if name=='planning' else np.ones(len(XX))/len(XX)
                row=dict(dataset=name,regime=regime,policy=policy,**{c:float(np.dot(weights,numeric[c])) for c in numeric})
                row['mean_path_fill_rate']=row['fill_rate']
                if name=='planning':
                    row['fill_rate']=1-row['unmet']/row['demand']
                row['loss_sd']=float(df.loss.std(ddof=1)) if len(df)>1 and name.startswith('MC') else np.nan
                means.append(row)
                if name=='MC_full':
                    for case,w in assignments.items():
                        vu=(U*w[None,None,:,None]).sum(axis=(1,2,3))
                        vd=(XX*w[None,None,:,None]).sum(axis=(1,2,3))
                        value_rows.extend(dict(regime=regime,policy=policy,case=case,path_id=int(ids[k]),
                                               value_unmet=float(vu[k]),value_fill=float(1-vu[k]/vd[k])) for k in range(len(ids)))
                    for i,s in enumerate(ev.STORES):
                        for j,p in enumerate(ev.PRODUCTS):
                            product_rows.append(dict(policy=policy,regime=regime,store_id=s,product_id=p,
                                selected=int(z[i,j]),delivery=float(q[i,j].sum()),
                                mean_unmet=float(U[:,i,j].sum(axis=1).mean()),
                                mean_demand=float(XX[:,i,j].sum(axis=1).mean())))
    full=pd.concat(allrows,ignore_index=True);full.to_csv(tables/'pathwise_diagnostics.csv.gz',index=False)
    pd.DataFrame(means).to_csv(tables/'performance_summary.csv',index=False)
    pd.DataFrame(product_rows).to_csv(tables/'product_diagnostics.csv',index=False)
    vv=pd.DataFrame(value_rows)
    vv.groupby(['regime','case','policy'])[['value_unmet','value_fill']].mean().to_csv(tables/'value_summary.csv')
    value_pairs=[]
    for (regime,case),g in vv.groupby(['regime','case']):
        wide=g.pivot(index='path_id',columns='policy',values='value_unmet')
        diff=wide['D_archived_MILP']-wide['A_rule_zB']
        mean=float(diff.mean());se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
        value_pairs.append(dict(regime=regime,case=case,mean_diff=mean,ci_low=mean-1.96*se,ci_high=mean+1.96*se))
    pd.DataFrame(value_pairs).to_csv(tables/'value_paired_differences.csv',index=False)
    differences=[]
    pairs=[('D_archived_MILP','A_rule_zB'),('B_rule_zM','A_rule_zB'),('C_opt_zB','A_rule_zB'),
           ('E_opt_zM','B_rule_zM'),('E_opt_zM','C_opt_zB'),('F_MILP_equal_volume','D_archived_MILP')]
    for (dataset,regime),g in full.groupby(['dataset','regime']):
        wide=g.pivot(index='path_id',columns='policy',values='loss')
        for a,b in pairs:
            if a not in wide or b not in wide:continue
            diff=wide[a]-wide[b]
            mean=float(diff.mean()) if dataset!='planning' else float(np.dot([pi[w] for w in ev.OMEGA],diff))
            se=float(diff.std(ddof=1)/np.sqrt(len(diff))) if dataset.startswith('MC') else np.nan
            differences.append(dict(dataset=dataset,regime=regime,comparison=a+' minus '+b,mean_diff=mean,
                                    ci_low=mean-1.96*se,ci_high=mean+1.96*se))
    pd.DataFrame(differences).to_csv(tables/'paired_differences.csv',index=False)
    summary=pd.DataFrame(means)
    old=pd.read_csv(repo/'evaluation/results_mc/mc_summary.csv').set_index('policy')
    for label,key in [('A_rule_zB','B-rec'),('D_archived_MILP','M-rec'),('G_archived_Gurobi','M-rec-Gurobi')]:
        row=summary.query('dataset=="MC_full" and regime=="overflow_permitted" and policy==@label').iloc[0]
        assert abs(row.loss-old.loc[key,'loss'])<1e-7
    original=summary.query('dataset=="MC_full" and regime=="overflow_permitted"').set_index('policy')
    delta=original.select_dtypes('number').loc['D_archived_MILP']-original.select_dtypes('number').loc['A_rule_zB']
    decomp=pd.DataFrame({'component':['Shortage','Expiration','Carryover','Terminal'],
                        'loss_difference':[5*delta.unmet,delta.expired,.2*delta.carryover,.5*delta.terminal]})
    decomp.to_csv(tables/'loss_decomposition.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs=work/'figures';figs.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    start=original.loc['A_rule_zB','loss'];end=original.loc['D_archived_MILP','loss']
    heights=[start,*decomp.loss_difference,end];bottom=[0,start,*list(start+np.cumsum(decomp.loss_difference.to_numpy())[:-1]),0]
    ax.bar(range(6),heights,bottom=bottom,color=['#234B73']+['#D47A34']*4+['#138578'])
    for i,(h,b) in enumerate(zip(heights,bottom)):ax.text(i,h+b+4,f'{h:+.2f}' if i in range(1,5) else f'{h:.2f}',ha='center',fontsize=9)
    ax.set(xticks=range(6),xticklabels=['Baseline',*decomp.component,'MILP'],ylabel='Relative loss points',
           title='Where does the +11.36 MC loss difference arise?',ylim=(0,end*1.09))
    fig.savefig(figs/'loss_waterfall.pdf');fig.savefig(figs/'loss_waterfall.png',dpi=180);plt.close(fig)
    print(summary.query('dataset=="MC_full"')[['regime','policy','loss','fill_rate','expired','rejected','loss_reject_cost_1']].round(4).to_string(index=False))
    print('Archived MC scores independently reproduced; outputs:',tables,flush=True)


if __name__=='__main__':main()

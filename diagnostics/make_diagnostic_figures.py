"""Visualize the controlled diagnostics saved by diagnostic_audit.py."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    t=ROOT/'tables';out=ROOT/'figures';out.mkdir(exist_ok=True)
    d=pd.read_csv(t/'loss_decomposition.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
    vals=d.loss_difference.to_numpy();starts=np.r_[0,np.cumsum(vals)[:-1]]
    ax.bar(range(4),vals,bottom=starts,color=['#D47A34']*4)
    ax.bar(4,vals.sum(),color='#234B73')
    for i,(v,b) in enumerate(zip([*vals,vals.sum()],[*starts,0])):
        ax.text(i,v+b+.18,f'+{v:.2f}',ha='center')
    ax.set(xticks=range(5),xticklabels=[*d.component,'Total gap'],ylabel='Additional relative loss points',
           title='Why is archived MILP loss higher than baseline on MC paths?',ylim=(0,13))
    fig.savefig(out/'01_incremental_loss_waterfall.pdf');fig.savefig(out/'01_incremental_loss_waterfall.png',dpi=180);plt.close(fig)
    s=pd.read_csv(t/'performance_summary.csv')
    p=pd.read_csv(t/'paired_differences.csv')
    fig,ax=plt.subplots(figsize=(7.6,3.4),layout='constrained')
    names=['MC_same_total_common_shape','MC_full'];labels=['Same total; common demand shape','Same total; full MC heterogeneity']
    for i,name in enumerate(names):
        ref=s.query('dataset==@name and regime=="overflow_permitted" and policy=="A_rule_zB"').loss.iloc[0]
        r=p.query('dataset==@name and regime=="overflow_permitted" and comparison=="D_archived_MILP minus A_rule_zB"').iloc[0]
        mean=100*r.mean_diff/ref;err=100*(r.ci_high-r.mean_diff)/ref
        ax.bar(i,mean,color='#138578' if mean<0 else '#D47A34')
        ax.errorbar(i,mean,yerr=err,color='black',capsize=5)
        ax.text(i,mean+(.18 if mean>=0 else -.18),f'{mean:+.2f}%',ha='center',va='bottom' if mean>=0 else 'top')
    ax.axhline(0,color='grey',lw=.8)
    ax.set(xticks=range(2),xticklabels=labels,ylabel='MILP loss change vs. baseline (%)',
           title='Demand mix changes the policy ranking; weekly totals are matched',ylim=(-3.5,1.7))
    fig.savefig(out/'02_matched_total_demand_structure.pdf');fig.savefig(out/'02_matched_total_demand_structure.png',dpi=180);plt.close(fig)
    ids=['A_rule_zB','B_rule_zM','C_opt_zB','E_opt_zM']
    if set(ids).issubset(set(s.policy)):
        fig,ax=plt.subplots(figsize=(8,3.7),layout='constrained')
        x=np.arange(4);width=.24
        for j,(dataset,label,color) in enumerate([('planning','Planning scenarios','#929CA5'),('holdout','Holdout week','#138578'),('MC_full','MC mean','#234B73')]):
            sub=s.query('dataset==@dataset and regime=="overflow_permitted"').set_index('policy')
            delta=100*(sub.loc[ids,'loss']/sub.loc['A_rule_zB','loss']-1)
            ax.bar(x+(j-1)*width,delta,width=width,label=label,color=color)
        ax.axhline(0,color='grey',lw=.8)
        ax.set(xticks=x,xticklabels=['Rule / baseline z','Rule / MILP z','Optimize / baseline z','Optimize / MILP z'],
               ylabel='Loss change vs. baseline within each evaluation (%)',title='Crossed assortment and delivery diagnostics')
        ax.legend(frameon=False,fontsize=9,ncol=3)
        fig.savefig(out/'03_assortment_delivery_cross.pdf');fig.savefig(out/'03_assortment_delivery_cross.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    labels=['Overflow permitted','Reject arrivals: no fee','Reject arrivals: fee = 1']
    for j,(pol,lab,col) in enumerate([('A_rule_zB','Baseline','#234B73'),('D_archived_MILP','Archived MILP','#D47A34')]):
        sub=s.query('dataset=="MC_full" and policy==@pol').set_index('regime')
        vals=[sub.loc['overflow_permitted','loss'],sub.loc['reject_new_arrivals','loss'],sub.loc['reject_new_arrivals','loss_reject_cost_1']]
        axes[0].bar(np.arange(3)+(j-.5)*.34,vals,width=.34,label=lab,color=col)
        axes[1].bar(np.arange(2)+(j-.5)*.34,[100*sub.loc['overflow_permitted','fill_rate'],100*sub.loc['reject_new_arrivals','fill_rate']],width=.34,color=col)
    axes[0].set(xticks=range(3),xticklabels=labels,ylabel='Mean relative loss points',title='Execution rules change the comparison')
    axes[0].tick_params(axis='x',labelsize=8)
    axes[0].legend(frameon=False)
    axes[1].set(xticks=range(2),xticklabels=['Overflow permitted','Reject excess arrivals'],ylabel='Mean fill rate (%)',title='Both policies face the same physical capacity')
    fig.savefig(out/'04_capacity_execution.pdf');fig.savefig(out/'04_capacity_execution.png',dpi=180);plt.close(fig)
    print('Saved four diagnostic figures in',out)

if __name__=='__main__':main()

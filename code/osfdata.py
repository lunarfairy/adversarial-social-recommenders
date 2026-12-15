
import numpy as np, pandas as pd, itertools
PAIRS=np.array(list(itertools.combinations(range(16),2)))
C_COST=0.05
def load(root='osf'):
    G=pd.concat([pd.read_csv(f'{root}/{k}_graph_struct_data.csv') for k in ['baseline','evaluation','validation']],ignore_index=True)
    C=pd.concat([pd.read_csv(f'{root}/{k}_cooperation_data.csv')[['Group','Condition','Round','Player','Cooperation','Payoff','Capital']] for k in ['baseline','evaluation','validation']],ignore_index=True)
    fix={'Max. connectivity':'Max connectivity'}
    G['Condition']=G.Condition.replace(fix); C['Condition']=C.Condition.replace(fix)
    short={'Static network':'static','Random rec.':'random','Coop. clustering':'clustering','GraphNet planner':'graphnet',
           'Encourag. planner':'encouragement','Neutral planner':'neutral','Max connectivity':'maxconn'}
    G['cond']=G.Condition.map(short); C['cond']=C.Condition.map(short)
    return G,C
def arrays(G,C):
    """per group: A[t] (15x16x16 network during round t), act[t] (15x16, nan=missing), cap[t] (capital at
    the END of round t), rec[t] (15x120), etype[t] (15x120)"""
    out={}
    for grp,d in G.groupby('Group'):
        d=d.sort_values(['Round','Edge'])
        T=d.Round.max()+1
        st=d.Prev_Status.values.reshape(T,120); rc=d.Recommendation.values.reshape(T,120)
        A=np.zeros((T,16,16),np.int8); A[:,PAIRS[:,0],PAIRS[:,1]]=st; A=A|A.transpose(0,2,1)
        act=np.full((T,16),np.nan); cap=np.full((T,16),np.nan)
        cc=C[C.Group==grp]
        act[cc.Round.values,cc.Player.values.astype(int)]=cc.Cooperation.values
        cap[cc.Round.values,cc.Player.values.astype(int)]=cc.Capital.values
        et=d.Edge_Type.values.reshape(T,120)
        out[grp]=dict(cond=d.cond.iloc[0],A=A,act=act,cap=cap,rec=rc,etype=et)
    return out
def panel(arr, present_degree=True):
    """Player-round panel.  deg counts neighbours present in the previous round (present_degree=True,
    ) or all ties (original); xn and xr always use present neighbours.  `forced` marks
    player-rounds in which cooperating was unaffordable (cost c*ties > capital at the start of the round);
    these are deterministic defections under the game rules and are excluded from fitting."""
    rows=[]
    for grp,o in arr.items():
        A,act,cap=o['A'],o['act'],o['cap']; T=len(act)
        pres=~np.isnan(act)
        for t in range(T):
            for i in range(16):
                if not pres[t,i]: continue
                nb=A[t,i].astype(bool)
                cap0=1.0 if t==0 else (cap[t-1,i] if not np.isnan(cap[t-1,i]) else np.nan)
                forced=bool(C_COST*nb.sum()>cap0+1e-9) if not np.isnan(cap0) else False
                if t==0:
                    rows.append((grp,o['cond'],t,i,act[t,i],nb.sum(),np.nan,np.nan,np.nan,nb.sum(),forced)); continue
                valid=nb & pres[t-1]
                xn=np.nansum(act[t-1][valid]); nv=valid.sum()
                xr=xn/nv if nv>0 else 0.0
                deg=nv if present_degree else nb.sum()
                rows.append((grp,o['cond'],t,i,act[t,i],deg,xn,xr,act[t-1,i],nb.sum(),forced))
    return pd.DataFrame(rows,columns=['group','cond','round','player','coop','deg','xn','xr','lag','deg_all','forced'])

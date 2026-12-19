"""Independent seeded validation experiments. No circular wraparound in Gaussian samples."""
import sys,os,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import motifdepth_estimation as me
from motifdepth_guarded import guarded_motifdepth
from stats_tools import wilson

def linear_iso(T,n,lags,rng):
    P=max(lags,default=0)
    return me.simulate_isotropic(T+2*P+1,n,lags,rng)[:T]

def make(cond,kind,rng):
    if cond=="zero_lag":
        T,n,P,K,S,B,mode=5000,3,0,0,(),100,"full"
        XA=rng.normal(size=(T,n))
        XB=rng.choice([-1.,1.],size=(T,n)) if kind=="alt" else rng.normal(size=(T,n))
        truth=2
    elif cond=="lag13":
        T,n,P,K,S,B,mode=10000,3,13,13,(13,),200,"full"
        XA=linear_iso(T,n,{13:.35},rng)
        XB=linear_iso(T,n,{13:.1 if kind=="alt" else .35},rng)
        truth=2
    else:
        T,n,P,K,S,B,mode=20000,12,3,3,(2,3),400,"projected"
        XA=linear_iso(T,n,{2:.24,3:.24},rng)
        XB=linear_iso(T,n,{2:-.24 if kind=="alt" else .24,3:.24},rng)
        truth=5
    EA,iu=me.edges_from_nodes(XA); EB,_=me.edges_from_nodes(XB)
    return EA,EB,iu,dict(P=P,K=K,support=S,block_size=B,order2=mode),truth

def main(reps=100):
    rows=[]
    for cond in ("zero_lag","lag13","depth5"):
        for kind in ("null","alt"):
            for r in range(reps):
                seed=int(hashlib.sha256(f"guarded-v2::{cond}::{kind}::{r}".encode()).hexdigest()[:12],16)
                EA,EB,iu,kw,truth=make(cond,kind,np.random.default_rng(seed))
                o=guarded_motifdepth(EA,EB,iu,**kw,seed=seed)
                rows.append(dict(condition=cond,kind=kind,rep=r,truth=truth if kind=="alt" else None,**o))
            print(cond,kind,sum(x["status"]=="distinguishable" for x in rows if x["condition"]==cond and x["kind"]==kind),"/",reps,flush=True)
    d=pd.DataFrame(rows)
    out=Path(__file__).resolve().parents[1]/"data"
    d.to_csv(out/"R_guarded_revision.csv",index=False)
    result=[]
    for (cond,kind),g in d.groupby(["condition","kind"]):
        hit=(g.status=="distinguishable").sum(); n=len(g)
        lo,hi=wilson(int(hit),n)
        cor=(g.Dhat==g.truth).sum() if kind=="alt" else 0
        lc,hc=wilson(int(cor),n)
        result.append(dict(condition=cond,kind=kind,n=n,detected=int(hit),rate=hit/n,lo=lo,hi=hi,correct=int(cor),correct_lo=lc,correct_hi=hc))
    pd.DataFrame(result).to_csv(out/"summary_guarded_revision.csv",index=False)
if __name__=="__main__": main(int(sys.argv[1]) if len(sys.argv)>1 else 100)

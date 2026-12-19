"""Independent-participant, segment-boundary-safe EEG group comparison protocol.

Input CSV: path,subject_id,recording_id,class (0 clean, positive artefact).
Each path must contain a unique .mat file variable 'data' (sample x channel or
channel x sample); participants must be independent of the discovery cohort.
Only paired participants with BOTH classes are included for each contrast.
This is a paired group-level hypothesis test, not a LOSO classifier.
No learned preprocessing is fitted on pooled participants. The sharp null
requires exchangeable condition assignments within participant after balancing
the number of segments; labels from an observational dataset need not satisfy it.
No claim of subject-level validation is made until real data and metadata exist.
"""
import argparse,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from motifdepth_guarded import projected_pairs,full_pairs
import motifdepth_estimation as me
import motifdepth_procedure as mp

def segment_features(path,K,support,standardise=True):
    x=np.asarray(loadmat(path)["data"],float)
    if x.ndim!=2: raise ValueError(f"Invalid data shape: {path}")
    if x.shape[0]<x.shape[1]: x=x.T
    if not np.isfinite(x).all() or len(x)<=K: raise ValueError(f"Invalid segment: {path}")
    x=x-x.mean(0)
    if standardise: x=x/np.maximum(x.std(0),1e-12)
    E,iu=me.edges_from_nodes(x); n=x.shape[1]
    f1=E.mean(0); f2=projected_pairs(E,iu,K)
    walks,trunc=mp.lattice_walks(support,2*max(support)-1,300) if len(support)>1 else ([],False)
    f3=[]; orders=[]
    # Separate complete windows within each original segment, never across joins.
    for L,z,seq in walks:
        if n<3 or np.ptp(np.cumsum([0]+list(seq)))>=len(x): continue
        f3.append(me.motif_series(x,seq).mean());orders.append(L)
    return [f1,f2,np.asarray(f3)],orders

def sign_maxt(D,perms,seed):
    D=np.asarray(D,float)
    if D.ndim!=2 or D.shape[1]==0: return 1.,np.array([])
    # Pooled squared differences provide a sign-invariant standardisation.
    scale=np.sqrt(np.mean(D**2,axis=0)); ok=scale>0
    if not ok.any(): return 1.,np.ones(D.shape[1])
    Z=D[:,ok]/scale[ok]; obs=np.abs(Z.mean(0)); rng=np.random.default_rng(seed)
    vals=[]
    for i in range(0,perms,100):
        signs=rng.choice([-1.,1.],size=(min(100,perms-i),len(Z)))
        vals.extend(np.abs(signs@Z/len(Z)).max(1))
    vals=np.asarray(vals);pv=np.ones(D.shape[1])
    pv[ok]=(1+(vals[None,:]>=obs[:,None]-1e-12).sum(1))/(perms+1)
    return float(pv.min()),pv

def main(manifest,out,K=12,support=(2,3),perms=9999):
    M=pd.read_csv(manifest,dtype={"subject_id":str,"recording_id":str})
    if not {"path","subject_id","recording_id","class"}<=set(M): raise ValueError("Manifest fields missing")
    if M[["path","subject_id","recording_id","class"]].isna().any().any() or M.path.duplicated().any(): raise ValueError("Missing identifiers/duplicate paths")
    if (M.groupby("recording_id").subject_id.nunique()>1).any(): raise ValueError("A recording cannot belong to multiple participants")
    M["class"]=M["class"].astype(int)
    if 0 not in set(M["class"]): raise ValueError("Missing clean class")
    M["path"]=[str((Path(manifest).resolve().parent/Path(p)).resolve()) for p in M.path]
    import collections
    cache={};orders=None
    for p in M.path:
        cache[p],o=segment_features(p,K,list(support))
        if orders is None: orders=o
        if orders!=o: raise ValueError("Inconsistent candidate coverage across segments")
    results=[]
    for c in sorted(set(M["class"])-{0}):
        D=[[],[],[]]; used=[]
        for sid,g in M.groupby("subject_id"):
            A=g[g["class"]==0].path.tolist();B=g[g["class"]==c].path.tolist()
            m=min(len(A),len(B))
            if not m: continue
            seed=int(hashlib.sha256(f"paired::{sid}::{c}".encode()).hexdigest()[:12],16)
            rng=np.random.default_rng(seed); A=rng.choice(sorted(A),m,replace=False);B=rng.choice(sorted(B),m,replace=False)
            for j in range(3): D[j].append(np.mean([cache[p][j] for p in A],0)-np.mean([cache[p][j] for p in B],0))
            used.append(sid)
        if len(used)<8:
            results.append(dict(artefact=c,n_subjects=len(used),status="insufficient paired subjects",p_global=1.0,Dhat=np.nan));continue
        ps=[]; pv=[]
        for j in range(3):
            p,v=sign_maxt(D[j],perms,123456+int(c)*10+j);ps.append(p);pv.append(v)
        weights=np.array([.1,.1,.8]); a=np.array(ps)/weights
        # Adjust across all prespecified artefact comparisons on top of within-family max testing.
        n_c=len(set(M["class"])-{0}); a=np.minimum(1,a*n_c)
        d=1 if a[0]<=.05 else 2 if a[1]<=.05 else min((o for o,p in zip(orders,pv[2]) if p*n_c/.8<=.05),default=None)
        results.append(dict(artefact=c,n_subjects=len(used),status="distinguishable" if d else "unresolved",p_global=float(a.min()),Dhat=d,p_order1=ps[0],p_order2=ps[1],p_lattice=ps[2]))
    pd.DataFrame(results).to_csv(out,index=False)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("manifest");ap.add_argument("output");ap.add_argument("--K",type=int,default=12);ap.add_argument("--support",type=int,nargs="+",default=[2,3]);ap.add_argument("--perms",type=int,default=9999)
    a=ap.parse_args();main(a.manifest,a.output,a.K,a.support,a.perms)

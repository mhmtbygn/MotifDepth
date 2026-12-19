"""Exploratory nested LOSO ablation with amplitude/spectral baseline and compact
edge panels; all model selection occurs in inner participant-held-out folds.
No data-dependent selection of the reported outer results.
"""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score,accuracy_score
from eeg_validation_2026 import standardise, probe, baseline, edges_from_nodes
from concurrent.futures import ThreadPoolExecutor
root=Path(sys.argv[1]);out=Path('data');d=pd.read_csv(out/'R_eeg_manifest.csv')
d=d[(d.cls>0)&(d.person>0)].copy();bad=d.groupby('sha256').agg(c=('cls','nunique'),p=('person','nunique'));bad=set(bad[(bad.c>1)|(bad.p>1)].index);d=d[~d.sha256.isin(bad)].drop_duplicates('sha256').reset_index(drop=True)
A=[];B=[];C=[]
for r in d.itertuples():
    x=np.asarray(loadmat(root/r.file)['data'],float).T
    cen=x-x.mean(0);z=standardise(x)
    bp,_=baseline(z)
    amp=np.r_[np.log(np.maximum(cen.std(0),1e-12)),np.log(np.maximum(np.mean(np.abs(np.diff(x,axis=0)),axis=0),1e-12)),np.log(np.maximum(np.quantile(np.abs(cen),.95,axis=0),1e-12))]
    E,_=edges_from_nodes(z);p,q=probe(z)
    A.append(np.r_[amp,bp]);B.append(E.mean(0));C.append(np.r_[p,q])
A,B,C=map(np.stack,(A,B,C))
F={'Amplitude+band power':A,'Baseline+order 1':np.c_[A,B],'Baseline+orders 1,2,cycles':np.c_[A,B,C]}
y=d.cls.to_numpy();g=d.person.to_numpy();P=sorted(set(g));grid=(.3,3.,30.)
def fit(X,tr,C):
    pipe=make_pipeline(StandardScaler(),SVC(C=C,gamma='scale',class_weight='balanced'));pipe.fit(X[tr],y[tr]);return pipe
def score(t,pr):return f1_score(y[t],pr,labels=np.unique(y[t]),average='macro',zero_division=0)
def outer(s):
    tr=np.flatnonzero(g!=s);te=np.flatnonzero(g==s);rows=[];pred=[];inner=[]
    for name,X in F.items():
        for c in grid:
            ss=[]
            for h in P:
                if h==s:continue
                it=tr[g[tr]!=h];iv=tr[g[tr]==h]
                v=score(iv,fit(X,it,c).predict(X[iv]));ss.append(v)
                inner.append(dict(outer_person=s,model=name,C=c,inner_person=h,macro_f1=v))
        means={c:np.mean([r['macro_f1'] for r in inner if r['model']==name and r['C']==c]) for c in grid}
        best=max(grid,key=lambda c:(means[c],-c));yp=fit(X,tr,best).predict(X[te])
        rows.append(dict(person=s,model=name,C=best,n_test=len(te),inner_mean_macro_f1=means[best],outer_macro_f1=score(te,yp),accuracy=accuracy_score(y[te],yp)))
        pred.extend(dict(person=s,file=d.file.iloc[i],model=name,true=y[i],pred=p) for i,p in zip(te,yp))
    print('Nested outer',s,flush=True);return rows,pred,inner
with ThreadPoolExecutor(max_workers=3) as pool:res=list(pool.map(outer,P))
fold=pd.DataFrame([r for a,_,_ in res for r in a]);pred=pd.DataFrame([r for _,a,_ in res for r in a]);inner=pd.DataFrame([r for _,_,a in res for r in a]);fold.to_csv(out/'R_eeg_nested_folds.csv',index=False);pred.to_csv(out/'R_eeg_nested_predictions.csv',index=False);inner.to_csv(out/'R_eeg_nested_inner.csv',index=False)
summary=[]
for name,h in pred.groupby('model',sort=False):
    f=fold[fold.model==name];summary.append(dict(model=name,n=len(h),pooled_accuracy=accuracy_score(h.true,h.pred),pooled_macro_f1=f1_score(h.true,h.pred,labels=list(range(1,8)),average='macro',zero_division=0),mean_person_macro_f1=f.outer_macro_f1.mean(),min_person_macro_f1=f.outer_macro_f1.min(),max_person_macro_f1=f.outer_macro_f1.max()))
z=pd.DataFrame(summary);z.to_csv(out/'summary_eeg_nested.csv',index=False);print(z.to_string(index=False),flush=True)

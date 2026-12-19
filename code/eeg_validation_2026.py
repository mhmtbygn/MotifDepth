"""Reanalysis of supplied EEG segments. Person = second filename field, confirmed
by data provider for artifact participants 1..7; person 0 is excluded from LOSO
because clean segment identities are not resolved. No segment concatenation or
training/test mixing. The original dataset is supplied separately by its custodian.
Run: OPENBLAS_NUM_THREADS=1 python code/eeg_validation_2026.py /path/to/mat_directory
"""
import argparse, hashlib, json, itertools, platform
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np,pandas as pd,scipy
from scipy.io import loadmat
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score,recall_score,confusion_matrix
import sklearn
from motifdepth_estimation import edges_from_nodes,motif_series
from motifdepth_guarded import projected_pairs
from scipy.signal import welch

LAGS=(0,1,2,4,8,12)
WALKS=((1,1,-2),(1,2,-3),(2,2,-4),(2,2,2,-3,-3),(1,1,1,-1,-2),(3,3,-2,-2,-2))
SEED=20261219

def seed(s):return int(hashlib.sha256((str(SEED)+'|'+s).encode()).hexdigest()[:16],16)

def standardise(x):
    z=x-x.mean(axis=0)
    sd=z.std(axis=0)
    if np.any(sd<=0):raise ValueError('constant channel')
    return z/sd

def phase_surrogate(x,rng):
    F=np.fft.rfft(x,axis=0)
    Q=F.copy()
    # preserve DC and Nyquist, common phase at each interior frequency
    Q[1:-1]*=np.exp(1j*rng.uniform(0,2*np.pi,(len(Q)-2,1)))
    return np.fft.irfft(Q,n=len(x),axis=0)

def feat(x):
    E,iu=edges_from_nodes(x)
    f1=E.mean(0)
    f2=projected_pairs(E,iu,12)
    # fixed signed closed walks, each statistic evaluated within the segment
    f3=np.asarray([motif_series(x,list(w)).mean() for w in WALKS])
    return f1,f2,f3

def probe(x):
    # fixed fourth-order edge moment panel, lag zero included, and two
    # lattice cycle families; no candidate selection based on labels.
    D=x*x
    p=np.concatenate([(D[k:]*D[:len(D)-k]).mean(0) for k in LAGS])
    c=np.array([motif_series(x,list(w)).mean() for w in WALKS])
    return p,c

def baseline(x):
    f,p=welch(x,fs=128,nperseg=256,axis=0)
    p=np.concatenate([np.log(1e-12+p[(f>=a)&(f<b)].sum(0)) for a,b in [(0.5,4),(4,8),(8,13),(13,30),(30,64)]])
    q=np.concatenate([(x[k:].T@x[:len(x)-k]/(len(x)-k)).ravel() for k in [0,1,2,4,8,12]])
    return p,q

def phase_rank(x,rng,B):
    # Exchangeable under the explicit circular common-phase null, conditional
    # on the spectral matrices and DC/Nyquist. Not an arbitrary EEG null.
    first,high=probe(x)
    a=np.empty((B+1,len(first)+len(high)));a[0]=np.r_[first,high]
    for j in range(B):
        b,c=probe(phase_surrogate(x,rng));a[j+1]=np.r_[b,c]
    scale=a.std(0,ddof=0); z=np.abs((a-a.mean(0))/np.maximum(scale,1e-12))
    def rank(t):return np.count_nonzero(t>=t[0]-1e-12)/len(t)
    return rank(z.max(1)),rank(z[:,:len(first)].max(1)),rank(z[:,len(first):].max(1))

def holm(p):
    p=np.asarray(p);i=np.argsort(p);q=np.empty(len(p));q[i]=np.minimum(1,np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p)))));return q

def main(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    files=sorted(folder.glob('*.mat'));meta=[];features=[];control=[];rows=[]
    seen={};dups=[];shas={}; nofinite=0
    # The hash establishes exact array identity across files, not independence.
    for j,p in enumerate(files):
        cl,sid=map(int,p.stem.split('_')[:2])
        raw=np.asarray(loadmat(p)['data'],dtype='<f8').T.copy()
        if raw.shape!=(640,14) or not np.isfinite(raw).all(): raise ValueError(p.name)
        hs=hashlib.sha256(raw.tobytes()).hexdigest(); shas[p.name]=hs
        if hs in seen:dups.append((p.name,seen[hs]))
        else:seen[hs]=p.name
        x=standardise(raw);f1,f2,f3=feat(x);p1,q1=baseline(x)
        meta.append((p.name,cl,sid,hs));features.append((f1,f2,f3,p1,q1))
        rng=np.random.default_rng(seed(p.name+'|control'))
        s=x[rng.permutation(len(x))]; b=phase_surrogate(x,rng)
        g=x*rng.choice([-1.,1.],(len(x),1))
        ea,iu=edges_from_nodes(x); eg,_=edges_from_nodes(g)
        c0=x.T@x/len(x);p0,_=probe(x)
        fa=np.fft.rfft(x,axis=0);fb=np.fft.rfft(b,axis=0)
        aa=fa[:,:,None]*fa[:,None,:].conj();bb=fb[:,:,None]*fb[:,None,:].conj()
        rec=dict(file=p.name,cls=cl,person=sid,sha256=hs,gauge_max_edge_difference=float(np.max(abs(ea-eg))),phase_cross_spectrum_relative_error=float(np.max(abs(aa-bb))/max(np.max(abs(aa)),1e-12)))
        for name,y in [('shuffle',s),('phase',b)]:
            d1=float(np.max(abs(c0-y.T@y/len(y))));v,_=probe(y);d2=float(np.max(abs(p0-v)))
            rec[name+'_order1_maxdiff']=d1;rec[name+'_order2_maxdiff']=d2
            rec[name+'_finite_order2_witness']=int(d1<=1e-10 and d2>1e-8)
        control.append(rec)
        if (j+1)%500==0: print('segments',j+1,flush=True)
    df=pd.DataFrame(meta,columns=['file','cls','person','sha256']);df.to_csv(out/'R_eeg_manifest.csv',index=False)
    pd.DataFrame(dups,columns=['duplicate_file','first_file']).to_csv(out/'R_eeg_exact_duplicates.csv',index=False)
    ctr=pd.DataFrame(control);ctr.to_csv(out/'R_eeg_matched_controls.csv',index=False)
    print('exact duplicates',len(dups))
    # Remove duplicate content from classification; conflicting labels/persons
    # exclude the entire content group rather than assigning an arbitrary label.
    cross=df.groupby('sha256').agg(n_cls=('cls','nunique'),n_person=('person','nunique'))
    conflict=set(cross[(cross.n_cls>1)|(cross.n_person>1)].index)
    valid=~df.sha256.isin(conflict)&~df.sha256.duplicated()&(df.cls>0)&(df.person>0)
    fs=[np.stack([row[k] for row in features]) for k in range(5)]
    F={'Band power':fs[3],'Lagged node covariance':fs[4],'Order 1':fs[0],'Orders 1+2':np.c_[fs[0],fs[1]],'Orders 1+2+cycles':np.c_[fs[0],fs[1],fs[2]]}
    labels=df.cls.to_numpy();persons=df.person.to_numpy()
    fold=[];pred=[]
    for sid in sorted(set(persons[valid])):
        train=np.flatnonzero(valid&(persons!=sid));test=np.flatnonzero(valid&(persons==sid))
        assert not set(persons[train])&set(persons[test])
        assert not set(df.sha256.iloc[train])&set(df.sha256.iloc[test])
        for name,X in F.items():
            clf=make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',gamma='scale',class_weight='balanced'))
            clf.fit(X[train],labels[train]);yp=clf.predict(X[test])
            present=sorted(set(labels[test]))
            fold.append(dict(model=name,person=sid,n_train=len(train),n_test=len(test),classes_present=len(present),accuracy=accuracy_score(labels[test],yp),macro_f1_present=f1_score(labels[test],yp,labels=present,average='macro',zero_division=0),balanced_accuracy=recall_score(labels[test],yp,labels=present,average='macro',zero_division=0)))
            pred.extend(dict(model=name,person=sid,file=df.file.iloc[i],true=int(labels[i]),pred=int(y)) for i,y in zip(test,yp))
        print('LOSO',sid,flush=True)
    folds=pd.DataFrame(fold);folds.to_csv(out/'R_eeg_loso_folds.csv',index=False)
    preds=pd.DataFrame(pred);preds.to_csv(out/'R_eeg_loso_predictions.csv',index=False)
    summary=[]
    for name,g in preds.groupby('model',sort=False):
        f=folds[folds.model==name]
        summary.append(dict(model=name,n=len(g),n_persons=f.person.nunique(),pooled_accuracy=accuracy_score(g.true,g.pred),pooled_macro_f1=f1_score(g.true,g.pred,labels=list(range(1,8)),average='macro',zero_division=0),mean_person_macro_f1=f.macro_f1_present.mean(),min_person_macro_f1=f.macro_f1_present.min(),max_person_macro_f1=f.macro_f1_present.max(),mean_person_balanced_accuracy=f.balanced_accuracy.mean()))
        pd.DataFrame(confusion_matrix(g.true,g.pred,labels=list(range(1,8))),index=range(1,8),columns=range(1,8)).to_csv(out/('R_eeg_loso_confusion_'+name.lower().replace(' ','_').replace('+','plus')+'.csv'))
    pd.DataFrame(summary).to_csv(out/'summary_eeg_loso.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
    # Eight prespecified representatives selected by filename-hash order, not
    # by effect size; 999 phase draws each, Holm across the eight joint tests.
    # Also 16 additional distinct per class, 99 draws, descriptive only.
    for cl,g in df.groupby('cls'):
        g=g.assign(key=g.file.map(lambda s:seed(s+'|selection'))).sort_values('key').drop_duplicates('sha256')
        for k,row in enumerate(g.iloc[:17].itertuples()):
            x=standardise(np.asarray(loadmat(folder/row.file)['data'],float).T)
            B=999 if k==0 else 99
            pp=phase_rank(x,np.random.default_rng(seed(row.file+'|rank')),B)
            rows.append(dict(file=row.file,cls=cl,person=row.person,anchor=int(k==0),surrogates=B,p_joint=pp[0],p_order2=pp[1],p_cycles=pp[2]))
        print('phase ranks',cl,flush=True)
    rank=pd.DataFrame(rows);rank['p_holm_anchors']=np.nan; mask=rank.anchor==1;rank.loc[mask,'p_holm_anchors']=holm(rank.loc[mask,'p_joint']);rank.to_csv(out/'R_eeg_phase_rank.csv',index=False)
    stat={'n':len(df),'n_clean':int((df.cls==0).sum()),'n_artifact':int((df.cls>0).sum()),'duplicates':len(dups),'conflicting_content_hashes':len(conflict),'n_loso':int(valid.sum()),'n_persons':int(df.loc[valid,'person'].nunique()),'gauge_maxdiff':float(ctr.gauge_max_edge_difference.max()),'phase_spectral_maxerror':float(ctr.phase_cross_spectrum_relative_error.max()),'anchors':int(mask.sum()),'anchor_holm_rejections':int((rank.loc[mask,'p_holm_anchors']<=.05).sum()),'descriptive_n':int((~mask).sum()),'descriptive_joint_rejections':int((rank.loc[~mask,'p_joint']<=.05).sum()),'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
    for name in ['shuffle','phase']:
        stat[name+'_n_order2']=int(ctr[name+'_finite_order2_witness'].sum())
        stat[name+'_max_order1_error']=float(ctr[name+'_order1_maxdiff'].max())
        stat[name+'_median_order2_diff']=float(ctr[name+'_order2_maxdiff'].median())
        stat[name+'_min_order2_diff']=float(ctr[name+'_order2_maxdiff'].min())
    (out/'summary_eeg_reanalysis.json').write_text(json.dumps(stat,indent=2)+'\n')
    print(json.dumps(stat,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('--out',type=Path,default=Path('data'));a=ap.parse_args();main(a.folder,a.out)

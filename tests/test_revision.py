import os,sys
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"..","code"))
import motifdepth_estimation as me
import motifdepth_procedure as mp
from motifdepth_guarded import full_pairs,feature_blocks,guarded_motifdepth,randomisation_maxt
import verify_certificate as vc

def test_zero_lag_moments_exact():
    # E is scalar squared node value; empirical first moments equal exactly,
    # second moments at lag zero are 2 vs 1.
    A=np.array([[0.],[2.],[0.],[2.]])
    B=np.ones((4,1))
    assert A.mean()==B.mean()==1
    assert full_pairs(A,0)[0]==2 and full_pairs(B,0)[0]==1

def test_extended_order2_labels_and_certificate():
    rng=np.random.default_rng(131)
    X=rng.normal(size=(5000,3));Y=rng.choice([-1.,1.],size=(5000,3))
    A,iu=me.edges_from_nodes(X);B,_=me.edges_from_nodes(Y)
    F,lab=mp.order2_features(A,iu,2,20,return_labels=True)
    assert any(x[1]==0 for x in lab) and len(lab)==3*(9+1+8)
    o=mp.motifdepth(A,B,iu,3,Kmax=2,nb=20,certify="full")
    assert o["Dhat"]==2
    state,_=vc.verify(o["certificate"]);assert state==vc.FULL

def test_guarded_blocks_no_overlap():
    r=np.random.default_rng(23); X=r.normal(size=(1050,2)); A,iu=me.edges_from_nodes(X)
    F,orders,s,tr=feature_blocks(A,iu,[],13,13,100)
    assert np.all(np.diff(s)==113) and F[1].shape[1]==14*9

def test_guarded_zero_lag():
    rng=np.random.default_rng(4); A,iu=me.edges_from_nodes(rng.normal(size=(5000,3)));B,_=me.edges_from_nodes(rng.choice([-1.,1.],size=(5000,3)))
    o=guarded_motifdepth(A,B,iu,P=0,K=0,block_size=100,seed=4)
    assert o["Dhat"]==2 and o["p_order2"]<=.005

def test_permutation_label_swap_and_ties():
    A=np.ones((8,2));B=np.ones((8,2))
    p,pv=randomisation_maxt(A,B,99,seed=1)
    assert p==1 and np.all(pv==1)

def test_guarded_declared_support_bound():
    A,iu=me.edges_from_nodes(np.ones((500,2)))
    try: guarded_motifdepth(A,A,iu,P=3,support=(2,4),block_size=50)
    except ValueError: return
    raise AssertionError("Invalid support was accepted")

def test_subjectwise_pipeline_smoke(tmp_path):
    # Synthetic fixtures only; no human EEG or clinical result is asserted.
    from scipy.io import savemat
    import pandas as pd
    from subjectwise_eeg import main
    rng=np.random.default_rng(9); rows=[]
    for i in range(8):
        for c in [0,1]:
            name=f"{i}_{c}.mat";x=rng.normal(size=(64,3))
            if c: x[:,1]=x[:,0]+.1*rng.normal(size=64)
            savemat(tmp_path/name,{"data":x})
            rows.append(dict(path=name,subject_id=f"P{i}",recording_id=f"R{i}_{c}",**{"class":c}))
    p=tmp_path/"manifest.csv"; q=tmp_path/"result.csv"
    pd.DataFrame(rows).to_csv(p,index=False)
    main(p,q,K=2,support=(1,2),perms=99)
    out=pd.read_csv(q)
    assert len(out)==1 and out.n_subjects.iloc[0]==8

def test_pooled_selection_is_label_invariant():
    # counterexample of the concatenated selection: seed 251, 3 channels, 500 samples, independent Gaussian records
    rng=np.random.default_rng(251); XA=rng.standard_normal((500,3)); XB=rng.standard_normal((500,3))
    EA,iu=me.edges_from_nodes(XA); EB,_=me.edges_from_nodes(XB)
    W=mp.whitening_matrix(EA,EB,iu,3); LA,LB=mp.lift(EA,iu,3,W),mp.lift(EB,iu,3,W)
    assert mp.detect_support_lift([LA,LB],12)==mp.detect_support_lift([LB,LA],12)
    assert mp.detect_support_offdiag([EA,EB],12)==mp.detect_support_offdiag([EB,EA],12)
    for p in (2,3):
        assert np.array_equal(mp.estimate_lag_up_to_sign([LA,LB],p),mp.estimate_lag_up_to_sign([LB,LA],p))

def test_motifdepth_swap_gives_same_support_and_decision():
    for sd in range(20):
        rng=np.random.default_rng(1000+sd); XA=rng.standard_normal((500,3)); XB=rng.standard_normal((500,3))
        EA,iu=me.edges_from_nodes(XA); EB,_=me.edges_from_nodes(XB)
        o1=mp.motifdepth(EA,EB,iu,3,nb=10,order2="complete"); mp._FAMILY_CACHE.clear(); mp._SELECT_CACHE.clear()
        o2=mp.motifdepth(EB,EA,iu,3,nb=10,order2="complete"); mp._FAMILY_CACHE.clear(); mp._SELECT_CACHE.clear()
        assert o1["S_hat"]==o2["S_hat"] and o1["status"]==o2["status"] and o1["Dhat"]==o2["Dhat"]

def test_simulation_has_no_wraparound_covariance():
    # lags {2,3}: the first and last retained samples must be uncorrelated (circular records correlate them)
    T,R=40,40000; rng=np.random.default_rng(5)
    X=np.stack([me.simulate_isotropic(T,1,{2:0.24,3:0.24},rng)[:,0] for _ in range(R)])
    c=np.mean(X[:,0]*X[:,T-2]); assert abs(c)<0.03                       # circular record: about 0.24
    rng=np.random.default_rng(5)
    Xc=np.stack([me.simulate_isotropic(T,1,{2:0.24,3:0.24},rng,circular=True)[:,0] for _ in range(R)])
    assert np.mean(Xc[:,0]*Xc[:,T-2])>0.15
    G={2:0.2*np.eye(2)}; Y=np.stack([mp.simulate_matrix(T,np.eye(2),G,rng)[:,0] for _ in range(5000)])
    assert abs(np.mean(Y[:,0]*Y[:,T-2]))<0.06

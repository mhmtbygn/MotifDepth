"""Confirmatory MotifDepth with explicit lag-zero coverage and independent test blocks.

The bound P and lag support for lattice candidates are fixed externally (or obtained
from data independent of BOTH test recordings). Blocks of raw samples are separated
by at least P discarded samples. For independent stationary P-dependent recordings
under equality of edge-process laws, the block feature vectors are exchangeable.
Every feature is evaluated exclusively inside its block; no recording-wide centering,
whitening, support fitting or candidate selection occurs. The randomisation test is
exact/conservative under that null, not under arbitrary weak dependence.
"""
import numpy as np
import motifdepth_core as md
import motifdepth_estimation as me
import motifdepth_procedure as mp

def full_pairs(E, K):
    """Raw second moments, vectorised for every ordered edge pair and lag 0..K."""
    E = np.asarray(E, float)
    if K < 0 or len(E) <= K: raise ValueError("Block must be longer than K")
    return np.concatenate([(E[k:].T @ E[:len(E)-k] / (len(E)-k)).ravel() for k in range(K+1)])

def projected_pairs(E, iu, K, R=8):
    """Compressed raw moments for a fixed, drawn-once family; not uniformly complete."""
    n = max(np.max(iu[0]), np.max(iu[1])) + 1
    U,V = mp.projection_pairs(n, R)
    A,B = mp.edge_quadratic(E,iu,U),mp.edge_quadratic(E,iu,V)
    idx = np.flatnonzero(iu[0]==iu[1]); D=E[:,idx]
    res=[]
    for k in range(K+1):
        t=len(E)-k
        if len(idx): res.append((D[k:].T@D[:t]/t).ravel())
        res.append((A[k:]*B[:t]).mean(0))
    return np.concatenate(res)

def feature_blocks(E, iu, support, P, K, block_size, order2="full", max_candidates=300):
    n=int(max(np.max(iu[0]),np.max(iu[1]))+1)
    if len(iu[0]) != n*(n+1)//2 or len(set(zip(*iu))) != len(iu[0]):
        raise ValueError("Guarded mode requires the complete edge set including diagonal")
    if not np.isfinite(E).all(): raise ValueError("Guarded mode requires complete finite blocks")
    if P<0 or K<0 or block_size<=K or not 1<=max_candidates: raise ValueError("Invalid design")
    if order2 not in ("full","projected"): raise ValueError("Unknown order2 mode")
    if order2=="full" and (K+1)*E.shape[1]**2>250000:
        raise ValueError("Full order-2 tensor is too large; specify projected mode")
    S=sorted(set(support))
    if any(p<=0 or p>P for p in S): raise ValueError("Support must lie inside declared P")
    walks,truncated=mp.lattice_walks(S,2*max(S)-1,max_candidates) if len(S)>1 else ([],False)
    ords=[]
    for L,z,s in walks:
        seqs=mp.walk_orderings(z,S,8) or [s]
        seqs=[seq for seq in seqs if np.ptp(md.walk_times(seq))<block_size]
        if seqs: ords.append((int(L),seqs))
        else: truncated=True
    starts=np.arange(0,len(E)-block_size+1,block_size+P,dtype=int)
    out=[[],[],[]]
    for t in starts:
        B=E[t:t+block_size]
        out[0].append(B.mean(0))
        out[1].append(full_pairs(B,K) if order2=="full" else projected_pairs(B,iu,K))
        if ords:
            X=me.gauge_lift(B,iu,n)
            vals=[]
            for L,seqs in ords:
                vv=[]
                for s in seqs:
                    if n>=3 or (n>=2 and L%2==0): y=me.motif_series(X,s)
                    else:
                        ts=np.array(md.walk_times(s)); ts-=ts.min()
                        Q=X**2
                        # uncentred raw products on the same channel
                        y=np.ones((len(B)-max(ts),n))
                        for tau in ts: y*=Q[tau:tau+len(y)]
                        y=y.mean(1)
                    vv.append(y.mean())
                vals.append(np.mean(vv))
            out[2].append(vals)
        else: out[2].append([])
    return [np.asarray(x) for x in out], [o[0] for o in ords], starts, truncated

def randomisation_maxt(A,B,perms=999,seed=0):
    """Two-sided max standardised mean contrast with label-invariant pooled scaling.
    Conditional on the pooled feature rows, permutation of independent blocks gives
    valid Monte Carlo p-values by the plus-one rule, including ties.
    """
    A=np.asarray(A,float); B=np.asarray(B,float)
    if A.ndim!=2 or B.ndim!=2 or A.shape[1]!=B.shape[1]: raise ValueError("Feature dimension mismatch")
    if len(A)<4 or len(B)<4 or perms<1: raise ValueError("Insufficient independent blocks/permutations")
    if A.shape[1]==0: return 1.,np.empty(0)
    Z=np.vstack([A,B]); N=len(Z); na=len(A); nb=len(B)
    Z=Z-Z.mean(0); sd=Z.std(0,ddof=1); informative=sd>0
    if not informative.any(): return 1.,np.ones(A.shape[1])
    Z=Z[:,informative]/sd[informative]
    obs=np.abs(Z[:na].mean(0)-Z[na:].mean(0))
    observed=obs.max()
    rng=np.random.default_rng(seed)
    maxs=[]
    for k in range(0,perms,100):
        m=min(100,perms-k)
        inds=np.argsort(rng.random((m,N)),axis=1)[:,:na]
        L=np.zeros((m,N)); L[np.arange(m)[:,None],inds]=1
        P=L@Z*(1/na+1/nb) # pooled sum is zero
        maxs.extend(np.abs(P).max(axis=1))
    maxs=np.asarray(maxs)
    p=np.ones(A.shape[1]); p[informative]=(1+np.sum(maxs[None,:]>=obs[:,None]-1e-12,axis=1))/(perms+1)
    return float((1+np.sum(maxs>=observed-1e-12))/(perms+1)),p

def guarded_motifdepth(EA,EB,iu,*,P,K=None,support=(),block_size=500,order2="full",perms=999,seed=0,alpha=.05,weights=(.1,.1,.8),max_candidates=300):
    """A priori fixed confirmatory test. A nondetection or found order never proves exact depth.
    Valid global-null FWER at alpha under the stated independent P-dependent block assumptions.
    """
    K=P if K is None else K
    w=np.asarray(weights,float)
    if w.shape!=(3,) or np.any(w<=0) or w.sum()>1+1e-12 or not 0<alpha<1: raise ValueError("Invalid alpha allocation")
    FA,orders,sa,ta=feature_blocks(EA,iu,support,P,K,block_size,order2,max_candidates)
    FB,ob,sb,tb=feature_blocks(EB,iu,support,P,K,block_size,order2,max_candidates)
    if orders!=ob: raise ValueError("Candidate mismatch")
    if len(sa)<4 or len(sb)<4: raise ValueError("Fewer than four independent test blocks")
    ps=[]; padj=[]
    for i in range(3):
        p,pv=randomisation_maxt(FA[i],FB[i],perms,seed+i)
        ps.append(p); padj.append(pv)
    d=None
    if ps[0]<=alpha*w[0]: d=1
    elif ps[1]<=alpha*w[1]: d=2
    elif ps[2]<=alpha*w[2]:
        d=min(o for o,p in zip(orders,padj[2]) if p<=alpha*w[2])
    return dict(status="distinguishable" if d is not None else "unresolved",Dhat=d,
                p_global=float(min(1,min(np.array(ps)/w))),p_order1=ps[0],p_order2=ps[1],p_lattice=ps[2],
                n_blocks_A=len(sa),n_blocks_B=len(sb),n_features_order2=FA[1].shape[1],
                orders=orders,candidates_truncated=bool(ta or tb),P=P,K=K,block_size=block_size,
                order2_mode=order2,permutations=perms,seed=seed,
                assurance="conditional on externally fixed design and independent exchangeable blocks")

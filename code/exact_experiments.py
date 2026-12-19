"""Exact (oracle-mode) experiments , with fixed seeds.
Usage: python code/exact_experiments.py [E1 E5 E2 E11 E7 MORPH FIG3 FIG2]   (no argument = all)
Outputs: data/E1_two_lag_grid.csv, data/E1_designed_motif_wick.csv, data/E5_exhaustive_lower_order.csv,
data/E2_general_supports.csv, data/E2_designed_motif_wick.csv, data/E2_Dmax_vs_P.csv, data/E11_edge_observation_parity.csv,
data/E7_matrix_gauge_check.csv, data/E7_mixing_invariance.csv, data/E_morphospace.csv, data/Fig3_matching_parity_census.csv,
data/Fig2_order_statistics.csv."""
import os, sys, time, math, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md, motifdepth_estimation as me
os.makedirs("data", exist_ok=True)
lagsA = {2: 0.24, 3: 0.24}; lagsB = {2: -0.24, 3: 0.24}

def E1():
    rows=[]
    t0=time.time()
    for p in range(1,13):
        for q in range(1,13):
            if p==q: continue
            for flip in ['p','q']:
                b=[1,0] if flip=='p' else [0,1]
                Dbfs=md.depth_bfs([p,q],b); Dilp=md.depth_ilp([p,q],b); Dbr=md.depth_brute([p,q],b, box=max(p,q)+1)
                Df=md.two_lag_formula(p,q,flip)
                rows.append(dict(p=p,q=q,flip=flip,g=math.gcd(p,q),D_formula=Df,D_bfs=Dbfs,D_ilp=Dilp,D_brute=Dbr,gauge=md.is_gauge([p,q],b)))
    E1=pd.DataFrame(rows)
    agree=(E1.D_formula==E1.D_bfs)&(E1.D_bfs==E1.D_ilp)&(E1.D_ilp==E1.D_brute)
    print("pairs x flips:",len(E1),"all agree:",agree.all(),"infinite:",np.isinf(E1.D_bfs).sum(),
          "infinite==gauge:", ((np.isinf(E1.D_bfs))==E1.gauge).all(), "time",round(time.time()-t0,1))
    E1.to_csv("data/E1_two_lag_grid.csv",index=False)
    # Exact Wick check of designed motif for every finite case with D<=11
    wick=[]
    for _,r in E1.iterrows():
        if not np.isfinite(r.D_bfs) or r.D_bfs>11: continue
        p,q=int(r.p),int(r.q); b=[1,0] if r.flip=='p' else [0,1]
        L,steps=md.depth_bfs([p,q],b,True)
        a,bb=0.2,0.2
        gA=md.gamma_scalar({p:a,q:bb}); gB=md.gamma_scalar({p:a*(-1)**b[0],q:bb*(-1)**b[1]})
        mot=md.cycle_motif(steps)
        mA=md.edge_moment_isotropic(mot,gA); mB=md.edge_moment_isotropic(mot,gB)
        wick.append(dict(p=p,q=q,flip=r.flip,D=L,mA=mA,mB=mB,diff=mA-mB))
    W=pd.DataFrame(wick); print("designed motifs checked:",len(W),"all differ:",(W['diff'].abs()>1e-15).all(), "min |diff|", W['diff'].abs().min())
    W.to_csv("data/E1_designed_motif_wick.csv",index=False)

def E5():
    def exhaustive_check(p,q,flip,m,W,nch=3,diag=True,a=0.2,b=0.2):
        bb=[1,0] if flip=='p' else [0,1]
        gA=md.gamma_scalar({p:a,q:b}); gB=md.gamma_scalar({p:a*(-1)**bb[0],q:b*(-1)**bb[1]})
        pairs=[(i,j) for i in range(nch) for j in range(i,nch) if diag or i!=j]
        types=[(i,j,t) for (i,j) in pairs for t in range(W+1)]
        n=0; ndiff=0; maxd=0.0; nnz=0; ex=None
        for combo in itertools.combinations_with_replacement(types,m):
            if min(c[2] for c in combo)!=0: continue
            mA=md.edge_moment_isotropic(list(combo),gA); mB=md.edge_moment_isotropic(list(combo),gB)
            n+=1; d=abs(mA-mB)
            if mA!=0: nnz+=1
            if d>1e-14:
                ndiff+=1
                if d>maxd: maxd=d; ex=combo
        return dict(p=p,q=q,flip=flip,order=m,window=W,channels=nch,diag_edges=diag,n_moments=n,n_nonzero=nnz,n_differ=ndiff,max_abs_diff=maxd,example=str(ex))
    t0=time.time(); res=[]
    for m,W in [(1,10),(2,10),(3,9),(4,7)]:
        res.append(exhaustive_check(2,3,'p',m,W)); print(res[-1]['order'],res[-1]['n_moments'],res[-1]['n_differ'],round(time.time()-t0,1))
    res.append(exhaustive_check(2,3,'p',5,6,diag=False)); print(res[-1])
    # second case: (1,3) flip p, D=4 ; (3,4) flip q? compute
    for (p,q,f) in [(1,3,'p'),(3,5,'p')]:
        D=md.two_lag_formula(p,q,f); print((p,q,f),"D=",D)
        for m in range(1,min(D,5)+1):
            W= {1:10,2:10,3:8,4:6,5:5}[m]
            r=exhaustive_check(p,q,f,m,W,diag=(m<5)); res.append(r); print(m, r['n_moments'], r['n_differ'], round(time.time()-t0,1))
    EX=pd.DataFrame(res); EX.to_csv("data/E5_exhaustive_lower_order.csv",index=False)
    print(EX[['p','q','flip','order','window','n_moments','n_nonzero','n_differ','max_abs_diff']])

def E2():
    def depth_brute_np(S,b,box):
        r=len(S); g=np.arange(-box,box+1)
        grids=np.meshgrid(*([g]*r),indexing='ij',sparse=False)
        Z=np.stack([x.ravel() for x in grids],1)
        ok=(Z@np.array(S)==0)&((Z@np.array(b))%2!=0)
        if not ok.any(): return math.inf
        return int(np.abs(Z[ok]).sum(1).min())
    rng=np.random.default_rng(20261217)
    rows=[]; t0=time.time()
    for r in [3,4,5,6]:
        for trial in range(250):
            S=sorted(rng.choice(np.arange(1,17),size=r,replace=False).tolist())
            b=rng.integers(0,2,size=r).tolist()
            if sum(b)==0: b[rng.integers(r)]=1
            tb=time.perf_counter(); Db=md.depth_bfs(S,b); tb=time.perf_counter()-tb
            ti=time.perf_counter(); Di=md.depth_ilp(S,b); ti=time.perf_counter()-ti
            if r<=4:
                box=2*max(S) if r==3 else max(S)
                tr=time.perf_counter(); Dr=depth_brute_np(S,b,box); tr=time.perf_counter()-tr
            else: Dr=np.nan; tr=np.nan
            rows.append(dict(r=r,S=str(S),b=str(b),P=max(S),d=md.gcdlist(S),gauge=md.is_gauge(S,b),D_bfs=Db,D_ilp=Di,D_brute=Dr,
                             pair=md.pairwise_bound(S,b),t_bfs=tb,t_ilp=ti,t_brute=tr))
    E2=pd.DataFrame(rows)
    fin=np.isfinite(E2.D_bfs)
    print("n",len(E2),"bfs==ilp",(E2.D_bfs==E2.D_ilp).all(), "bfs==brute(r<=4)",(E2[E2.r<=4].D_bfs==E2[E2.r<=4].D_brute).all())
    print("inf iff gauge",((~fin)==E2.gauge).all(), "n inf",(~fin).sum(), "finite iff pair finite",(fin==np.isfinite(E2.pair)).all())
    print("3<=D",(E2.D_bfs[fin]>=3).all(),"D<=2P-1",(E2.D_bfs[fin]<=2*E2.P[fin]-1).all(),"D<=pair",(E2.D_bfs[fin]<=E2.pair[fin]).all(),
          "D<pair count",(E2.D_bfs[fin]<E2.pair[fin]).sum(), "of", fin.sum())
    print((E2.groupby('r')[['t_bfs','t_ilp','t_brute']].median()*1e3).round(3))
    E2.to_csv("data/E2_general_supports.csv",index=False)
    ex=E2[fin & (E2.D_bfs<E2.pair)].head(5); print(ex[['S','b','D_bfs','pair']])
    print(round(time.time()-t0,1))
    wk=[]
    for _,rw in E2[fin & (E2.D_bfs<=9)].sample(150,random_state=1).iterrows():
        S=eval(rw.S); b=eval(rw.b); L,steps=md.depth_bfs(S,b,True)
        mags=rng.uniform(0.02,0.45/len(S),size=len(S))
        gA=md.gamma_scalar({p:m for p,m in zip(S,mags)}); gB=md.gamma_scalar({p:m*(-1)**bi for p,m,bi in zip(S,mags,b)})
        mot=md.cycle_motif(steps); mA=md.edge_moment_isotropic(mot,gA); mB=md.edge_moment_isotropic(mot,gB)
        wk.append(dict(S=rw.S,b=rw.b,D=L,mA=mA,mB=mB,diff=mA-mB))
    WK=pd.DataFrame(wk); print("general designed motifs:",len(WK),"all differ:",(WK['diff'].abs()>0).all(), "diff>0 all:",(WK['diff']>0).all(), WK.D.value_counts().sort_index().to_dict())
    WK.to_csv("data/E2_designed_motif_wick.csv",index=False)
    dmax=[]; t0=time.time()
    for P in range(2,13):
        best=0; arg=None; cnt=0; hist={}
        for r in range(2,P+1):
            for S in itertools.combinations(range(1,P+1),r):
                if max(S)!=P: continue
                for b in itertools.product([0,1],repeat=r):
                    if md.is_gauge(S,b): continue
                    D=md.depth_bfs(S,b); cnt+=1
                    if D>best: best=D; arg=(S,b)
        dmax.append(dict(P=P,D_max=best,bound=2*P-1,argmax=str(arg),n_cases=cnt)); print(dmax[-1], round(time.time()-t0,1))
    pd.DataFrame(dmax).to_csv("data/E2_Dmax_vs_P.csv",index=False)

def E11():
    def closed_walk_of_length(adj, L):
        nodes=list(adj)
        for s in nodes:
            # DP: reachable sets with parent pointers
            layers=[{s:None}]
            for k in range(L):
                nxt={}
                for v in layers[-1]:
                    for w in adj[v]:
                        if w not in nxt: nxt[w]=v
                layers.append(nxt)
            if s in layers[L]:
                walk=[s]; cur=s
                for k in range(L,0,-1):
                    cur=layers[k][cur]; walk.append(cur)
                return walk[::-1]  # c_0 .. c_L = c_0
        return None

    def graph_motif(steps, adj):
        L=len(steps); cw=closed_walk_of_length(adj,L)
        if cw is None: return None
        ts=md.walk_times(steps); c=cw[:L]
        return [(min(c[l-1],c[l]),max(c[l-1],c[l]),ts[l]) for l in range(L)]

    def pad_walk(steps, L):
        return list(steps)+[0]*(L-len(steps))

    def check_graph_depth(S,b,adj,mags,Wmax=5,orders_check=None):
        ell,steps=md.depth_bfs(S,b,True); DG=md.depth_observed(ell,adj)
        gA=md.gamma_scalar({p:m for p,m in zip(S,mags)}); gB=md.gamma_scalar({p:m*(-1)**bi for p,m,bi in zip(S,mags,b)})
        mot=graph_motif(pad_walk(steps,DG),adj)
        dA=md.edge_moment_isotropic(mot,gA); dB=md.edge_moment_isotropic(mot,gB)
        # exhaustive lower orders using observed edge types only
        etypes=sorted({(min(u,v),max(u,v)) for u in adj for v in adj[u]})
        maxdiff_low=0.0; nlow=0
        for m in range(1,DG):
            W={1:8,2:8,3:7,4:6,5:5,6:4}.get(m,3)
            types=[(i,j,t) for (i,j) in etypes for t in range(W+1)]
            if math.comb(len(types)+m-1,m)>400000: continue
            for combo in itertools.combinations_with_replacement(types,m):
                if min(c[2] for c in combo)!=0: continue
                d=abs(md.edge_moment_isotropic(list(combo),gA)-md.edge_moment_isotropic(list(combo),gB)); nlow+=1
                maxdiff_low=max(maxdiff_low,d)
        return dict(S=str(S),b=str(b),ell=ell,odd_girth=md.odd_girth(adj),D_G=DG,motif=str(mot),mA=dA,mB=dB,n_lower_checked=nlow,max_lower_diff=maxdiff_low)
    graphs={
     "K3 (3 channels, all off-diagonal)":{0:{1,2},1:{0,2},2:{0,1}},
     "K2 (2 channels)":{0:{1},1:{0}},
     "C4 (bipartite)":{0:{1,3},1:{0,2},2:{1,3},3:{0,2}},
     "C5 (odd girth 5)":{0:{1,4},1:{0,2},2:{1,3},3:{2,4},4:{3,0}},
    }
    cases=[([2,3],[1,0]),([1,2],[0,1]),([1,3],[1,0])]
    out=[]
    for gname,adj in graphs.items():
        for S,b in cases:
            r=check_graph_depth(S,b,adj,[0.22,0.22]); r['graph']=gname; out.append(r)
            print(gname,S,b,"ell",r['ell'],"og",r['odd_girth'],"D_G",r['D_G'],"lowerdiff",r['max_lower_diff'],"n",r['n_lower_checked'],"designed diff",r['mA']-r['mB'])
    EG=pd.DataFrame(out); EG.to_csv("data/E11_edge_observation_parity.csv",index=False)

def E7():
    rng=np.random.default_rng(7)
    n=3
    def ma_lags(Bs, spacing):
        # x(t)=sum_j B_j eps(t - spacing*j); Gamma_k[i,j]=E[x_i(t+k)x_j(t)]
        K=len(Bs); G={}
        for h in range(-(K-1),K):
            M=np.zeros((n,n))
            for j in range(K):
                if 0<=j-h<K: pass
            # Gamma_{spacing*h} = sum_j B_{j+h} B_j^T
            for j in range(K):
                if 0<=j+h<K: M+=Bs[j+h]@Bs[j].T
            G[spacing*h]=M
        return G
    Bs=[rng.normal(size=(n,n))*s for s in [1.0,0.6,0.5,0.4]]
    G=ma_lags(Bs,2)   # support {0,±2,±4,±6}
    def mkGam(G, sign):
        def f(k):
            if k in G: return G[k]*sign(abs(k))
            return np.zeros((n,n))
        return f
    GamA=mkGam(G,lambda k:1.0)
    GamGauge=mkGam(G,lambda k:(-1.0)**(k//2))
    GamFlip4=mkGam(G,lambda k:-1.0 if k==4 else 1.0)
    def rand_config(m, W=8):
        return [(int(min(i,j)),int(max(i,j)),int(t)) for i,j,t in zip(rng.integers(0,n,m),rng.integers(0,n,m),rng.integers(0,W,m))]
    res=[]
    for m in range(1,6):
        dg=0; df=0; nd=0
        for k in range(400 if m<5 else 150):
            cfg=rand_config(m)
            a=md.edge_moment_general(cfg,GamA); g=md.edge_moment_general(cfg,GamGauge); f=md.edge_moment_general(cfg,GamFlip4)
            dg=max(dg,abs(a-g)/(abs(a)+1e-12)); df=max(df,abs(a-f)); nd+= abs(a-f)>1e-9
        res.append(dict(order=m,max_rel_diff_gauge=dg,max_abs_diff_flip4=df,n_differ_flip4=nd)); print(res[-1])
    print("ILP depth for flip-4 in S={2,4,6}:", md.depth_bfs([2,4,6],[0,1,0]), " gauge pattern", md.gauge_pattern([2,4,6]))
    pd.DataFrame(res).to_csv("data/E7_matrix_gauge_check.csv",index=False)
    # Mixing invariance: isotropic (2,3) mixed by random invertible L
    L=rng.normal(size=(n,n)); 
    gs={2:0.22,3:0.22}
    def mixGam(sgn2):
        def f(k):
            k0=abs(k); val={0:1.0,2:0.22*sgn2,3:0.22}.get(k0,0.0)
            return val*(L@L.T)
        return f
    MA,MB=mixGam(1.0),mixGam(-1.0)
    mres=[]
    for m in range(1,6):
        mx=0; nd=0; N=400 if m<5 else 300
        for k in range(N):
            cfg=rand_config(m,W=7)
            d=abs(md.edge_moment_general(cfg,MA)-md.edge_moment_general(cfg,MB)); mx=max(mx,d); nd+=d>1e-9
        mres.append(dict(order=m,n_configs=N,max_abs_diff=mx,n_differ=nd)); print("mixed",mres[-1])
    pd.DataFrame(mres).to_csv("data/E7_mixing_invariance.csv",index=False)

def MORPH():
    def odd_min_vectors(S,b,D):
        """All z (up to sign) with ||z||_1 = D, sum z p = 0, b.z odd."""
        r=len(S); out=set()
        def rec(i,z,rem):
            if i==r:
                if rem==0 and sum(a*p for a,p in zip(z,S))==0 and sum(bi*a for bi,a in zip(b,z))%2==1:
                    t=tuple(z); n=tuple(-v for v in z)
                    if n not in out: out.add(t)
                return
            for v in range(-rem,rem+1): rec(i+1,z+[v],rem-abs(v))
        rec(0,[],D); return out
    rows=[]; t0=time.time()
    for r in [2,3,4]:
        for S in itertools.combinations(range(1,9),r):
            for b in itertools.product([0,1],repeat=r):
                if md.is_gauge(S,b): 
                    rows.append(dict(S=str(list(S)),b=str(list(b)),r=r,P=max(S),sumS=sum(S),D=np.inf,diversity=0,log10_signal=np.nan,gauge=True)); continue
                D,steps=md.depth_bfs(S,b,True)
                div=len(odd_min_vectors(S,b,D))
                mags=[0.45/r]*r
                gA=md.gamma_scalar({p:m for p,m in zip(S,mags)}); gB=md.gamma_scalar({p:m*(-1)**bi for p,m,bi in zip(S,mags,b)})
                mot=md.cycle_motif(steps)
                dlt=md.edge_moment_isotropic(mot,gA)-md.edge_moment_isotropic(mot,gB) if D<=13 else np.nan
                rows.append(dict(S=str(list(S)),b=str(list(b)),r=r,P=max(S),sumS=sum(S),D=D,diversity=div,log10_signal=np.log10(abs(dlt)) if dlt else np.nan,gauge=False))
    MS=pd.DataFrame(rows); MS.to_csv("data/E_morphospace.csv",index=False)
    print(len(MS), MS.gauge.sum(), round(time.time()-t0,1))
    fin=MS[~MS.gauge]; print(fin.groupby('D').size().to_dict()); print(fin.groupby('r').D.describe())
    # Pareto front: maximise D, minimise P (hidden-ness per support size)
    print(fin.groupby('P').D.max().to_dict())
    print(np.corrcoef(fin.D, fin.log10_signal.fillna(fin.log10_signal.min()))[0,1])

def FIG3():
    def matchings(n):
        if n==0: yield []; return
        idx=list(range(n))
        def rec(rem):
            if not rem: yield []; return
            a=rem[0]
            for k in range(1,len(rem)):
                b=rem[k]; rest=rem[1:k]+rem[k+1:]
                for m in rec(rest): yield [(a,b)]+m
        yield from rec(idx)
    def flipped_counts(factors, S={2,3}, p=2):
        vars_=[]
        for (i,j,t) in factors: vars_+=[(i,t),(j,t)]
        out=[]
        for M in matchings(len(vars_)):
            ok=True; nf=0
            for a,b in M:
                (ca,ta),(cb,tb)=vars_[a],vars_[b]
                lag=abs(ta-tb)
                if ca!=cb or (lag!=0 and lag not in S): ok=False; break
                nf+= (lag==p)
            if ok: out.append(nf)
        return out
    print(len(list(matchings(10))), flipped_counts([(0,2,0),(0,1,2),(1,0,4),(0,1,6),(1,2,3)]))
    rng=np.random.default_rng(9); hist=[]
    pairs=[(i,j) for i in range(3) for j in range(i,3)]
    for m in [2,3,4,5]:
        cnt={}; nmot=0; tried=0
        while nmot<3000 and tried<200000:
            tried+=1
            fac=[(*pairs[rng.integers(len(pairs))],int(rng.integers(0,8))) for _ in range(m)]
            fc=flipped_counts(fac)
            if not fc: continue
            nmot+=1
            for f in fc: cnt[f]=cnt.get(f,0)+1
        for f,c in sorted(cnt.items()): hist.append(dict(order=m,flipped=f,n_matchings=c,n_motifs=nmot))
        print(m,nmot,sorted(cnt.items()))
    pd.DataFrame(hist).to_csv("data/Fig3_matching_parity_census.csv",index=False)

def FIG2():
    # simulation data for the order-statistics figure
    rng=np.random.default_rng(2026)
    stats={"order 2: $E_{ii}(t)E_{ii}(t{+}2)$":[2,-2],"order 3: triangle (1,1,\u22122)":[1,1,-2],"order 4: 4-cycle (2,2,\u22122,\u22122)":[2,2,-2,-2],"order 5: cycle (2,2,2,\u22123,\u22123)":[2,2,2,-3,-3]}
    rows=[]
    for sysname,lags in [("A",lagsA),("B",lagsB)]:
        for rep in range(30):
            X=me.simulate_isotropic(20000,12,lags,rng)
            E,iu=me.edges_from_nodes(X); Xh=me.gauge_lift(E,iu,12)
            d=np.where(iu[0]==iu[1])[0]; D=E[:,d]
            rows.append(dict(system=sysname,rep=rep,stat=list(stats)[0],value=float((D[:-2]*D[2:]).mean())))
            for nm,st in list(stats.items())[1:]:
                rows.append(dict(system=sysname,rep=rep,stat=nm,value=float(me.motif_series(Xh,st).mean())))
    F2=pd.DataFrame(rows); F2.to_csv("data/Fig2_order_statistics.csv",index=False)
    g=F2.groupby(['stat','system']).value.agg(['mean','std']); print(g)
    # exact expectations
    gA=md.gamma_scalar(lagsA); gB=md.gamma_scalar(lagsB)
    for nm,st in list(stats.items())[1:]:
        mot=md.cycle_motif(st); print(nm, md.edge_moment_isotropic(mot,gA), md.edge_moment_isotropic(mot,gB))

ALL = {"E1": E1, "E5": E5, "E2": E2, "E11": E11, "E7": E7, "MORPH": MORPH, "FIG3": FIG3, "FIG2": FIG2}
if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)):
        t0 = time.time(); ALL[k](); print(k, "done", round(time.time() - t0, 1), "s", flush=True)

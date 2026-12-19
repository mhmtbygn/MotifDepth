"""Observation-topology experiments (the observation-topology result): depth on observed-edge graphs and edge-loss curves.
Usage: python code/topology_experiments.py. Outputs data/E9_topology_depth.csv, data/E10_edge_loss_curves.csv,
data/E10_edge_loss_thresholds.csv."""
import os, sys, time, math
import numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md
os.makedirs("data", exist_ok=True)
def make_graph(kind,N,seed):
    r=np.random.default_rng(seed)
    if kind=="Erdős–Rényi": G=nx.gnp_random_graph(N,min(1,6/N),seed=seed)
    elif kind=="Watts–Strogatz": G=nx.connected_watts_strogatz_graph(N,4,0.1,seed=seed)
    elif kind=="Barabási–Albert": G=nx.barabasi_albert_graph(N,2,seed=seed)
    elif kind=="Stochastic block": 
        k=4; sizes=[N//k]*(k-1)+[N-(N//k)*(k-1)]; pin=min(1,8/(N/k)); pout=min(1,1/N)
        G=nx.stochastic_block_model(sizes,[[pin if i==j else pout for j in range(k)] for i in range(k)],seed=seed)
    elif kind=="Ring lattice": G=nx.cycle_graph(N)            # k=1: bipartite for even N
    elif kind=="Cayley C_N(1,2)": G=nx.circulant_graph(N,[1,2])
    elif kind=="Cayley C_N(1,3)": G=nx.circulant_graph(N,[1,3])  # odd generators: bipartite for even N
    elif kind=="Random geometric": G=nx.random_geometric_graph(N,np.sqrt(6/(np.pi*N)),seed=seed)
    elif kind=="Hierarchical modular":
        # two-level hierarchical SBM: 4 modules x 2 submodules
        k=8; sizes=[N//k]*(k-1)+[N-(N//k)*(k-1)]
        P=np.zeros((k,k))
        for i in range(k):
            for j in range(k):
                P[i,j]= min(1,10/(N/k)) if i==j else (min(1,2/N*4) if i//2==j//2 else min(1,0.5/N*4))
        G=nx.stochastic_block_model(sizes,P.tolist(),seed=seed)
    elif kind=="Multilayer (flattened)":
        G1=nx.connected_watts_strogatz_graph(N,4,0.05,seed=seed); G2=nx.gnp_random_graph(N,min(1,3/N),seed=seed+1)
        G=nx.compose(G1,G2)
    elif kind=="Signed network":
        G=nx.gnp_random_graph(N,min(1,6/N),seed=seed)   # signs do not affect observability
    return nx.Graph(G)
def odd_closed_walk_le(A,L):
    M=A.copy(); P=A.copy()
    for k in range(2,L+1):
        P=P@A
        if k%2==1 and np.trace(P)>0.5: return True
    return False
def DG_from_A(A,ell):
    if A.sum()==0: return np.inf
    if ell%2==0: return ell
    return ell if odd_closed_walk_le(A,ell) else ell+1
def edge_list(A): i,j=np.triu_indices_from(A,1); m=A[i,j]>0; return np.c_[i[m],j[m]]
def targeted_fraction(A,ell):
    """Greedy: remove edges with highest participation in odd closed walks of length<=ell until none remain."""
    A=A.copy(); E0=A.sum()/2; removed=0
    while odd_closed_walk_le(A,ell):
        W=np.zeros_like(A); P=A.copy(); 
        for k in range(2,ell+1):
            P=P@A
            if k%2==1: pass
        # participation: closed odd walks of length k through edge (i,j) ~ (A^{k-1})_{ij} A_ij
        Pw=np.linalg.matrix_power(A,2)*A if ell==3 else (np.linalg.matrix_power(A,2)+np.linalg.matrix_power(A,4))*A
        el=edge_list(A); sc=Pw[el[:,0],el[:,1]]
        nrem=max(1,int(0.01*E0)); idx=np.argsort(-sc)[:nrem]
        for a,b in el[idx]: A[a,b]=A[b,a]=0
        removed+=len(idx)
        if A.sum()==0: break
    return removed/E0

def E9():
    kinds=["Erdős–Rényi","Watts–Strogatz","Barabási–Albert","Stochastic block","Ring lattice","Cayley C_N(1,2)","Cayley C_N(1,3)","Random geometric","Hierarchical modular","Multilayer (flattened)","Signed network"]
    rows=[]; t0=time.time()
    for kind in kinds:
        for N in [14,22,32,64,128,256,512]:
            G=make_graph(kind,N,1); A=nx.to_numpy_array(G)
            og=md.odd_girth({u:set(G[u]) for u in G}) if N<=128 else (3 if np.trace(A@A@A)>0 else (5 if odd_closed_walk_le(A,5) else np.nan))
            rows.append(dict(topology=kind,N=N,edges=G.number_of_edges(),density=nx.density(G),bipartite=nx.is_bipartite(G),odd_girth=og,
                             D_l3=DG_from_A(A,3),D_l5=DG_from_A(A,5),D_l4=DG_from_A(A,4)))
    TOP=pd.DataFrame(rows); TOP.to_csv("data/E9_topology_depth.csv",index=False)
    print(TOP.pivot(index='topology',columns='N',values='D_l5')); print(TOP.pivot(index='topology',columns='N',values='D_l3')); print(round(time.time()-t0,1))

def E10():
    rng=np.random.default_rng(5); fr=np.linspace(0,0.98,25); curves=[]; targ=[]
    t0=time.time()
    for kind in ["Erdős–Rényi","Watts–Strogatz","Barabási–Albert","Stochastic block","Random geometric","Hierarchical modular","Cayley C_N(1,2)","Multilayer (flattened)"]:
        for N in [64,256]:
            for ell in [3,5]:
                for rep in range(10):
                    G=make_graph(kind,N,100+rep); A=nx.to_numpy_array(G); el=edge_list(A); perm=rng.permutation(len(el))
                    for f in fr:
                        B=A.copy(); k=int(round(f*len(el)))
                        for a,b in el[perm[:k]]: B[a,b]=B[b,a]=0
                        D=DG_from_A(B,ell)
                        curves.append(dict(topology=kind,N=N,ell=ell,rep=rep,frac=f,D=D))
                    if rep<3: targ.append(dict(topology=kind,N=N,ell=ell,rep=rep,targeted_frac=targeted_fraction(A,ell)))
        print(kind, round(time.time()-t0,1))
    CV=pd.DataFrame(curves); TG=pd.DataFrame(targ)
    # random threshold: smallest fraction where D>ell
    thr=CV.assign(up=CV.D>CV.ell).groupby(['topology','N','ell','rep']).apply(lambda d: d.loc[d.up,'frac'].min() if d.up.any() else np.nan).rename('random_frac').reset_index()
    SUM=thr.groupby(['topology','N','ell']).random_frac.agg(['mean','std']).join(TG.groupby(['topology','N','ell']).targeted_frac.agg(['mean','std']),lsuffix='_random',rsuffix='_targeted')
    print(SUM.round(3))
    CV.to_csv("data/E10_edge_loss_curves.csv",index=False); SUM.reset_index().to_csv("data/E10_edge_loss_thresholds.csv",index=False)

if __name__ == "__main__":
    E9(); E10()

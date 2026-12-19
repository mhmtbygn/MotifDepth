"""Runtime scaling: edge construction, gauge lift, order-5 signature and support detection
against the number of channels and the recording length, and the exact depth search (BFS against integer
programming) against the largest lag. Output: data/E12_runtime.csv"""
import sys, os, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md, motifdepth_estimation as me

lagsA = {2: 0.24, 3: 0.24}

def lift(X):
    E, iu = me.edges_from_nodes(X); return me.gauge_lift(E, iu, X.shape[1])

if __name__ == "__main__":
    rows = []; t0 = time.time(); rng = np.random.default_rng(3)
    # untimed warm-up, so that first-call costs (imports, caches) do not enter the first timed row
    Xw = me.simulate_isotropic(2000, 14, lagsA, np.random.default_rng(0)); Ew, iw = me.edges_from_nodes(Xw)
    Xhw = me.gauge_lift(Ew, iw, 14); me.motif_series(Xhw, [2, 2, 2, -3, -3]); me.detect_support(Xhw, 12); md.depth_bfs([2, 3], [1, 0])
    for n in [14, 22, 32, 64, 128, 256, 512]:
        T = 4000
        X = me.simulate_isotropic(T, n, lagsA, rng)
        t1 = time.perf_counter(); E, iu = me.edges_from_nodes(X); te = time.perf_counter() - t1
        t1 = time.perf_counter(); Xh = me.gauge_lift(E, iu, n); tl = time.perf_counter() - t1
        t1 = time.perf_counter(); y = me.motif_series(Xh, [2, 2, 2, -3, -3]); tm = time.perf_counter() - t1
        t1 = time.perf_counter(); S, _, _ = me.detect_support(Xh, 12); ts = time.perf_counter() - t1
        t1 = time.perf_counter(); md.depth_bfs([2, 3], [1, 0]); tb = time.perf_counter() - t1
        rows.append(dict(kind="channels", n=n, T=T, edges=n * (n + 1) // 2, t_edges=te, t_gauge_lift=tl, t_motif=tm, t_support=ts, t_bfs=tb))
        print("runtime n", n, round(time.time() - t0, 1), flush=True)
    for T in [2000, 5000, 10000, 20000, 50000, 100000]:
        X = me.simulate_isotropic(T, 12, lagsA, rng); Xh = lift(X)
        t1 = time.perf_counter(); me.motif_series(Xh, [2, 2, 2, -3, -3]); tm = time.perf_counter() - t1
        rows.append(dict(kind="length", n=12, T=T, t_motif=tm))
    for P in [4, 8, 16, 32, 64, 128, 256, 512, 1024]:
        for r in [2, 4, 8]:
            if r > P: continue
            rr = np.random.default_rng(P * 10 + r)
            for rep in range(5):
                S = sorted(rr.choice(np.arange(1, P + 1), size=r, replace=False).tolist())
                if P not in S: S[-1] = P
                b = rr.integers(0, 2, size=r).tolist(); b[0] = 1 - md.gauge_pattern(S)[0] if md.is_gauge(S, b) else b[0]
                t1 = time.perf_counter(); D1 = md.depth_bfs(S, b); tb = time.perf_counter() - t1
                if P <= 256:
                    t1 = time.perf_counter(); D2 = md.depth_ilp(S, b); ti = time.perf_counter() - t1
                else: D2, ti = np.nan, np.nan
                rows.append(dict(kind="lattice", P=P, r=r, rep=rep, D_bfs=D1, D_ilp=D2, t_bfs=tb, t_ilp=ti))
    pd.DataFrame(rows).to_csv("data/E12_runtime.csv", index=False); print("runtime done", round(time.time() - t0, 1), flush=True)

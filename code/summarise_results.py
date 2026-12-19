"""Collect the numbers of the exact experiments (lattice depth, exhaustive moments, gauge and mixing checks, topology,
morphospace, runtime) used in the summaries from the result files."""
import json, math, numpy as np, pandas as pd

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; den = 1 + z ** 2 / n; c = (p + z ** 2 / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h

def rate(s):
    k = int((s < 0.05).sum()); n = int(len(s)); lo, hi = wilson(k, n); return k, n, k / n if n else float("nan"), lo, hi

def summarise():
    R = {}
    E1 = pd.read_csv("data/E1_two_lag_grid.csv"); E2 = pd.read_csv("data/E2_general_supports.csv")
    R["n_two_lag"] = len(E1); R["n_two_lag_inf"] = int(np.isinf(E1.D_bfs).sum())
    R["two_lag_agree"] = int(((E1.D_formula == E1.D_bfs) & (E1.D_bfs == E1.D_ilp) & (E1.D_ilp == E1.D_brute)).sum())
    R["n_random_supports"] = len(E2); fin = np.isfinite(E2.D_bfs)
    R["rand_agree_ilp"] = int((E2.D_bfs == E2.D_ilp).sum()); R["rand_brute_n"] = int((E2.r <= 4).sum())
    R["rand_agree_brute"] = int(((E2.D_bfs == E2.D_brute) & (E2.r <= 4)).sum()); R["rand_inf"] = int((~fin).sum())
    R["rand_pair_strict"] = int((E2.D_bfs[fin] < E2.pair[fin]).sum()); R["rand_fin"] = int(fin.sum())
    R["t_bfs_ms"] = float(E2.t_bfs.median() * 1e3); R["t_ilp_ms"] = float(E2.t_ilp.median() * 1e3)
    R["t_brute_r4_ms"] = float(E2[E2.r == 4].t_brute.median() * 1e3)
    W1 = pd.read_csv("data/E1_designed_motif_wick.csv"); W2 = pd.read_csv("data/E2_designed_motif_wick.csv")
    R["n_wick_two"] = len(W1); R["n_wick_gen"] = len(W2); R["min_wick_two"] = float(W1["diff"].abs().min())
    EX = pd.read_csv("data/E5_exhaustive_lower_order.csv")
    R["ex"] = EX.to_dict("records")
    R["ex_total_lower"] = int(EX[((EX.p == 2) & (EX.order <= 4)) | ((EX.p == 1) & (EX.order <= 3)) | ((EX.p == 3))].n_moments.sum())
    DM = pd.read_csv("data/E2_Dmax_vs_P.csv"); R["dmax_cases"] = int(DM.n_cases.sum()); R["dmax_Pmax"] = int(DM.P.max())
    G = pd.read_csv("data/E7_matrix_gauge_check.csv"); Mi = pd.read_csv("data/E7_mixing_invariance.csv")
    R["gauge_maxrel"] = float(G.max_rel_diff_gauge.max()); R["flip4_first_order"] = int(G[G.max_abs_diff_flip4 > 0].order.min())
    R["mix_first_order"] = int(Mi[Mi.max_abs_diff > 0].order.min())
    MS = pd.read_csv("data/E_morphospace.csv"); F = MS[~MS.gauge]
    ok = np.isfinite(F.log10_signal); sl, ic = np.polyfit(F.D[ok], F.log10_signal[ok], 1)
    R["morph_n"] = len(MS); R["morph_gauge"] = int(MS.gauge.sum()); R["morph_slope"] = float(sl)
    R["morph_corr"] = float(np.corrcoef(F.D[ok], F.log10_signal[ok])[0, 1])
    R["gauge_share"] = {int(r): float(MS[MS.r == r].gauge.mean()) for r in [2, 3, 4]}
    R["morph_D_counts"] = {str(int(k)): int(v) for k, v in F.D.value_counts().sort_index().items()}
    TOP = pd.read_csv("data/E9_topology_depth.csv"); R["top_n"] = len(TOP)
    R["top_bipartite"] = sorted(TOP[TOP.bipartite].topology.unique().tolist())
    TH = pd.read_csv("data/E10_edge_loss_thresholds.csv"); R["edge_loss"] = TH.to_dict("records")
    s = TH[(TH.N == 256) & (TH.ell == 5)]
    R["rand_thr_range"] = (float(s.mean_random.min()), float(s.mean_random.max())); R["targ_thr_range"] = (float(s.mean_targeted.min()), float(s.mean_targeted.max()))
    try:
        RT = pd.read_csv("data/E12_runtime.csv"); R["rt"] = RT.to_dict("records")
    except FileNotFoundError:
        R["rt"] = []
    return R

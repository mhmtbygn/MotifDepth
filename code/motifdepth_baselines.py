
import numpy as np, itertools, math
import motifdepth_core as md, motifdepth_estimation as me
from scipy.stats import t as tdist

NB = 40
def blockify(y):
    """y: T x F -> NB x F block means."""
    T = y.shape[0]; B = T // NB
    return y[:NB * B].reshape(NB, B, -1).mean(1)

def offdiag_idx(n):
    iu = np.triu_indices(n); return np.where(iu[0] != iu[1])[0], iu

# ---------------- edge-only families (input: E, iu, n; Xh = gauge lift of E) ----------------
def f_edge_mean(E, iu, n, Xh):                       # aperture 1
    return blockify(E)
def f_efc(E, iu, n, Xh):                             # Faskowitz eFC, aperture 1
    od, _ = offdiag_idx(n); Z = (E[:, od] - E[:, od].mean(0)) / E[:, od].std(0)
    pairs = [(a, b) for a, b in itertools.combinations(range(len(od)), 2)
             if len({iu[0][od[a]], iu[1][od[a]]} & {iu[0][od[b]], iu[1][od[b]]}) == 1]
    A = np.array([p[0] for p in pairs]); B = np.array([p[1] for p in pairs])
    return blockify(Z[:, A] * Z[:, B])
def f_lag_edge(E, iu, n, Xh, K=6):                   # edge time-series autocovariance, aperture 2
    Z = E - E.mean(0); T = len(Z); out = []
    for k in range(1, K + 1): out.append(Z[:T - K] * Z[k:T - K + k])
    return blockify(np.concatenate(out, 1))
def f_rss(E, iu, n, Xh, K=6):                        # co-fluctuation amplitude (Esfahlani), aperture 2
    od, _ = offdiag_idx(n); Z = (E[:, od] - E[:, od].mean(0)) / E[:, od].std(0)
    r = np.sqrt((Z ** 2).sum(1)); r = r - r.mean(); T = len(r)
    cols = [r[:T - K] ** 2] + [r[:T - K] * r[k:T - K + k] for k in range(1, K + 1)]
    return blockify(np.stack(cols, 1))
def _diag(E, iu, n):
    d = np.where(iu[0] == iu[1])[0]; D = E[:, d]; return D - D.mean(0)
def f_edge_bisp(E, iu, n, Xh, K=6):                  # third-order edge cumulants / bispectrum (lag domain), aperture 3
    D = _diag(E, iu, n); T = len(D); cols = []
    for k1 in range(1, K + 1):
        for k2 in range(k1 + 1, K + 1):
            cols.append((D[:T - K] * D[k1:T - K + k1] * D[k2:T - K + k2]).mean(1))
    # triangle edge products over distinct channel triples via gauge-lifted nodes (aperture 3)
    for k1 in range(1, K + 1):
        for k2 in range(k1 + 1, K + 1):
            cols.append(me.motif_series(Xh, [k1, k2 - k1, -k2])[:T - K])
    return blockify(np.stack(cols, 1))
def f_edge_trisp(E, iu, n, Xh, K=6):                 # fourth-order edge cumulants / trispectrum (lag domain), aperture 4
    D = _diag(E, iu, n); T = len(D); cols = []
    for k1, k2, k3 in itertools.combinations(range(1, K + 1), 3):
        cols.append((D[:T - K] * D[k1:T - K + k1] * D[k2:T - K + k2] * D[k3:T - K + k3]).mean(1))
        cols.append(me.motif_series(Xh, [k1, k2 - k1, k3 - k2, -k3])[:T - K])
    return blockify(np.stack(cols, 1))
def f_graph_spec(E, iu, n, Xh, K=3):                 # spectra of lagged eFC matrices (aperture 2)
    od, _ = offdiag_idx(n); Z = (E[:, od] - E[:, od].mean(0)) / E[:, od].std(0)
    T = len(Z); Bk = T // NB; feats = []
    for b in range(NB):
        seg = Z[b * Bk:(b + 1) * Bk]; row = []
        for k in range(0, K + 1):
            C = seg[:Bk - k].T @ seg[k:] / (Bk - k); C = (C + C.T) / 2
            ev = np.linalg.eigvalsh(C); row += list(ev[-5:])
        feats.append(row)
    return np.array(feats)
def f_graphlet(E, iu, n, Xh, q=0.9):                 # graphlet degree signature of thresholded instantaneous graphs, aperture 1
    od, _ = offdiag_idx(n); Z = E[:, od]; thr = np.quantile(Z, q)
    Aadj = np.zeros((len(Z), n, n)); I, J = iu[0][od], iu[1][od]
    Bn = (Z > thr).astype(float); Aadj[:, I, J] = Bn; Aadj[:, J, I] = Bn
    deg = Aadj.sum(2); A2 = Aadj @ Aadj; tri = np.einsum('tij,tji->ti', A2, Aadj) / 2
    paths = deg * (deg - 1) / 2 - tri
    return blockify(np.concatenate([deg, paths, tri], 1))
def f_temporal_motif(E, iu, n, Xh, q=0.9, K=6):     # thresholded temporal triangle motifs (Paranjape-type), aperture <=3
    od, _ = offdiag_idx(n); Z = E[:, od]; thr = np.quantile(Z, q)
    Bn = (Z > thr).astype(float); T = len(Bn)
    M = np.zeros((T, n, n)); I, J = iu[0][od], iu[1][od]; M[:, I, J] = Bn; M[:, J, I] = Bn
    cols = []
    for d1 in range(0, K + 1, 2):
        for d2 in range(d1, K + 1, 2):
            P = np.einsum('tij,tjk->tik', M[:T - K], M[d1:T - K + d1])
            cols.append(np.einsum('tik,tki->t', P, M[d2:T - K + d2]))
    return blockify(np.stack(cols, 1))
def make_random_motifs(rng, nm=20, m=5, W=6):
    out = []
    while len(out) < nm:
        steps = list(rng.integers(-W, W + 1, size=m - 1)); steps.append(-sum(steps))
        if abs(steps[-1]) > W or 0 in steps: continue
        out.append(steps)
    return out
def f_motif_set(walks):
    def f(E, iu, n, Xh):
        span = max(max(md.walk_times(s)) - min(md.walk_times(s)) for s in walks)
        T = Xh.shape[0]; cols = [me.motif_series(Xh, s)[:T - span] for s in walks]
        return blockify(np.stack(cols, 1))
    return f

# ---------------- node-access families (input X) ----------------
def g_pearson(X):
    Z = (X - X.mean(0)) / X.std(0); n = X.shape[1]; i, j = np.triu_indices(n, 1)
    return blockify(Z[:, i] * Z[:, j])
def g_lagcorr(X, K=6):
    Z = (X - X.mean(0)) / X.std(0); T = len(Z)
    return blockify(np.concatenate([Z[:T - K] * Z[k:T - K + k] for k in range(1, K + 1)], 1))
def g_partial(X):
    Bk = len(X) // NB; n = X.shape[1]; i, j = np.triu_indices(n, 1); out = []
    for b in range(NB):
        P = np.linalg.inv(np.cov(X[b * Bk:(b + 1) * Bk].T)); d = np.sqrt(np.diag(P))
        out.append((-P / np.outer(d, d))[i, j])
    return np.array(out)
def g_bisp(X, K=6):
    Z = X - X.mean(0); T = len(Z); cols = []
    for k1 in range(0, K + 1):
        for k2 in range(k1, K + 1):
            cols.append((Z[:T - K] * Z[k1:T - K + k1] * Z[k2:T - K + k2]).mean(1))
    return blockify(np.stack(cols, 1))
def g_trisp(X, K=6):
    Z = X - X.mean(0); T = len(Z); cols = []
    for k1, k2, k3 in itertools.combinations_with_replacement(range(0, K + 1), 3):
        g = lambda k: (Z[:T - K] * Z[k:T - K + k]).mean(1)
        m4 = (Z[:T - K] * Z[k1:T - K + k1] * Z[k2:T - K + k2] * Z[k3:T - K + k3]).mean(1)
        cols.append(m4)   # raw fourth moments by lag (cumulant correction cancels in A-vs-B differences of pair covariances only partially)
    return blockify(np.stack(cols, 1))

def two_sample_p(FA, FB):
    """Welch t across blocks per feature; Bonferroni over features; returns adjusted p and n_features."""
    mA, mB = FA.mean(0), FB.mean(0); vA, vB = FA.var(0, ddof=1), FB.var(0, ddof=1)
    nA, nB = len(FA), len(FB); se = np.sqrt(vA / nA + vB / nB) + 1e-300
    t = (mA - mB) / se
    dfree = (vA / nA + vB / nB) ** 2 / ((vA / nA) ** 2 / (nA - 1) + (vB / nB) ** 2 / (nB - 1) + 1e-300)
    p = 2 * tdist.sf(np.abs(t), np.maximum(dfree, 1))
    F = FA.shape[1]
    return min(1.0, p.min() * F), F, float(np.abs(t).max())

# ---------------- eFC over all edge pairs and cumulant-corrected edge trispectrum ----------------
def f_efc_full(E, iu, n, Xh):
    """Edge functional connectivity over ALL pairs of off-diagonal edges (Faskowitz et al. 2020): block-wise
    correlation of z-scored edge time series, upper triangle of the eFC matrix (aperture 1)."""
    od, _ = offdiag_idx(n); Z = E[:, od]; Z = (Z - Z.mean(0)) / Z.std(0)
    T = Z.shape[0]; B = T // NB; iu2 = np.triu_indices(Z.shape[1], 1); out = []
    for b in range(NB):
        s = Z[b * B:(b + 1) * B]; C = s.T @ s / B; out.append(C[iu2])
    return np.array(out)

def f_edge_trisp_cum(E, iu, n, Xh, K=6):
    """Fourth-order joint cumulants of diagonal edge series in the lag domain (trispectrum up to Fourier
    transform): kappa(k1,k2,k3) = m4 - (c(k1)c(k3-k2) + c(k2)c(k3-k1) + c(k3)c(k2-k1)), computed block-wise on
    centred series and averaged over channels (aperture 4)."""
    D = _diag(E, iu, n); D = D - D.mean(0); T = len(D); B = T // NB; out = []
    combos = list(itertools.combinations(range(1, K + 1), 3))
    for b in range(NB):
        s = D[b * B:(b + 1) * B]; L = len(s) - K
        c = {k: (s[:L] * s[k:L + k]).mean(0) for k in range(0, K + 1)}
        row = []
        for k1, k2, k3 in combos:
            m4 = (s[:L] * s[k1:L + k1] * s[k2:L + k2] * s[k3:L + k3]).mean(0)
            row.append((m4 - (c[k1] * c[k3 - k2] + c[k2] * c[k3 - k1] + c[k3] * c[k2 - k1])).mean())
        out.append(row)
    return np.array(out)

# ---------------- stronger baselines: matched-support exhaustive search and cumulant-based adaptive order selection
def all_orderings(z, S, cap=50):
    """Closed walks realising the lattice vector z with distinct instants, up to cyclic rotation and reversal,
    enumerated by depth-first search over the multiset of steps (at most `cap` walks per vector)."""
    from collections import Counter
    cnt = Counter([p for p, zi in zip(S, z) for _ in range(max(zi, 0))] + [-p for p, zi in zip(S, z) for _ in range(max(-zi, 0))])
    L = sum(cnt.values()); seen = set(); out = []
    def canon(s):
        forms = [tuple(s[i:] + s[:i]) for i in range(L)] + [tuple([-v for v in (s[::-1])[i:] + (s[::-1])[:i]]) for i in range(L)]
        return min(forms)
    def rec(seq, pos, visited):
        if len(out) >= cap: return
        if len(seq) == L:
            if pos == 0:
                key = canon(seq)
                if key not in seen: seen.add(key); out.append(list(seq))
            return
        for s in sorted(cnt):
            if cnt[s] == 0: continue
            nxt = pos + s; last = len(seq) == L - 1
            if not last and nxt in visited: continue                 # instants must stay distinct (the last step closes the walk)
            cnt[s] -= 1; seq.append(s)
            if not last: visited.add(nxt)
            rec(seq, nxt, visited)
            if not last: visited.discard(nxt)
            seq.pop(); cnt[s] += 1
    rec([], 0, {0})
    return sorted(out)

def matched_exhaustive_p(EA, EB, iu, n, max_motifs=300, nb=NB):
    """Matched-support exhaustive cycle search: the support is detected from the pooled recordings with the same
    label-blind detector as MotifDepth, and every distinct ordering of every relation-lattice vector with
    3 <= ||z||_1 <= 2 max(S) - 1 is tested as a coloured cycle (up to max_motifs motifs), with the same blocks,
    the same whitening and Bonferroni control at the full level alpha. Returns (p, number of motifs, support)."""
    import motifdepth_procedure as mdp
    W = mdp.whitening_matrix(EA, EB, iu, n); XA, XB = mdp.lift(EA, iu, n, W), mdp.lift(EB, iu, n, W)
    S = mdp.detect_support_lift([XA, XB])
    if len(S) < 2: return 1.0, 0, S
    walks, _ = mdp.lattice_walks(S, 2 * max(S) - 1, 10 ** 6); motifs = []
    for L, z, st in walks:
        for s in all_orderings(list(z), S):
            motifs.append(s)
            if len(motifs) >= max_motifs: break
        if len(motifs) >= max_motifs: break
    YA = [me.motif_series(XA, s) for s in motifs]; YB = [me.motif_series(XB, s) for s in motifs]
    LA = min(len(y) for y in YA); LB = min(len(y) for y in YB)
    FA = mdp.blocks(np.stack([y[:LA] for y in YA], 1), nb); FB = mdp.blocks(np.stack([y[:LB] for y in YB], 1), nb)
    p, F, _ = two_sample_p(FA, FB)
    return p, F, S

def _set_partitions(items):
    if not items: yield []; return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        for i in range(len(part)): yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part

def cumulant_features(E, iu, n, Xh, order, W=6, nb=NB):
    """Joint cumulants of order m of the centred squared signals y_i(t) = E_ii(t) - mean at every lag configuration
    0 = tau_1 < ... < tau_m <= W, block-wise and averaged over channels (moment-to-cumulant formula over set
    partitions without singletons)."""
    D = _diag(E, iu, n); T = len(D); L = T - W; B = L // nb
    confs = [(0,) + c for c in itertools.combinations(range(1, W + 1), order - 1)]
    parts = [p for p in _set_partitions(list(range(order))) if all(len(b) >= 2 for b in p)]
    from math import factorial
    feats = np.zeros((nb, len(confs)))
    for ci, tau in enumerate(confs):
        Ys = [D[t:t + L][:nb * B].reshape(nb, B, n) for t in tau]
        mom = {}
        def m(sub):
            key = tuple(sub)
            if key not in mom:
                pr = np.ones((nb, B, n))
                for i in sub: pr = pr * Ys[i]
                mom[key] = pr.mean(1)
            return mom[key]
        kap = np.zeros((nb, n))
        for p in parts:
            k = len(p); term = ((-1) ** (k - 1)) * factorial(k - 1)
            prod = np.ones((nb, n))
            for blk in p: prod = prod * m(blk)
            kap += term * prod
        feats[:, ci] = kap.mean(1)
    return feats

def cumulant_adaptive_p(EA, EB, iu, n, XhA=None, XhB=None, orders=(2, 3, 4, 5), W=6):
    """Cumulant-based adaptive order selection: orders 2..5 are tested in sequence, each with alpha / len(orders)
    and Bonferroni over its lag configurations; the selected order is the first rejected one.
    Returns (p overall, selected order or None, per-order p values)."""
    ps = []
    for m in orders:
        FA = cumulant_features(EA, iu, n, XhA, m, W); FB = cumulant_features(EB, iu, n, XhB, m, W)
        ps.append(two_sample_p(FA, FB)[0])
    padj = [min(1.0, p * len(orders)) for p in ps]
    sel = next((m for m, p in zip(orders, padj) if p < 0.05), None)
    return min(padj), sel, ps

def g_trisp_cum(X, K=6):
    """Node trispectrum (lag domain): fourth-order joint cumulants of the node signals, block-wise (node access)."""
    Z = X - X.mean(0); T = len(Z); Bk = T // NB; out = []
    combos = list(itertools.combinations_with_replacement(range(0, K + 1), 3))
    for b in range(NB):
        s = Z[b * Bk:(b + 1) * Bk]; L = len(s) - K
        c = {k: (s[:L] * s[k:L + k]).mean() for k in range(0, K + 1)}
        row = []
        for k1, k2, k3 in combos:
            m4 = (s[:L] * s[k1:L + k1] * s[k2:L + k2] * s[k3:L + k3]).mean()
            row.append(m4 - (c[k1] * c[k3 - k2] + c[k2] * c[k3 - k1] + c[k3] * c[k2 - k1]))
        out.append(row)
    return np.array(out)

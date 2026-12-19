"""MotifDepth estimation procedure: ordered testing (order 1, complete order 2, parity-lattice orders 3..L), pooled or
cross-fitted support selection, Welch-Satterthwaite block tests or block-permutation max-|t| tests, weighted
Bonferroni (or Holm) control across orders, and a three-way outcome
(distinguishable / gauge-equivalent (oracle only) / unresolved with a stated reason). Every call can return a decision
certificate that verify_certificate.py re-derives without importing this module.

Inputs are edge time series only: E (T x n(n+1)/2, diagonal included unless diag=False) and the index pair iu.
Lag convention (lag convention): Gamma_k = E[x(t+k) x(t)^T], Gamma_{-k} = Gamma_k^T.
"""
import itertools, math
import numpy as np
from scipy.stats import t as tdist, norm
import motifdepth_core as md
import motifdepth_estimation as me

NB_DEFAULT = 40
PROJ_R = 8                 # generic projection pairs per lag in the order-2 family
PERM_B = 999               # permutations of block labels in the permutation test
_FAMILY_CACHE = {}         # order-1 and order-2 results of the most recent arrays, keyed by a hash of their contents
_SELECT_CACHE = {}         # whitened lifted signals and detected support of the most recent arrays, keyed by content

def _content_key(a):
    """SHA-1 of an array's shape, dtype and bytes: the caches return a stored result only for identical contents."""
    import hashlib
    a = np.ascontiguousarray(a); h = hashlib.sha1(repr((a.shape, a.dtype.str)).encode()); h.update(a.data)
    return h.hexdigest()

# ----------------------------------------------------------------------------- simulation (general matrix lags)
def simulate_matrix(T, Gam0, lags, rng, circular=False):
    """Exact (circulant) sampling of a stationary Gaussian process with Gamma_0 = Gam0 and
    Gamma_k = lags[k] (Gamma_k = E[x(t+k) x(t)^T]), Gamma_{-k} = Gamma_k^T. A circular record of length
    N = T + 2P + 1 (P = largest lag) is drawn and its first T samples are returned, so the retained record has the
    exact non-circular covariance; circular=True returns the circular record of length T (archived protocol).
    Returns T x n."""
    n = Gam0.shape[0]; T = int(T); P = max([int(k) for k in lags] + [0]); N = T if circular else T + 2 * P + 1
    w = 2 * np.pi * np.arange(N) / N
    F = np.broadcast_to(Gam0.astype(complex), (N, n, n)).copy()
    for k, G in lags.items():
        F += G[None] * np.exp(-1j * k * w)[:, None, None] + G.T[None] * np.exp(1j * k * w)[:, None, None]
    F = 0.5 * (F + np.conj(np.transpose(F, (0, 2, 1))))
    ev, U = np.linalg.eigh(F)
    if ev.min() < -1e-10: raise ValueError("spectral density not positive semidefinite")
    H = U * np.sqrt(np.maximum(ev, 0))[:, None, :] @ np.conj(np.transpose(U, (0, 2, 1)))
    Z = rng.standard_normal((N, n)); Zf = np.fft.fft(Z, axis=0)
    X = np.fft.ifft(np.einsum('wij,wj->wi', H, Zf), axis=0)
    return X.real[:T]

def sign_family(lagsA, S, b):
    return {k: ((-1) ** b[S.index(k)]) * G if k in S else G for k, G in lagsA.items()}

# ----------------------------------------------------------------------------- statistics
def blocks(Y, nb=NB_DEFAULT):
    """Non-overlapping block means of a (T x m) array (or 1-D); missing values (NaN) are ignored."""
    Y = np.asarray(Y); T = Y.shape[0]; B = T // nb
    Yc = Y[:nb * B]
    if np.isfinite(Yc).all(): return Yc.reshape(nb, B, *Y.shape[1:]).mean(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(Y[:nb * B].reshape(nb, B, *Y.shape[1:]), 1)

def welch(FA, FB):
    """Welch t test with Welch-Satterthwaite degrees of freedom, per column. Returns t, df, two-sided p, d."""
    FA = np.atleast_2d(FA.T).T; FB = np.atleast_2d(FB.T).T
    nA, nB = len(FA), len(FB)
    mA, mB = FA.mean(0), FB.mean(0); vA, vB = FA.var(0, ddof=1), FB.var(0, ddof=1)
    sA, sB = vA / nA, vB / nB; se = np.sqrt(sA + sB) + 1e-300
    t = (mA - mB) / se
    df = (sA + sB) ** 2 / (sA ** 2 / (nA - 1) + sB ** 2 / (nB - 1) + 1e-300)
    p = 2 * tdist.sf(np.abs(t), np.maximum(df, 1.0))
    d = (mA - mB) / np.sqrt(0.5 * (vA + vB) + 1e-300)
    # a feature that is constant in every block of both recordings up to rounding (for example the squared signal of
    # segments scaled to unit variance) carries no information: it is given t = 0, p = 1 and d = 0
    sd = np.sqrt(0.5 * (vA + vB)); flat = sd <= 1e-9 * (np.maximum(np.abs(mA), np.abs(mB)) + sd)
    if np.any(flat): t, p, d = np.where(flat, 0.0, t), np.where(flat, 1.0, p), np.where(flat, 0.0, d)
    return t, df, p, d

def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

def perm_maxt(FA, FB, B=PERM_B, seed=0):
    """Block-permutation test with the single-step max-|t| adjustment. The 2*nb block means of a family are pooled,
    the A/B labels are permuted B times, and each feature receives p_j = (1 + #{max_k |t*_k| >= |t_j|}) / (B + 1),
    which controls the family-wise error within the family for exchangeable blocks.
    Returns (t, adjusted p, effect d) per column."""
    FA = np.atleast_2d(FA.T).T; FB = np.atleast_2d(FB.T).T
    t_obs, _, _, d = welch(FA, FB)
    Z = np.vstack([FA, FB]); ok = np.isfinite(Z).all(1); Z = Z[ok]
    nA = int(ok[:len(FA)].sum()); N = len(Z); nB = N - nA
    Z = Z - Z.mean(0)
    rng = np.random.default_rng(seed); maxs = np.empty(B); tot = Z.sum(0); tot2 = (Z ** 2).sum(0); done = 0
    while done < B:
        c = min(100, B - done)
        idx = np.argsort(rng.random((c, N)), axis=1)[:, :nA]
        L = np.zeros((c, N)); L[np.arange(c)[:, None], idx] = 1.0
        sA = L @ Z; sA2 = L @ (Z ** 2); sB = tot - sA; sB2 = tot2 - sA2
        mA = sA / nA; mB = sB / nB
        vA = (sA2 - nA * mA ** 2) / (nA - 1); vB = (sB2 - nB * mB ** 2) / (nB - 1)
        tt = (mA - mB) / np.sqrt(np.maximum(vA / nA + vB / nB, 1e-300))
        maxs[done:done + c] = np.abs(tt).max(1); done += c
    p_adj = (1 + (maxs[None, :] >= np.abs(t_obs)[:, None] - 1e-12).sum(1)) / (B + 1)
    return t_obs, p_adj, d

def family_test(FA, FB, test="welch", seed=0):
    """Family-level test. Returns (family p, per-feature adjusted p, per-feature d, per-feature raw p, t, df).
    welch: Bonferroni over features; perm: block-permutation max-|t|."""
    if test == "perm":
        t, padj, d = perm_maxt(FA, FB, seed=seed)
        return float(padj.min()), padj, d, padj, t, np.full_like(t, np.nan)
    t, df, p, d = welch(FA, FB); padj = np.minimum(1.0, p * len(p))
    return float(padj.min()), padj, d, p, t, df

# ----------------------------------------------------------------------------- order 1 and order 2 families
def order1_features(E, nb):
    return blocks(E, nb)                                      # block means of every edge: Gamma_0

def projection_pairs(n, R=PROJ_R, seed=20261218):
    """R fixed pairs (u_r, v_r) of unit vectors, drawn once from a seed that does not depend on the data."""
    rng = np.random.default_rng(seed + 1009 * n)
    U = rng.standard_normal((R, n)); V = rng.standard_normal((R, n))
    return U / np.linalg.norm(U, axis=1, keepdims=True), V / np.linalg.norm(V, axis=1, keepdims=True)

def edge_quadratic(E, iu, U):
    """f_u(t) = sum_e c_e(u) E_e(t) with c = u_i^2 on diagonal and 2 u_i u_j on off-diagonal edges (u'E(t)u when the
    diagonal is observed). U: R x n. Instants with a missing edge are missing. Returns T x R."""
    C = U[:, iu[0]] * U[:, iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)[None, :]
    bad = ~np.isfinite(E).all(1)
    if not bad.any(): return E @ C.T
    Fq = np.where(bad[:, None], 0.0, np.nan_to_num(E)) @ C.T
    Fq[bad] = np.nan
    return Fq

def _block_cross(Y, Z, k, Lc, nb, complete=False):
    """Block means over t of Y(t+k)_i Z(t)_j for all (i, j): (nb, p, q). Missing values are ignored."""
    a = Y[k:k + Lc]; b = Z[:Lc]; B = Lc // nb
    a = a[:nb * B].reshape(nb, B, -1); b = b[:nb * B].reshape(nb, B, -1)
    if complete: return np.einsum('bti,btj->bij', a, b) / B
    va = np.isfinite(a).astype(float); vb = np.isfinite(b).astype(float)
    s = np.einsum('bti,btj->bij', np.nan_to_num(a), np.nan_to_num(b))
    c = np.einsum('bti,btj->bij', va, vb)
    with np.errstate(all="ignore"): return s / c

def order2_features(E, iu, K, nb, R=PROJ_R, return_labels=False, include_zero=True):
    """Compressed gauge-invariant order-2 covariance family, lags 0..K by default (legacy 1..K):
      (a) with diagonal edges: lagged cross-covariances Cov(E_ii(t+k), E_jj(t)) for every ordered pair (i, j),
          equal to 2 (Gamma_k)_{ij}^2 for Gaussian processes (all entries of |Gamma_k|);
      (b) the lagged autocovariance of the mean off-diagonal edge (when off-diagonal edges are observed);
      (c) R generic projection pairs: Cov(f_u(t+k), f_v(t)) with f_u = sum_e c_e(u) E_e, a polynomial in (u, v)
          whose coefficients are all lag-k order-2 edge moments, so that for generic (u, v) it differs between two
          processes whenever any lag-k order-2 edge moment differs.
    Returns block means (nb x F) and, optionally, feature labels."""
    n = int(max(iu[0].max(), iu[1].max())) + 1
    diag = np.where(iu[0] == iu[1])[0]; off = np.where(iu[0] != iu[1])[0]
    T = E.shape[0]; Lc = T - K; cols = []; labels = []; complete = bool(np.isfinite(E).all())
    if K < 0 or Lc < nb: raise ValueError("Invalid lag horizon or block count")
    lag_range = range(0 if include_zero else 1, K+1)
    mean = (lambda A: A.mean(0)) if complete else (lambda A: np.nanmean(A, 0))
    if len(diag):
        D = E[:, diag] - mean(E[:, diag]); ch = iu[0][diag]
        for k in lag_range:
            Cb = _block_cross(D, D, k, Lc, nb, complete); cols.append(Cb.reshape(nb, -1))
            labels += [("diag_cross", k, int(ch[i]), int(ch[j])) for i in range(len(diag)) for j in range(len(diag))]
    if len(off):
        O = E[:, off] - mean(E[:, off])
        for k in lag_range:
            if complete: y = np.einsum('ti,ti->t', O[k:k + Lc], O[:Lc]) / O.shape[1]
            else:
                with np.errstate(all="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        y = np.nanmean(O[k:k + Lc] * O[:Lc], 1)
            cols.append(blocks(y[:, None], nb)); labels.append(("mean_offdiag", k))
    U, V = projection_pairs(n, R)
    FU = edge_quadratic(E, iu, U); FV = edge_quadratic(E, iu, V)
    FU = FU - mean(FU); FV = FV - mean(FV)
    for k in lag_range:
        cols.append(blocks(FU[k:k + Lc] * FV[:Lc], nb)); labels += [("projection", k, r) for r in range(R)]
    F = np.concatenate(cols, 1)
    return (F, labels) if return_labels else F

def order2_features_partial(E, iu, K, nb):
    """Partial order-2 family: autocovariances of the diagonal edges and of the mean
    off-diagonal edge only. It misses differences that appear only in cross-covariances between distinct edges."""
    diag = np.where(iu[0] == iu[1])[0]; off = np.where(iu[0] != iu[1])[0]
    cols = []
    if len(diag):
        D = E[:, diag] - np.nanmean(E[:, diag], 0)
        for k in range(1, K + 1): cols.append(D[:-k] * D[k:])
    if len(off):
        O = E[:, off] - np.nanmean(E[:, off], 0)
        for k in range(1, K + 1): cols.append((O[:-k] * O[k:]).mean(1, keepdims=True))
    L = min(len(c) for c in cols)
    return blocks(np.concatenate([c[:L] for c in cols], 1), nb)

# ----------------------------------------------------------------------------- lattice motifs
def walk_orderings(z, S, max_orderings=4):
    """Distinct closed walks realising lattice vector z with all positions distinct (a minimal walk always has
    distinct positions). The Steinitz ordering comes first; further orderings are found by random shuffles."""
    steps = [p for p, zi in zip(S, z) for _ in range(max(zi, 0))] + [-p for p, zi in zip(S, z) for _ in range(max(-zi, 0))]
    out = []; seen = set()
    def ok(seq):
        pos = np.cumsum([0] + list(seq[:-1])); return len(set(pos.tolist())) == len(seq)
    st = None
    for w in me.candidate_walks(S, sum(abs(v) for v in z)):
        if list(w[1]) == list(z) or list(w[1]) == [-v for v in z]: st = w[2]; break
    cand = [st] if st else []
    rng = np.random.default_rng(abs(hash(tuple(z))) % (2 ** 32))
    for _ in range(400):
        if len(cand) >= 4 * max_orderings: break
        s = list(steps); rng.shuffle(s); cand.append(s)
    for s in cand:
        if s is None or not ok(s): continue
        key = tuple(s)
        # identify cyclic rotations and reversal (same configuration up to translation / reflection)
        L = len(s); forms = [tuple(s[i:] + s[:i]) for i in range(L)] + [tuple([-v for v in (s[::-1])[i:] + (s[::-1])[:i]]) for i in range(L)]
        if any(f in seen for f in forms): continue
        seen.add(key); out.append(list(s))
        if len(out) >= max_orderings: break
    return out

def motif_series_diag(X, steps):
    """Single-channel diagonal motif with centred squares: mean_i prod_k (x_i(t_k)^2 - mean x_i^2).
    Same A-B difference as the uncentred product (lower-order terms agree), smaller variance."""
    ts = md.walk_times(steps); tmin = min(ts); ts = [t - tmin for t in ts]; span = max(ts)
    Q = X ** 2; Q = Q - np.nanmean(Q, 0); Tv = len(X) - span
    y = np.ones((Tv, X.shape[1]))
    for t in ts: y = y * Q[t:t + Tv]
    return y.mean(1)

def padded_steps(steps, n):
    """Zero-step padding of the edge-observation parity theorem: with two channels and off-diagonal edges only, an odd walk is padded with a
    zero step (two factors at one instant), so the statistic has order len(steps) + 1."""
    steps = list(steps)
    if n < 3 and len(steps) % 2 == 1: steps = steps + [0]
    return steps

def motif_series_direct(E, iu, n, steps):
    """Coloured cycle motif computed directly from off-diagonal edges (no gauge lift, no diagonal edges):
    mean over ordered assignments of distinct channels to colours of prod_l E_{ch(c_{l-1}) ch(c_l)}(t_l).
    For n = 2 and odd length the walk is padded with a zero step (two factors at one instant)."""
    steps = padded_steps(steps, n)
    L = len(steps); ts = md.walk_times(steps); tmin = min(ts); ts = [t - tmin for t in ts]; span = max(ts)
    c = md.colour_cycle(L, 3 if L % 2 else 2); ncol = max(c) + 1
    idx = {}
    for k, (a, b) in enumerate(zip(iu[0], iu[1])): idx[(a, b)] = k; idx[(b, a)] = k
    Tv = E.shape[0] - span; acc = np.zeros(Tv); cnt = 0
    for ch in itertools.permutations(range(n), ncol):
        y = np.ones(Tv)
        for l in range(L):
            y = y * E[ts[l]:ts[l] + Tv, idx[(ch[c[(l - 1) % L]], ch[c[l]])]]
        acc += y; cnt += 1
    return acc / cnt

def statistic_order(L, mode, n):
    """Order of the edge moment that the lattice statistic of a walk of length L estimates."""
    return L + 1 if (mode == "direct" and n < 3 and L % 2 == 1) else L

# ---------------- matrix-valued lags: projected statistic of the projected matrix statistic
def estimate_lag_up_to_sign(X, p):
    """Gauge-invariant estimate of Gamma_p up to one global sign from lifted signals X (one T x n array or a list of
    recordings; rows with NaN dropped). Lag pairs are formed within each recording only and the moment matrices are
    pooled over recordings, so the estimate does not depend on the order of the recordings.
    Column b: Cov(x(t+p) x(t+p)^T, x_b(t)^2) = 2 g_b g_b^T, g_b = Gamma_p[:, b] (Gaussian; Gamma_0 cancels), so g_b is
    the top eigenvector scaled by sqrt(lambda / 2), up to a sign s_b. Relative signs: with g^_b = s_b g_b,
    Cov((g^_b' x(t+p)) (g^_d' x(t+p)), x_b(t) x_d(t)) = s_b s_d (|g_b|^2 |g_d|^2 + (g_b' g_d)^2)."""
    As, Bs = [], []
    for x in _as_records(X):
        A = x[p:]; B = x[:-p]; ok = np.isfinite(A).all(1) & np.isfinite(B).all(1); As.append(A[ok]); Bs.append(B[ok])
    T = sum(len(A) for A in As); n = As[0].shape[1]; G = np.zeros((n, n))
    def ssum(mats): return np.sort(np.array(mats), 0).sum(0)                  # order-free sum over recordings
    for b in range(n):
        mq = ssum([np.array([(B[:, b] ** 2).sum()]) for B in Bs])[0] / T
        M = ssum([(A * (B[:, b] ** 2 - mq)[:, None]).T @ A for A, B in zip(As, Bs)]) / T; M = 0.5 * (M + M.T)
        ev, U = np.linalg.eigh(M); lam = max(ev[-1], 0.0)
        u = U[:, -1]; j = int(np.argmax(np.abs(u))); u = u if u[j] >= 0 else -u       # deterministic eigenvector sign
        G[:, b] = np.sqrt(lam / 2) * u
    ref = int(np.argmax(np.linalg.norm(G, axis=0)))
    for d in range(n):
        if d == ref or not np.any(G[:, d]): continue
        us = [(A @ G[:, ref]) * (A @ G[:, d]) for A in As]; vs = [B[:, ref] * B[:, d] for B in Bs]
        mu = ssum([np.array([u.sum()]) for u in us])[0] / T; mv = ssum([np.array([v.sum()]) for v in vs])[0] / T
        c = ssum([np.array([((u - mu) * (v - mv)).sum()]) for u, v in zip(us, vs)])[0] / T
        if c < 0: G[:, d] = -G[:, d]
    return G

def projection_systems(Gh, steps, M=None, iters=30):
    """Per-instant projection vectors w_1..w_l maximising |prod_k w_k^T Gamma_{-s_k} w_{k+1}| (the projected matrix statistic) by
    alternating maximisation. M systems (default n) are obtained by deflation: at every instant the vectors of system m
    are kept orthogonal to those of systems 1..m-1, and system m starts from the channel unit vector e_m projected on
    that complement. Each system carries the sign of its estimated product, which aligns the A-B differences of all
    systems (the unknown per-lag signs of the estimates contribute the same factor to every system)."""
    ell = len(steps); times = md.walk_times(steps); n = next(iter(Gh.values())).shape[0]
    Bk = []
    for k in range(ell):
        s = times[(k + 1) % ell] - times[k]; G = Gh[abs(s)]
        Bk.append(G.T if s > 0 else G)                          # Gamma_{-s}: Gamma_s^T for s > 0, Gamma_{|s|} for s < 0
    out = []; prev = [[] for _ in range(ell)]
    def perp(v, k):
        for u in prev[k]: v = v - (u @ v) * u
        return v
    for m in range(min(M or n, n)):
        W = []
        for k in range(ell):
            w = perp(np.eye(n)[m].copy(), k)
            if np.linalg.norm(w) < 1e-8:
                w = perp(np.random.default_rng(m * 31 + k).standard_normal(n), k)
            W.append(w / np.linalg.norm(w))
        for _ in range(iters):
            for k in range(ell):
                a = perp(Bk[k - 1].T @ W[k - 1], k); bv = perp(Bk[k] @ W[(k + 1) % ell], k)
                na, nbv = np.linalg.norm(a), np.linalg.norm(bv)
                if na < 1e-15 or nbv < 1e-15: continue
                sg = 1.0 if a @ bv >= 0 else -1.0
                w = a / na + sg * bv / nbv; nw = np.linalg.norm(w)
                W[k] = w / nw if nw > 1e-15 else a / na
        val = np.prod([W[k] @ Bk[k] @ W[(k + 1) % ell] for k in range(ell)])
        out.append((W, 1.0 if val >= 0 else -1.0, abs(val)))
        for k in range(ell): prev[k].append(W[k])
    return out

def motif_series_projected(X, steps, systems):
    """Projected the projected matrix statistic statistic: sign-aligned mean over systems of prod_k ((w_k' x(t_k))^2 - mean)."""
    ts = md.walk_times(steps); tmin = min(ts); ts = [t - tmin for t in ts]; span = max(ts); Tv = len(X) - span
    acc = np.zeros(Tv)
    for W, sg, _ in systems:
        y = np.ones(Tv)
        for k, t in enumerate(ts):
            q = (X @ W[k]) ** 2; q = q - np.nanmean(q); y = y * q[t:t + Tv]
        acc += sg * y
    return acc / len(systems)

# ---------------- lattice features
def _gls_combine(cols_A, cols_B):
    """Generalised-least-squares weights for several orderings that share one expected A-B difference:
    w = Sigma^-1 1 / (1' Sigma^-1 1), with Sigma the label-blind covariance of the pooled block means."""
    Z = np.vstack([cols_A, cols_B]); Z = Z[np.isfinite(Z).all(1)]
    Z = Z[np.lexsort(Z.T[::-1])]                                   # row order fixed by value: invariant to A <-> B
    S = np.cov(Z, rowvar=False) + 1e-12 * np.eye(Z.shape[1])
    try: w = np.linalg.solve(S, np.ones(Z.shape[1]))
    except np.linalg.LinAlgError: w = np.ones(Z.shape[1])
    w = w / w.sum()
    return cols_A @ w, cols_B @ w

def lattice_features(XA, XB, walks, nb, mode="lift", S=None, n_orderings=1, combine="mean", EA=None, EB=None, iu=None, n=None,
                     proj_G=None):
    """Block means of the lattice statistics for both recordings, one column per (walk, statistic).
    mode: 'lift'      distinct-channel coloured cycle on the gauge-lifted signal (n >= 3, or even length);
          'diag'      centred single-channel squares (uses diagonal edges; exact order l for any n, the matrix-valued identifiability theorem);
          'direct'    coloured cycle from off-diagonal edges only (zero-step padding for n = 2, the edge-observation parity theorem);
          'projected' projected the projected matrix statistic statistic with per-instant vectors from the pooled estimate proj_G;
          'union'     'lift' and 'projected' columns together.
    With n_orderings > 1 several distinct orderings of the same lattice vector are combined (mean or GLS).
    Returns FA, FB (nb x C) and the column descriptors (L, z, steps, order, statistic)."""
    colsA, colsB, desc = [], [], []
    kinds = ["lift", "projected"] if mode == "union" else [mode]
    for (L, z, st) in walks:
        for kind in kinds:
            if kind in ("lift", "diag") and n_orderings > 1 and S is not None:
                ords = walk_orderings(list(z), S, n_orderings) or [st]
            else: ords = [st]
            bA, bB = [], []
            for s in ords:
                if kind == "direct":
                    yA = motif_series_direct(EA, iu, n, s); yB = motif_series_direct(EB, iu, n, s); name = "offdiag coloured cycle"
                elif kind == "projected":
                    sysm = projection_systems(proj_G, s)
                    yA = motif_series_projected(XA, s, sysm); yB = motif_series_projected(XB, s, sysm); name = "projected cycle (projected matrix statistic)"
                elif kind == "diag" or (XA.shape[1] < 3 and L % 2 == 1):
                    yA = motif_series_diag(XA, s); yB = motif_series_diag(XB, s); name = "centred single-channel squares"
                else:
                    yA = me.motif_series(XA, s); yB = me.motif_series(XB, s); name = "coloured cycle"
                bA.append(blocks(yA, nb)); bB.append(blocks(yB, nb))
            bA = np.stack(bA, 1); bB = np.stack(bB, 1)
            if bA.shape[1] == 1: cA, cB = bA[:, 0], bB[:, 0]
            elif combine == "gls": cA, cB = _gls_combine(bA, bB)
            else: cA, cB = bA.mean(1), bB.mean(1)
            colsA.append(cA); colsB.append(cB)
            st_used = padded_steps(st, n) if kind == "direct" else list(st)
            desc.append(dict(L=int(L), z=[int(v) for v in z], steps=[int(v) for v in st_used], order=statistic_order(L, kind, n),
                             statistic=name, n_orderings=len(ords), combine=combine if len(ords) > 1 else "single"))
    return np.stack(colsA, 1), np.stack(colsB, 1), desc

def motif_block_features(X, walks, nb, mode="lift", S=None, n_orderings=1, E=None, iu=None, n=None):
    """Single-recording interface (coloured, diagonal or direct statistics, mean combination)."""
    cols = []
    for (L, z, st) in walks:
        ords = walk_orderings(list(z), S, n_orderings) if (n_orderings > 1 and S is not None) else [st]
        ords = ords or [st]; series = []
        for s in ords:
            if mode == "direct": y = motif_series_direct(E, iu, n, s)
            elif mode == "diag" or (X.shape[1] < 3 and L % 2 == 1): y = motif_series_diag(X, s)
            else: y = me.motif_series(X, s)
            series.append(y)
        Lm = min(len(y) for y in series); cols.append(np.mean([y[:Lm] for y in series], 0))
    Lm = min(len(c) for c in cols)
    return blocks(np.stack([c[:Lm] for c in cols], 1), nb)

def _as_records(X):
    """A single (T x m) array or a sequence of recordings -> list of arrays (selection statistics are computed within
    each recording and pooled over recordings, so that no lag product joins the end of one recording to the start of
    another and the result does not depend on the order of the recordings)."""
    if isinstance(X, (list, tuple)): return [np.asarray(x) for x in X]
    return [np.asarray(X)]

def _sym_nanmean(recs):
    """Column means over the rows of several recordings, summed recording by recording in sorted order of the sums,
    so that the value does not depend on the order in which the recordings are given."""
    sums = np.array([np.nansum(r, 0) for r in recs]); cnts = np.array([np.isfinite(r).sum(0) for r in recs])
    return np.sort(sums, 0).sum(0) / np.maximum(cnts.sum(0), 1)

def _pooled_block_z(ys, nb):
    """z statistic of the pooled block means of several per-recording series: each series is cut into
    max(5, nb // len(ys)) blocks, and the block means of all recordings are pooled. The value is invariant to the
    order of the recordings."""
    nbr = max(5, nb // len(ys)) if len(ys) > 1 else nb
    bm = np.concatenate([blocks(y, nbr) for y in ys]); bm = np.sort(bm[np.isfinite(bm)])   # sorted: order-free sums
    return np.mean(bm) / (np.std(bm, ddof=1) / np.sqrt(len(bm)) + 1e-300)

def detect_support_lift(X, Kmax=12, alpha=0.01, nb=NB_DEFAULT):
    """Gauge-invariant support detection from squared (lifted) signals, missing values allowed.
    X is one recording or a list of recordings (pooled selection: [X_A, X_B]); lag products are formed within each
    recording only and the block means are pooled, so the selection is invariant to exchanging A and B.
    Two statistics per lag k, BH-FDR over all 2K: the channel-averaged autocovariance of squares
    (mean_i Cov(x_i^2(t), x_i^2(t+k)) = mean_i 2 Gamma_k[i,i]^2) and the autocovariance of total power
    q(t) = |x(t)|^2 (Cov(q(t), q(t+k)) = 2 ||Gamma_k||_F^2), which also sees off-diagonal lag structure.
    Centring uses the pooled mean over all recordings (a symmetric function of the recordings)."""
    import warnings
    recs = _as_records(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mD = _sym_nanmean([x ** 2 for x in recs])
        qs = []
        for x in recs:
            q = np.nansum(x ** 2, 1); q[~np.isfinite(x).all(1)] = np.nan; qs.append(q)
        mq = float(_sym_nanmean([q[:, None] for q in qs])[0])
        Ds = [x ** 2 - mD for x in recs]; qs = [q - mq for q in qs]
    ks = list(range(1, Kmax + 1)); z = []; lag = []
    for k in ks:
        with np.errstate(all="ignore"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                yd = [np.nanmean(D[:-k] * D[k:], 1) for D in Ds]
                yq = [q[:-k] * q[k:] for q in qs]
        for ys in (yd, yq):
            z.append(_pooled_block_z(ys, nb)); lag.append(k)
    z = np.array(z); p = norm.sf(z)                    # one-sided: both statistics are >= 0 under the model
    o = np.argsort(p, kind="stable"); m_ = len(p); keep = np.zeros(m_, bool)
    passed = p[o] <= alpha * np.arange(1, m_ + 1) / m_
    if passed.any(): keep[o[:np.max(np.where(passed)[0]) + 1]] = True
    return sorted({k for k, kp in zip(lag, keep) if kp})

def detect_support_offdiag(E, Kmax=12, alpha=0.01, nb=NB_DEFAULT):
    """Support detection from off-diagonal edges: Cov(E_ij(t), E_ij(t+k)) = Gamma_k[i,i]Gamma_k[j,j] + Gamma_k[i,j]Gamma_k[j,i]
    (+ Gamma_0 terms), averaged over edges; BH-FDR over k. E is one recording or a list of recordings; lag products
    are formed within each recording and the block means are pooled (invariant to the order of the recordings)."""
    recs = _as_records(E); m = _sym_nanmean(recs)
    Zs = [e - m for e in recs]; ks = list(range(1, Kmax + 1)); z = []
    for k in ks:
        z.append(_pooled_block_z([(Z[:-k] * Z[k:]).mean(1) for Z in Zs], nb))
    p = 2 * norm.sf(np.abs(z)); o = np.argsort(p, kind="stable"); m_ = len(p); keep = np.zeros(m_, bool)
    passed = p[o] <= alpha * np.arange(1, m_ + 1) / m_
    if passed.any(): keep[o[:np.max(np.where(passed)[0]) + 1]] = True
    return [k for k, kp, zz in zip(ks, keep, z) if kp and zz > 0]

# ----------------------------------------------------------------------------- main procedure
def lattice_walks(S, Lmax, max_count=300):
    """Relation-lattice vectors z (sum z_i p_i = 0, z != 0, up to sign) in increasing L1 norm from 3 to Lmax,
    each realised as a Steinitz-ordered closed walk. Stops after max_count vectors (returns truncated=True)."""
    r = len(S); found = []; truncated = False; seen = set()
    suffix_max = [max(S[i:]) for i in range(r)] + [0]
    for L in range(3, Lmax + 1):
        level = []
        def rec(i, z, rem, s):
            if i == r:
                if rem == 0 and s == 0:
                    key = tuple(z); neg = tuple(-v for v in z)
                    if neg not in seen and key not in seen: seen.add(key); level.append(key)
                return
            if abs(s) > rem * suffix_max[i]: return
            for v in range(-rem, rem + 1): rec(i + 1, z + [v], rem - abs(v), s + v * S[i])
        rec(0, [], L, 0)
        for z in sorted(level):
            pos = sorted([p for p, zi in zip(S, z) for _ in range(max(zi, 0))], reverse=True)
            neg = sorted([-p for p, zi in zip(S, z) for _ in range(max(-zi, 0))])
            x = 0; seq = []
            while pos or neg:
                if x <= 0 and pos: s_ = pos.pop(0)
                elif neg: s_ = neg.pop(0)
                else: s_ = pos.pop(0)
                seq.append(s_); x += s_
            found.append((L, z, seq))
            if len(found) >= max_count: return found, True
    return found, truncated

def lift(E, iu, n, whiten=None):
    bad = ~np.isfinite(E).all(1)
    X = me.gauge_lift(np.where(bad[:, None], 0.0, E), iu, n)
    if whiten is not None: X = X @ whiten
    X[bad] = np.nan
    return X

def whitening_matrix(EA, EB, iu, n):
    M = np.zeros((n, n)); m = 0.5 * (np.nanmean(EA, 0) + np.nanmean(EB, 0))
    M[iu[0], iu[1]] = m; M[iu[1], iu[0]] = m
    ev, U = np.linalg.eigh(M); ev = np.maximum(ev, 1e-8 * ev.max())
    return U @ np.diag(ev ** -0.5) @ U.T

def _evidence(FA, FB, j, label, factor, share, alpha, test):
    """Evidence of one feature for a decision certificate (Welch statistics recomputable from the block means)."""
    t, df, p, d = welch(FA[:, [j]], FB[:, [j]])
    return dict(feature=label, block_means_A=[float(x) for x in FA[:, j]], block_means_B=[float(x) for x in FB[:, j]],
                welch_t=float(t[0]), welch_df=float(df[0]), p_raw=float(p[0]), bonferroni_factor=int(factor),
                p_adjusted=float(min(1.0, p[0] * factor)), family_share=float(share), threshold=float(share * alpha),
                effect_d=float(d[0]), test=test)

def motifdepth(EA, EB, iu, n, alpha=0.05, Kmax=12, nb=NB_DEFAULT, max_candidates=300, crossfit=False, gap=None,
               n_orderings=8, combine="gls", ordering_budget=64, whiten=True, diag=True, mode=None, S_known=None, b_known=None,
               return_all=False, weights=(0.1, 0.1, 0.8), test="welch", order2="extended", certify="compact"):
    """MotifDepth, estimation mode (Algorithm 2).
    weights: pre-specified shares of alpha for the order-1, order-2 and lattice families (weighted Bonferroni,
      family-wise error <= alpha when constituent p-values are valid); weights=None uses Holm with equal weights.
    crossfit=False selects the support (and the whitening matrix) on the pooled recordings with label-blind even
      statistics; crossfit=True splits each recording into two halves separated by `gap` samples (default 2*Kmax),
      estimates the whitening matrix and the support on one half only, tests on the other, runs both directions and
      doubles the smaller p value.
    test: 'welch' (Welch-Satterthwaite block tests, Bonferroni within families) or 'perm' (block-permutation max-|t|).
    order2: 'extended' (compressed covariance family at lags 0..Kmax, default); 'complete' (legacy archive,
      positive lags only); or 'partial' (legacy reduced family). Generic fixed projections are not uniformly complete.
    n_orderings, combine: distinct orderings of each lattice vector combined by generalised least squares ('gls',
      label-blind covariance) or by their mean ('mean'); at most ordering_budget series in total, so that a long candidate
      list falls back to one ordering per vector.
    mode: None/'lift' (coloured cycle), 'diag', 'projected', 'union'; diag=False forces 'direct'.
    certify: 'compact' (default: decision, family p values and separating evidence), 'full' (adds the block means of
      every feature of every family, so that every field can be re-derived) or None.
    Returns dict(status, Dhat, p_global, p_order1, p_order2, p_lattice, S_hat, n_candidates, reason, effect_d, ...)."""
    if order2 not in ("extended","complete","partial"): raise ValueError("Unknown order-2 protocol")
    out = dict(status=None, Dhat=np.inf, reason="", S_hat=None, n_candidates=0)
    cert = dict(type="decision", version=1, alpha=alpha, weights=list(weights) if weights is not None else None, test=test,
                nb=nb, n=int(n), diag_observed=bool(diag), crossfit=bool(crossfit), order2=order2, Kmax=int(Kmax),
                projection_pairs=int(PROJ_R)) if certify else None
    # ---- oracle short-cut: a known gauge pair is certified indistinguishable
    if S_known is not None and b_known is not None and md.is_gauge(S_known, b_known):
        same = all(int(x) % 2 == 0 for x in b_known)
        out.update(status="gauge-equivalent", p_global=1.0,
                   reason=("b = 0: the two systems are identical" if same else "b is the gauge pattern of S (the temporal-gauge theorem)"))
        if cert is not None:
            cert.update(status=out["status"], S=[int(p) for p in S_known], b=[int(x) for x in b_known], reason=out["reason"])
            out["certificate"] = cert
        return out
    # ---- observation model: diag=False drops the diagonal edges (no gauge lift is then possible)
    if not diag:
        off = np.where(iu[0] != iu[1])[0]; EA_, EB_ = EA[:, off], EB[:, off]; iu_ = (iu[0][off], iu[1][off])
        mode = "direct"
    else:
        EA_, EB_, iu_ = EA, EB, iu
        mode = mode or "lift"
    # ---- order 1 and order 2 (gauge-invariant, always testable on the full recordings); results are reused when
    #      several variants of the procedure are run on the same pair of arrays
    hA, hB = _content_key(EA), _content_key(EB)
    ckey = (hA, hB, bool(diag), nb, Kmax, order2, test)
    if ckey in _FAMILY_CACHE:
        F1A, F1B, p1, p1v, d1, F2A, F2B, lab2, p2, p2v, d2 = _FAMILY_CACHE[ckey]
    else:
        F1A, F1B = order1_features(EA_, nb), order1_features(EB_, nb)
        p1, p1v, d1, _, _, _ = family_test(F1A, F1B, test, seed=1)
        if order2 == "partial":
            F2A, F2B = order2_features_partial(EA_, iu_, Kmax, nb), order2_features_partial(EB_, iu_, Kmax, nb); lab2 = None
        else:
            F2A, lab2 = order2_features(EA_, iu_, Kmax, nb, return_labels=True, include_zero=(order2=="extended")); F2B = order2_features(EB_, iu_, Kmax, nb, include_zero=(order2=="extended"))
        p2, p2v, d2, _, _, _ = family_test(F2A, F2B, test, seed=2)
        if len(_FAMILY_CACHE) > 6: _FAMILY_CACHE.clear()
        _FAMILY_CACHE[ckey] = (F1A, F1B, p1, p1v, d1, F2A, F2B, lab2, p2, p2v, d2)
    # ---- lattice orders
    T = min(len(EA_), len(EB_)); h = T // 2; g = (2 * Kmax if gap is None else int(gap)) if crossfit else 0
    if crossfit:
        first, second = slice(0, h - g // 2), slice(h + (g - g // 2), T)
        halves = [(first, second), (second, first)]
    else:
        halves = [(slice(0, T), slice(0, T))]
    p_lat = []; per_order = {}; supports = []; ncand = 0; truncated = False; Lbound = None; best = None; lat_store = []
    for hi, (sel, tst) in enumerate(halves):
        skey = (hA, hB, mode == "direct", bool(whiten), crossfit, hi, g, nb, Kmax)
        if mode == "direct":
            XAs = XBs = XAt = XBt = None
        elif skey in _SELECT_CACHE:
            XAs, XBs, XAt, XBt, S_det = _SELECT_CACHE[skey]
        else:
            W = whitening_matrix(EA[sel], EB[sel], iu, n) if whiten else None          # whitening from the selection half only
            XAs, XBs = lift(EA[sel], iu, n, W), lift(EB[sel], iu, n, W)
            if crossfit: XAt, XBt = lift(EA[tst], iu, n, W), lift(EB[tst], iu, n, W)
            else: XAt, XBt = XAs, XBs
            S_det = None
        if S_known is not None: S = list(S_known)
        elif mode == "direct": S = detect_support_offdiag([EA_[sel], EB_[sel]], Kmax, nb=nb)
        else:
            if S_det is None: S_det = detect_support_lift([XAs, XBs], Kmax, nb=nb)        # label-invariant: no concatenation
            S = list(S_det)
        if mode != "direct":
            if len(_SELECT_CACHE) > 6: _SELECT_CACHE.clear()
            _SELECT_CACHE[skey] = (XAs, XBs, XAt, XBt, S_det)
        supports.append(tuple(S))
        if len(S) < 2: p_lat.append(1.0); continue
        Lb = 2 * max(S) - 1; Lbound = Lb if Lbound is None else max(Lbound, Lb)
        Wk, tr = lattice_walks(S, Lb, max_candidates); truncated = truncated or tr
        ncand = max(ncand, len(Wk))
        if not Wk: p_lat.append(1.0); continue
        proj_G = None
        if mode in ("projected", "union"):
            proj_G = {p: estimate_lag_up_to_sign([XAs, XBs], p) for p in S}
        n_ord = max(1, min(n_orderings, ordering_budget // len(Wk)))
        FA, FB, desc = lattice_features(XAt, XBt, Wk, nb, mode, S, n_ord, combine,
                                        EA_[tst] if mode == "direct" else None, EB_[tst] if mode == "direct" else None, iu_, n, proj_G)
        pf, pv, dv, praw, tv, dfv = family_test(FA, FB, test, seed=3 + hi)
        p_lat.append(pf); lat_store.append((FA, FB, desc, pv, hi))
        for j, (dsc, pi, di) in enumerate(zip(desc, pv, dv)):
            o = dsc["order"]
            if pi < per_order.get(o, (1.0, 0))[0]: per_order[o] = (pi, di)
            if best is None or pi < best[0]: best = (pi, hi, j)
    nh = len(halves)
    p3 = min(1.0, nh * min(p_lat)) if p_lat else 1.0
    if weights is None: adj = holm([p1, p2, p3])
    else: adj = np.minimum(1.0, np.array([p1, p2, p3]) / np.array(weights))       # weighted Bonferroni
    out.update(p_order1=p1, p_order2=p2, p_lattice=p3, p_global=float(adj.min()), S_hat=supports, n_candidates=ncand,
               L_bound=Lbound, n_features_order1=F1A.shape[1], n_features_order2=F2A.shape[1])
    sep = None
    if adj[0] < alpha:
        out.update(status="distinguishable", Dhat=1, effect_d=float(np.abs(d1).max()))
        if cert is not None:
            j = int(np.argmin(p1v)); sep = _evidence(F1A, F1B, j, ("edge", int(iu_[0][j]), int(iu_[1][j])), F1A.shape[1],
                                                       weights[0] if weights else None or 1 / 3, alpha, test)
            sep["family"] = "order1"
    elif adj[1] < alpha:
        out.update(status="distinguishable", Dhat=2, effect_d=float(np.abs(d2).max()))
        if cert is not None:
            j = int(np.argmin(p2v)); sep = _evidence(F2A, F2B, j, list(lab2[j]) if lab2 else ["partial", j], F2A.shape[1],
                                                       weights[1] if weights else 1 / 3, alpha, test)
            sep["family"] = "order2"
    elif adj[2] < alpha:
        # smallest order whose best candidate passes the lattice family threshold
        if weights is None:
            rank = int(np.sum(np.array([p1, p2, p3]) <= p3)); level = alpha / (3 - rank + 1)
        else: level = alpha * weights[2]
        sig = [o for o, (pi, di) in per_order.items() if nh * pi < level]
        D = min(sig) if sig else min(per_order)
        out.update(status="distinguishable", Dhat=D, effect_d=float(abs(per_order[D][1])))
        if cert is not None:
            # separating candidate: smallest-p candidate of the smallest significant order
            cands = [(pv[j], hi, j) for (FA, FB, desc, pv, hi) in lat_store for j in range(len(desc)) if desc[j]["order"] == D]
            _, hi, j = min(cands); FA, FB, desc, pv, _ = [x for x in lat_store if x[4] == hi][0]
            sep = _evidence(FA, FB, j, dict(desc[j]), FA.shape[1] * nh, weights[2] if weights else level / alpha, alpha, test)
            sep["family"] = "lattice"; sep["half"] = hi
    else:
        reasons = []
        if any(len(s) < 2 for s in supports): reasons.append("support: fewer than two lags detected")
        if len(set(supports)) > 1: reasons.append("support: unstable between halves")
        if truncated: reasons.append("order budget: candidate list truncated below the theoretical bound")
        if not reasons: reasons.append("no difference detected up to the theoretical bound 2*max(S)-1: temporal gauge or too few samples")
        out.update(status="unresolved", reason="; ".join(reasons))
    if cert is not None:
        cert.update(status=out["status"], Dhat=(None if not np.isfinite(out["Dhat"]) else int(out["Dhat"])), reason=out["reason"],
                    support=[list(s) for s in supports], L_bound=Lbound, n_candidates=int(ncand), halves=nh,
                    families=dict(order1=dict(p=float(p1), n_features=int(F1A.shape[1])), order2=dict(p=float(p2), n_features=int(F2A.shape[1])),
                                  lattice=dict(p=float(p3), n_candidates=int(ncand))),
                    p_family_adjusted=[float(x) for x in adj], evidence=sep)
        if certify == "full" and test == "welch":
            cert["all_block_means"] = dict(
                order1=dict(A=F1A.tolist(), B=F1B.tolist()), order2=dict(A=F2A.tolist(), B=F2B.tolist()),
                lattice=[dict(half=hi, A=FA.tolist(), B=FB.tolist(), desc=desc) for (FA, FB, desc, pv, hi) in lat_store])
            import json as _json, hashlib as _hl
            cert["evidence_sha256"] = _hl.sha256(_json.dumps(cert["all_block_means"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        out["certificate"] = cert
    if return_all: out["per_order"] = per_order
    return out

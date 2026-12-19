"""Numerical checks of the matrix-valued identifiability theorem.

T1  Scalar squared process: for a minimal odd closed walk with distinct positions t_1..t_l,
    E_A[prod y(t_i)^2] - E_B[prod y(t_i)^2] = +-2^(l+1) * prod_i g_{s_i}, for any magnitudes and signs.
T2  Matrix lags (n = 2, 3): random full Gamma_p; projection y = u'x gives the same law with g_p(u) = u' Gamma_p u.
T3  Exhaustive enumeration (n = 2): all edge moments (diagonal and off-diagonal edges) of order < l agree,
    and some moment of order l differs, for random full matrix lags; also for purely antisymmetric lags.
Writes data/E17_matrix_identifiability.csv and data/E17_exhaustive_matrix.csv.
"""
import itertools, math, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import motifdepth_core as md

rng = np.random.default_rng(2026)

def scalar_moment(times, g):
    """E[prod_i y(t_i)^2] for a scalar Gaussian process with lag covariance g(k)."""
    v = [t for t in times for _ in (0, 1)]
    C = np.array([[g(a - b) for b in v] for a in v])
    return md.hafnian(C)

def make_g(lags, vals, g0=1.0):
    d = {0: g0}
    for p, v in zip(lags, vals): d[p] = v; d[-p] = v
    return lambda k: d.get(k, 0.0)

rows = []
# ---------------- T1: scalar formula over random supports, signs and magnitudes
for trial in range(400):
    r = int(rng.integers(2, 5)); P = int(rng.integers(r, 8))
    S = sorted(rng.choice(np.arange(1, P + 1), size=r, replace=False).tolist())
    b = rng.integers(0, 2, size=r).tolist()
    if not any(b) or md.is_gauge(S, b): continue
    ell, steps = md.depth_bfs(S, b, True)
    if not np.isfinite(ell) or ell > 9: continue
    mags = rng.uniform(0.02, 0.45 / r, size=r) * rng.choice([-1, 1], size=r)      # arbitrary signs, valid spectrum
    gA = make_g(S, mags); gB = make_g(S, [m * (-1) ** bb for m, bb in zip(mags, b)])
    pos = [0]
    for s in steps[:-1]: pos.append(pos[-1] + s)
    assert len(set(pos)) == len(pos)
    dA, dB = scalar_moment(pos, gA), scalar_moment(pos, gB)
    prod = np.prod([gA(s) for s in steps])
    rows.append(dict(test="T1_scalar", S=str(S), b=str(b), ell=int(ell), n=1, diff=dA - dB, predicted_abs=2 ** (ell + 1) * abs(prod),
                     rel_err=abs(abs(dA - dB) - 2 ** (ell + 1) * abs(prod)) / (2 ** (ell + 1) * abs(prod))))

# ---------------- T2: matrix lags, projection of the full edge matrix
def random_matrix_family(n, S, kind):
    G = {}
    for p in S:
        M = rng.normal(size=(n, n))
        if kind == "antisymmetric": M = M - M.T
        G[p] = M
    scale = sum(np.linalg.norm(M, 2) for M in G.values())
    for p in S: G[p] *= 0.45 / scale
    G0 = np.eye(n)
    def Gam(k, G=G):
        if k == 0: return G0
        if k > 0: return G.get(k, np.zeros((n, n)))
        return G.get(-k, np.zeros((n, n))).T
    return Gam, G

def min_eig(G, n, ngrid=512):
    """Minimum eigenvalue of the matrix spectral density I + sum_p (G_p e^{-ipw} + G_p' e^{ipw}) on a frequency grid;
    the bound 1 - 2 sum_p ||G_p||_2 >= 0.1 certifies positivity for every family drawn here."""
    lo = np.inf
    for w in 2 * np.pi * np.arange(ngrid) / ngrid:
        f = np.eye(n, dtype=complex)
        for p, M in G.items(): f += M * np.exp(-1j * p * w) + M.T * np.exp(1j * p * w)
        lo = min(lo, np.linalg.eigvalsh(0.5 * (f + f.conj().T)).min())
    return float(lo)

def flipped(Gam, S, b):
    def GB(k):
        a = abs(k); f = (-1) ** b[S.index(a)] if a in S else 1
        return f * Gam(k)
    return GB

for trial in range(200):
    n = int(rng.integers(2, 4)); r = int(rng.integers(2, 4)); P = int(rng.integers(r, 6))
    S = sorted(rng.choice(np.arange(1, P + 1), size=r, replace=False).tolist())
    b = rng.integers(0, 2, size=r).tolist()
    if not any(b) or md.is_gauge(S, b): continue
    ell, steps = md.depth_bfs(S, b, True)
    if ell > 9: continue
    GamA, G = random_matrix_family(n, S, "full"); GamB = flipped(GamA, S, b)
    u = rng.normal(size=n)
    pos = [0]
    for s in steps[:-1]: pos.append(pos[-1] + s)
    # moment of prod_i u' E(t_i) u, expanded over edges: compute through the projected scalar process
    gA = lambda k: float(u @ GamA(k) @ u); gB = lambda k: float(u @ GamB(k) @ u)
    dA, dB = scalar_moment(pos, gA), scalar_moment(pos, gB)
    prod = np.prod([gA(s) for s in steps])
    # cross-check one case through the full edge-moment expansion (sum over channel pairs)
    if trial < 25 and ell <= 5:
        def full(Gam):
            tot = 0.0
            for idx in itertools.product(range(n), repeat=2 * ell):
                w = 1.0
                for i in range(ell): w *= u[idx[2 * i]] * u[idx[2 * i + 1]]
                if w == 0: continue
                tot += w * md.edge_moment_general([(idx[2 * i], idx[2 * i + 1], pos[i]) for i in range(ell)], Gam)
            return tot
        chk = abs((full(GamA) - full(GamB)) - (dA - dB)) / abs(dA - dB)
    else: chk = np.nan
    rows.append(dict(test="T2_matrix_projection", S=str(S), b=str(b), ell=int(ell), n=n, diff=dA - dB, predicted_abs=2 ** (ell + 1) * abs(prod),
                     norm_bound=1 - 2 * sum(np.linalg.norm(M, 2) for M in G.values()), min_eig=min_eig(G, n),
                     rel_err=abs(abs(dA - dB) - 2 ** (ell + 1) * abs(prod)) / (2 ** (ell + 1) * abs(prod)), edge_expansion_rel_err=chk))
pd.DataFrame(rows).to_csv("data/E17_matrix_identifiability.csv", index=False)

# ---------------- T3: exhaustive enumeration of all edge moments, n = 2, full and antisymmetric lags
cases = [([1, 2], [0, 1], "full"), ([1, 2], [1, 0], "full"), ([1, 3], [1, 0], "full"), ([2, 3], [1, 0], "full"),
         ([1, 2], [0, 1], "antisymmetric"), ([1, 3], [1, 0], "antisymmetric"), ([1, 2], [0, 1], "mixed")]
edges = [(0, 0), (0, 1), (1, 1)]
ex = []
for S, b, kind in cases:
    ell, steps = md.depth_bfs(S, b, True)
    if kind == "mixed":
        GamA, G = random_matrix_family(2, S, "full")
        J = np.array([[0.0, 1.0], [-1.0, 0.0]]); G[S[0]][:] = 0.2 * J        # lag S[0] antisymmetric, the rest full
        tot = sum(np.linalg.norm(M, 2) for M in G.values())
        for p in S: G[p] *= min(1.0, 0.45 / tot)                              # keep sum_p ||G_p||_2 <= 0.45 (valid process)
    else:
        GamA, G = random_matrix_family(2, S, kind)
    GamB = flipped(GamA, S, b)
    span = 2 * max(S)
    top = int(ell) + 1 if np.isfinite(ell) else 4          # gauge pairs: check orders 1-4
    for m in range(1, top + 1):
        if m > 5: break
        items = [(e, t) for t in range(span + 1) for e in edges]
        nmom = ndiff = 0; mx = 0.0
        for combo in itertools.combinations_with_replacement(items, m):
            if min(t for _, t in combo) != 0: continue                    # translation invariance
            fac = [(e[0], e[1], t) for e, t in combo]
            d = md.edge_moment_general(fac, GamA) - md.edge_moment_general(fac, GamB)
            nmom += 1
            if abs(d) > 1e-12: ndiff += 1; mx = max(mx, abs(d))
        ex.append(dict(S=str(S), b=str(b), kind=kind, ell=ell, order=m, n_moments=nmom, n_differ=ndiff, max_abs_diff=mx,
                       norm_bound=1 - 2 * sum(np.linalg.norm(M, 2) for M in G.values()), min_eig=min_eig(G, 2)))
        print(S, b, kind, "ell", ell, "order", m, nmom, ndiff, flush=True)
pd.DataFrame(ex).to_csv("data/E17_exhaustive_matrix.csv", index=False)
R = pd.DataFrame(rows)
print(R.groupby("test").agg(n=("rel_err", "size"), max_rel_err=("rel_err", "max"), min_abs_diff=("diff", lambda s: s.abs().min()),
                            max_edge_chk=("edge_expansion_rel_err", "max") if "edge_expansion_rel_err" in R else ("rel_err", "max")))

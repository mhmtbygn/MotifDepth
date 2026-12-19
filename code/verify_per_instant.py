"""Exact (rational-arithmetic) check of the projected matrix statistic: per-instant projections of a minimal odd closed walk.

Convention (lag convention): Gamma_k = E[x(t+k) x(t)^T], so Cov(x(t_a), x(t_b)) = Gamma_{t_a - t_b} and
Gamma_{-k} = Gamma_k^T. For the instants t_1..t_l of a minimal odd walk, steps s_k = t_{k+1} - t_k (indices mod l)
and vectors w_1..w_l, F_k = (w_k' x(t_k))^2 = w_k' E(t_k) w_k, and

    E_A prod F_k - E_B prod F_k = 2^(l+1) prod_k w_k' Gamma^A_{-s_k} w_{k+1}  ( = 2^(l+1) prod_k w_k' (Gamma^A_{s_k})' w_{k+1} ).

Both sides are evaluated exactly with fractions: the left side by summing over all perfect matchings of the 2l projected
variables (Isserlis), the right side by the product formula. The product with Gamma_{+s_k} in place of Gamma_{-s_k}
is also recorded; it differs from the exact value whenever the lag matrices are not symmetric.

Every lag family is a valid stationary process: the random rational lag matrices are rescaled by an exact rational
factor so that sum_p ||Gamma_p||_F <= 1/4, which gives lambda_min f(omega) >= 1 - 2 sum_p ||Gamma_p||_2 >= 1/2 for the
matrix spectral density f(omega) = I + sum_p (Gamma_p e^{-i p omega} + Gamma_p' e^{i p omega}) of A and of B
(the sign flips leave the norms unchanged). The certificate is exact (rational Frobenius norms, integer square roots);
the minimum eigenvalue on a 1024-point frequency grid is also reported.

Lag matrices are random rationals of three kinds: full, purely antisymmetric (n >= 2) and mixed (one antisymmetric lag,
the rest full); n = 1, 2, 3 channels. Writes data/E17_per_instant_exact.csv."""
import os, sys, random, math
from fractions import Fraction as F
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md

random.seed(20261218)

def matchings(idx):
    if not idx: yield []; return
    a = idx[0]
    for j in range(1, len(idx)):
        rest = idx[1:j] + idx[j + 1:]
        for m in matchings(rest): yield [(a, idx[j])] + m

def rmat(n, kind):
    M = [[F(random.randint(-60, 60), 71) for _ in range(n)] for _ in range(n)]
    if kind == "antisymmetric": M = [[(M[i][j] - M[j][i]) / 2 for j in range(n)] for i in range(n)]
    if all(x == 0 for r in M for x in r): M[0][-1] = F(1, 3); M[-1][0] = -F(1, 3) if kind == "antisymmetric" else F(1, 3)
    return M

def tr(M): return [list(r) for r in zip(*M)]
def neg(M): return [[-x for x in r] for r in M]
def scale(M, c): return [[c * x for x in r] for r in M]
def bil(u, M, v): return sum(u[i] * M[i][j] * v[j] for i in range(len(u)) for j in range(len(v)))
def fro2(M): return sum(x * x for r in M for x in r)

def sqrt_upper(q):
    """A rational upper bound of sqrt(q) for a non-negative rational q."""
    num, den = q.numerator, q.denominator
    return F(math.isqrt(num * den) + 1, den)

def certify_positive(G, r):
    """Rescale the lag matrices so that sum_p ||G_p||_F <= 1/4 (exact). Returns the scaled family and the bound
    1 - 2 * sum_p ||G_p||_F (a rational lower bound of lambda_min f(omega) over all omega)."""
    c = min(F(1, 4 * r) / sqrt_upper(fro2(M)) for M in G.values())
    c = min(c, F(1))
    Gs = {p: scale(M, c) for p, M in G.items()}
    bound = 1 - 2 * sum(sqrt_upper(fro2(M)) for M in Gs.values())
    return Gs, bound

def min_eig_grid(G, n, ngrid=1024):
    w = 2 * np.pi * np.arange(ngrid) / ngrid; lo = np.inf
    Gf = {p: np.array([[float(x) for x in r] for r in M]) for p, M in G.items()}
    for om in w:
        f = np.eye(n, dtype=complex)
        for p, M in Gf.items(): f += M * np.exp(-1j * p * om) + M.T * np.exp(1j * p * om)
        lo = min(lo, np.linalg.eigvalsh(0.5 * (f + f.conj().T)).min())
    return lo

def check(S, b, n, kind):
    ell, steps = md.depth_bfs(S, b, True); ell = int(ell)
    G = {}
    for k, p in enumerate(S):
        G[p] = rmat(n, "antisymmetric" if (kind == "antisymmetric" or (kind == "mixed" and k == 0)) else "full")
    G, bound = certify_positive(G, len(S))
    GB = {p: (neg(G[p]) if bb else G[p]) for p, bb in zip(S, b)}
    G0 = [[F(int(i == j)) for j in range(n)] for i in range(n)]
    times = [0]
    for s in steps[:-1]: times.append(times[-1] + s)
    assert len(set(times)) == ell and times[-1] + steps[-1] == 0
    ws = [[F(random.choice([v for v in range(-40, 41) if v != 0]), 13) for _ in range(n)] for _ in times]
    def cov(Gd, ta, tb):
        """Cov(x(ta), x(tb)) = Gamma_{ta - tb}; Gamma_{-p} = Gamma_p'."""
        d = ta - tb
        if d == 0: return G0
        if abs(d) in Gd: return Gd[d] if d > 0 else tr(Gd[-d])
        return None
    def moment(Gd):
        tot = F(0)
        for m in matchings(list(range(2 * ell))):
            pr = F(1)
            for a, c in m:
                M = cov(Gd, times[a // 2], times[c // 2])
                if M is None: pr = F(0); break
                pr *= bil(ws[a // 2], M, ws[c // 2])
            tot += pr
        return tot
    diff = moment(G) - moment(GB)
    def lagmat(Gd, k):                      # Gamma_k for any integer k
        if k == 0: return G0
        return Gd[k] if k > 0 else tr(Gd[-k])
    pred = F(2) ** (ell + 1); pred_old = F(2) ** (ell + 1)
    for k in range(ell):
        s_k = times[(k + 1) % ell] - times[k]
        pred *= bil(ws[k], lagmat(G, -s_k), ws[(k + 1) % ell])          # the projected matrix statistic: Gamma_{-s_k}
        pred_old *= bil(ws[k], lagmat(G, s_k), ws[(k + 1) % ell])       # transposed lag (incorrect convention)
    symmetric = all(G[p] == tr(G[p]) for p in S)
    return dict(test="T4_per_instant_exact", S=str(S), b=str(b), ell=ell, n=n, kind=kind, symmetric_lags=symmetric,
                exact_equal=(diff == pred), nonzero=(diff != 0), transposed_formula_equal=(diff == pred_old),
                diff=float(diff), predicted=float(pred), transposed_formula=float(pred_old),
                positivity_bound=float(bound), positivity_certified=bool(bound > 0), min_eig_grid=float(min_eig_grid(G, n)))

if __name__ == "__main__":
    cases = [([1, 2], [0, 1]), ([1, 2], [1, 1]), ([1, 3], [1, 0]), ([2, 3], [1, 0]), ([1, 4], [0, 1]), ([2, 5], [1, 0]),
             ([1, 2, 3], [0, 0, 1]), ([1, 2, 4], [0, 1, 0]), ([2, 3, 4], [1, 0, 0])]
    rows = []
    for S, b in cases:
        ell = md.depth_bfs(S, b)
        if not (ell < float("inf")) or ell > 6: continue
        for n in (1, 2, 3):
            for kind in ("full", "antisymmetric", "mixed"):
                if n == 1 and kind != "full": continue           # 1x1 antisymmetric matrices are zero
                r = check(S, b, n, kind); rows.append(r); print(r, flush=True)
    D = pd.DataFrame(rows); D.to_csv("data/E17_per_instant_exact.csv", index=False)
    asym = D[~D.symmetric_lags]
    print(len(D), "cases; exact agreement in", int(D.exact_equal.sum()), "; non-zero difference in", int(D.nonzero.sum()),
          "; positivity certified in", int(D.positivity_certified.sum()),
          "; transposed formula equal in", int(D.transposed_formula_equal.sum()), "of", len(D),
          "(non-symmetric lags:", int(asym.transposed_formula_equal.sum()), "of", len(asym), ")")

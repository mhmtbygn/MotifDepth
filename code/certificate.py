"""Symbolic certificate generator for MotifDepth (certificate format 1).

generate_certificate(S, b, mags=None, estimation=None) returns a JSON-serialisable dict with
  - the support, sign pattern, gcd d, the gauge pattern and the gauge test, with the two infinite cases kept apart:
    b = 0 (the two systems are identical) and b = gauge pattern (temporal gauge, the temporal-gauge theorem);
  - otherwise: a minimal relation-lattice vector z*, its Steinitz-ordered closed walk and positions, the depth
    l = ||z*||_1, the parity witness sum_i b_i z_i (odd), two separating moments with their factors written out
    (the single-channel squared moment of the projected matrix statistic with w_k = e_1, and the coloured cycle used in estimation mode)
    and their exact A-B differences in rational arithmetic when the magnitudes are given;
  - optionally the estimation evidence: block means of the separating statistic for A and B, the Welch-Satterthwaite
    statistic, degrees of freedom, raw and Bonferroni-adjusted p values, effect size and a bootstrap interval that is
    reproducible from the block means and a stored seed, plus the full decision certificate of the procedure.
Every field is re-derived by verify_certificate.py, which does not import any MotifDepth module.
"""
import json, math, random
from fractions import Fraction
import numpy as np
import motifdepth_core as md

VERSION = 1
DESC_DIAG = "E[prod_k E_00(t_k)]: squared channel-0 signal at the walk positions (the projected matrix statistic with w_k = e_1)"
DESC_COL = "E[prod_l E_{c(l-1) c(l)}(t_l)]: proper colouring of the cycle, distinct channels per colour"
GAUGE_FUNCTION = "s(t) = (-1)^floor(t/d)"

def generate_certificate(S, b, mags=None, estimation=None, walk=None):
    """walk: optional minimal odd closed walk to certify (for example the one tested in estimation mode); by default
    the walk returned by the parity-expanded breadth-first search."""
    S = [int(p) for p in S]; b = [int(x) % 2 for x in b]
    d = md.gcdlist(S); gauge = md.is_gauge(S, b); pattern = [int(v) for v in md.gauge_pattern(S)]
    identical = all(x == 0 for x in b)
    cert = dict(version=VERSION, S=S, b=b, gcd=int(d), gauge_pattern=pattern, identical=bool(identical), gauge=bool(gauge))
    if gauge:
        if identical:
            cert.update(depth="inf", case="identical", claim="b = 0: A and B have the same lag covariances, so every edge moment agrees")
        else:
            cert.update(depth="inf", case="temporal gauge", gauge_function=GAUGE_FUNCTION,
                        claim="b_i = (p_i/d) mod 2 for every lag, so x -> s(t)x(t) maps A to B and leaves every edge unchanged")
        return cert
    ell, steps = md.depth_bfs(S, b, True); ell = int(ell)
    if walk is not None:
        walk = [int(s) for s in walk]; zz = [0] * len(S)
        for s in walk: zz[S.index(abs(s))] += 1 if s > 0 else -1
        assert len(walk) == ell and sum(walk) == 0 and sum(bi * zi for bi, zi in zip(b, zz)) % 2 == 1, "walk is not a minimal odd walk"
        steps = walk
    z = [0] * len(S)
    for s in steps: z[S.index(abs(s))] += 1 if s > 0 else -1
    pos = [0]
    for s in steps[:-1]: pos.append(pos[-1] + s)
    col = md.colour_cycle(ell)
    cert.update(depth=ell, z=z, walk=[int(s) for s in steps], positions=[int(p) for p in pos],
                parity=int(sum(bi * zi for bi, zi in zip(b, z))),
                separating_moment=dict(edges=[[0, 0, int(t)] for t in pos], description=DESC_DIAG),
                estimation_motif=dict(edges=[[int(col[(l - 1) % ell]), int(col[l]), int(pos[l])] for l in range(ell)], description=DESC_COL))
    if mags is not None:
        g = {p: Fraction(m).limit_denominator(10 ** 6) for p, m in zip(S, mags)}
        prod = Fraction(1)
        for s in steps: prod *= g[abs(s)]
        cert["magnitudes"] = {str(p): str(v) for p, v in g.items()}
        cert["separating_moment"]["exact_difference_abs"] = str(2 ** (ell + 1) * abs(prod))
        # coloured cycle (the coloured-cycle construction) along the minimal odd separating walk under isotropic lags: only the
        # designed matching changes sign, difference 2 prod g (odd length, three colours) or 4 prod g (even length,
        # two colours); non-minimal walks can pick up further sign-changing Wick matchings
        cert["estimation_motif"]["exact_difference_abs"] = str((2 if ell % 2 else 4) * abs(prod))
    if estimation is not None: cert["estimation"] = estimation
    return cert

def digest(obj):
    """SHA-256 of the canonical JSON form of an evidence object (block means)."""
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def block_bootstrap(A, B, n_boot=2000, seed=1):
    """Bootstrap of the difference of means of the block means (each block is a contiguous stretch of the recording,
    so this is a block bootstrap with the block length of the test). Pure Python, reproducible from the seed:
    the verifier repeats it exactly. Percentile interval with order statistics floor(0.025 B) and ceil(0.975 B) - 1."""
    rnd = random.Random(seed); nA, nB = len(A), len(B); est = sum(A) / nA - sum(B) / nB; reps = []
    for _ in range(n_boot):
        a = [A[rnd.randrange(nA)] for _ in range(nA)]; bb = [B[rnd.randrange(nB)] for _ in range(nB)]
        reps.append(sum(a) / nA - sum(bb) / nB)
    reps.sort(); lo = reps[int(math.floor(0.025 * n_boot))]; hi = reps[int(math.ceil(0.975 * n_boot)) - 1]
    m = sum(reps) / n_boot; se = math.sqrt(sum((r - m) ** 2 for r in reps) / (n_boot - 1))
    return dict(method="block-mean bootstrap", seed=seed, n_boot=n_boot, estimate=est, ci95=[lo, hi], se=se)

def estimation_evidence(FA, FB, n_candidates, n_boot=2000, seed=1, decision=None):
    """Package the block means of the separating statistic (one column) for independent re-checking."""
    from motifdepth_procedure import welch
    t, df, p, dd = welch(np.asarray(FA)[:, None], np.asarray(FB)[:, None])
    A = [float(x) for x in FA]; B = [float(x) for x in FB]
    ev = dict(block_means_A=A, block_means_B=B, n_candidates=int(n_candidates),
              welch_t=float(t[0]), welch_df=float(df[0]), p_raw=float(p[0]), p_bonferroni=float(min(1.0, p[0] * n_candidates)),
              effect_d=float(dd[0]), bootstrap=block_bootstrap(A, B, n_boot, seed), evidence_sha256=digest(dict(A=A, B=B)))
    if decision is not None: ev["decision"] = decision
    return ev

if __name__ == "__main__":
    print(json.dumps(generate_certificate([2, 3], [1, 0], mags=[Fraction(6, 25), Fraction(6, 25)]), indent=1))

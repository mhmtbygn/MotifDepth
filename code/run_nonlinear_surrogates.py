"""Surrogate protocol for nonlinear and non-Gaussian systems .
For each realisation X, K = 99 multivariate Fourier-transform surrogates are generated with common random
phases, which preserve every auto- and cross-periodogram exactly (Prichard and Theiler 1994). For a circular
stationary Gaussian process the data and its surrogates are exchangeable, so the rank test below is exact under
the null of a linear Gaussian process with the same spectra; IAAFT surrogates were not used because their
iterative amplitude adjustment perturbs the spectra and biases the test. For each order family m in {1, 2, 3} the statistic is the largest
standardised deviation of a feature from the surrogate ensemble; the same statistic is computed for every
surrogate against the remaining ones, and the Monte Carlo rank p value is (1 + #{surrogates >= data}) / (K + 1).
Order 1 is matched exactly by construction and is not tested; Holm across orders 2 and 3 gives the empirical depth.
Every system is run with NL_SEEDS seeds (default 100). Null controls: (i) two linear Gaussian systems with the same seeds, and (ii) for every
system and seed, one Fourier-transform surrogate treated as data.
Output: data/E16b_nonlinear_surrogates.csv"""
import sys, os, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_estimation as me, stats_tools as st
from systems_nonlinear import SYSTEMS, standardise
from motifdepth_procedure import holm

K_SURR = 99; LAGK = 4

def features(X):
    """Time-averaged gauge-invariant edge features of orders 1-3."""
    E, iu = me.edges_from_nodes(X); Z = E - E.mean(0); T = len(Z)
    f1 = E.mean(0)
    f2 = np.concatenate([(Z[:T - LAGK] * Z[k:T - LAGK + k]).mean(0) for k in range(0, LAGK + 1)])
    d = np.where(iu[0] == iu[1])[0]; D = Z[:, d]
    f3 = np.concatenate([(D[:T - LAGK] * D[k1:T - LAGK + k1] * D[k2:T - LAGK + k2]).mean(0)
                         for k1 in range(0, LAGK + 1) for k2 in range(k1, LAGK + 1)])
    return {1: f1, 2: f2, 3: f3}

def ft_surrogate(X, rng):
    F = np.fft.rfft(X, axis=0); ph = np.exp(2j * np.pi * rng.random(F.shape[0])); ph[0] = 1
    if X.shape[0] % 2 == 0: ph[-1] = 1
    return np.fft.irfft(F * ph[:, None], n=X.shape[0], axis=0)

def surrogate_test(X, rng, K=K_SURR):
    fX = features(X); fS = [features(ft_surrogate(X, rng)) for _ in range(K)]
    p = {1: np.nan}                                   # order 1 (lag-0 covariances) is reproduced exactly by FT surrogates
    for m in (2, 3):
        F = np.array([f[m] for f in fS]); allF = np.vstack([fX[m][None], F])
        stats = []
        for i in range(K + 1):                       # leave-one-out standardisation (exchangeable under H0)
            rest = np.delete(allF, i, 0); mu, sd = rest.mean(0), rest.std(0, ddof=1) + 1e-12
            stats.append(np.max(np.abs((allF[i] - mu) / sd)))
        stats = np.array(stats); p[m] = st.rank_p(stats[0], stats[1:])
    adj = holm([p[2], p[3]]); sig = [m for m, a in zip((2, 3), adj) if a < 0.05]
    return p, (min(sig) if sig else np.inf)

if __name__ == "__main__":
    out = os.environ.get("NL_OUT", "data/E16b_nonlinear_surrogates.csv")
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["system"], r["seed"], r["role"]) for r in rows}; t0 = time.time()
    plan = [(name, s) for name in SYSTEMS for s in range(1, int(os.environ.get("NL_SEEDS", "100")) + 1)]
    for name, seed in plan:
        rng = np.random.default_rng(1000 * seed + len(name))
        X = SYSTEMS[name](rng)
        roles = [("data", X), ("surrogate_as_data", ft_surrogate(X, rng))]
        for role, Y in roles:
            if (name, seed, role) in done: continue
            p, Dh = surrogate_test(Y, rng)
            kurt = float(np.mean(((Y - Y.mean(0)) / Y.std(0)) ** 4) - 3)
            G = Y * ((-1.0) ** np.arange(len(Y)))[:, None]
            gerr = float(np.abs(me.edges_from_nodes(Y)[0] - me.edges_from_nodes(G)[0]).max())
            rows.append(dict(system=name, seed=seed, role=role, p1=p[1], p2=p[2], p3=p[3], D_hat=Dh, excess_kurtosis=kurt, gauge_max_abs_edge_diff=gerr))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(name, seed, role, Dh, round(time.time() - t0, 1), flush=True)

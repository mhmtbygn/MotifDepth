"""Semi-analytic sample-complexity model for the lattice statistics of MotifDepth.

The model concerns the statistics used here, not every possible procedure: it gives the recording length at which
these statistics reach 80% power, and it is not a lower bound for other algorithms.

For two-lag supports {k, k+1} (depth l = 2k + 1, magnitudes a), the exact A-B difference of the coloured cycle is
Delta = 2 a^l (odd l), for every ordering of the minimal lattice vector. The long-run standard deviation sigma_l of
the statistic (per sample) is estimated from null recordings by block means of 500 samples, for two statistics:
  single  the coloured cycle of one (Steinitz) ordering;
  gls     the generalised-least-squares combination of up to eight orderings (the default of the procedure), with
          weights from the covariance of the block means of another, independent null recording (out of sample).
The standard error of the A-B difference at length T is sqrt(2) sigma_l / sqrt(T). Predicted power of the two-sided
test at level w alpha (w = 0.8, one candidate) is Phi(Delta/SE - z) + Phi(-Delta/SE - z), z = Phi^-1(1 - w alpha / 2),
and the length for 80% power is T80 = 2 sigma_l^2 (z + z_0.8)^2 / Delta^2.
Uncertainty: sigma_l is estimated on R = 8 independent null recordings of 50k samples; a 95% interval for sigma_l
(t interval over recordings) is propagated to T80 and to the predicted power.
Output: data/sample_complexity_model.csv"""
import sys, os
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md, motifdepth_estimation as me, motifdepth_procedure as mdp

def sigma_motif(S, a, n=12, T=50000, reps=8, seed=0, B=500):
    rng = np.random.default_rng(seed); b = [1, 0] if S[1] % 2 == 1 else [0, 1]
    ell, steps = md.depth_bfs(S, b, True)
    z = [0] * len(S)
    for s in steps: z[S.index(abs(s))] += 1 if s > 0 else -1
    ords = mdp.walk_orderings(z, S, 8) or [steps]
    bms = []
    for r in range(reps):
        X = me.simulate_isotropic(T, n, {S[0]: a, S[1]: a}, rng)
        E, iu = me.edges_from_nodes(X); W = mdp.whitening_matrix(E, E, iu, n); Xl = mdp.lift(E, iu, n, W)
        ys = [me.motif_series(Xl, s) for s in ords]; L = min(len(y) for y in ys); nb = L // B
        bms.append(np.stack([y[:nb * B].reshape(nb, B).mean(1) for y in ys], 1))
    def gls_w(bm):
        C = np.cov(bm, rowvar=False) + 1e-12 * np.eye(bm.shape[1]); w = np.linalg.solve(C, np.ones(bm.shape[1])); return w / w.sum()
    sd_single = np.array([bm[:, 0].std(ddof=1) * np.sqrt(B) for bm in bms])
    if bms[0].shape[1] > 1:
        # weights estimated on another, independent null recording (out of sample), so the spread is not optimistic
        sd_gls = np.array([(bms[r] @ gls_w(bms[(r + 1) % reps])).std(ddof=1) * np.sqrt(B) for r in range(reps)])
    else: sd_gls = sd_single.copy()
    return ell, sd_single, sd_gls, len(ords)

def interval(x):
    m = x.mean(); h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return m, max(m - h, 1e-12), m + h

if __name__ == "__main__":
    alpha, w = 0.05, 0.8; z = norm.ppf(1 - w * alpha / 2); z80 = norm.ppf(0.8); rows = []
    out = "data/sample_complexity_model.csv"
    for k in range(1, 8):
        S = [k, k + 1]
        for a in [0.12, 0.18, 0.24]:     # 0.25 is the spectral-positivity limit for two equal lags with either sign
            ell, sds, sdg, nord = sigma_motif(S, a, seed=k)
            delta = (2 if ell % 2 else 4) * a ** ell
            for stat, sd in (("single", sds), ("gls", sdg)):
                sig, sig_lo, sig_hi = interval(sd)
                for T in [5000, 10000, 20000, 40000, 100000, 1000000]:
                    def power(s):
                        se = np.sqrt(2) * s / np.sqrt(T); return norm.cdf(delta / se - z) + norm.cdf(-delta / se - z)
                    rows.append(dict(S=str(S), D=ell, a=a, statistic=stat, n_orderings=nord if stat == "gls" else 1, sigma=sig,
                                     sigma_lo=sig_lo, sigma_hi=sig_hi, delta=delta, T=T, pred_power=power(sig),
                                     pred_power_lo=power(sig_hi), pred_power_hi=power(sig_lo),
                                     T80=2 * sig ** 2 * (z + z80) ** 2 / delta ** 2, T80_lo=2 * sig_lo ** 2 * (z + z80) ** 2 / delta ** 2,
                                     T80_hi=2 * sig_hi ** 2 * (z + z80) ** 2 / delta ** 2))
                print(S, a, ell, stat, round(sig, 4), f"T80 {rows[-1]['T80']:.3g} [{rows[-1]['T80_lo']:.3g}, {rows[-1]['T80_hi']:.3g}]", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)

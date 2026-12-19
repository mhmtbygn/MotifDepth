"""Statistical helpers: Wilson and Clopper-Pearson intervals, exact McNemar test,
moving-block bootstrap of a mean difference, Newcombe interval for a difference of proportions,
and IAAFT surrogates with a rank test."""
import numpy as np
from scipy.stats import binom, norm, beta

def wilson(k, n, z=1.959964):
    if n == 0: return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def mcnemar_exact(a, b):
    """Exact two-sided McNemar test for paired binary outcomes a, b (arrays of 0/1).
    Returns (n01, n10, p): n01 = a fails & b succeeds, n10 = a succeeds & b fails."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    n10 = int(np.sum(a & ~b)); n01 = int(np.sum(~a & b)); m = n10 + n01
    if m == 0: return n01, n10, 1.0
    p = min(1.0, 2 * binom.cdf(min(n10, n01), m, 0.5))
    return n01, n10, p

def newcombe_diff(k1, n1, k2, n2):
    """Newcombe (method 10) 95% interval for p1 - p2 (independent samples)."""
    l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2); p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    return d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

def paired_diff_ci(a, b, n_boot=4000, seed=0):
    """Bootstrap 95% interval for the difference of paired success rates mean(a) - mean(b)."""
    a = np.asarray(a, float); b = np.asarray(b, float); rng = np.random.default_rng(seed); n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n)); d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.mean(a - b)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))

def moving_block_bootstrap_diff(yA, yB, block=200, n_boot=2000, seed=0):
    """Moving-block bootstrap of mean(yA) - mean(yB) for two independent stationary series.
    Returns estimate, 95% percentile interval and bootstrap SE."""
    rng = np.random.default_rng(seed)
    def resample_means(y):
        T = len(y); nb = int(np.ceil(T / block)); starts = rng.integers(0, T - block + 1, size=(n_boot, nb))
        cs = np.concatenate([[0.0], np.cumsum(y)])
        sums = cs[starts + block] - cs[starts]
        return sums.sum(1) / (nb * block)
    mA, mB = resample_means(np.asarray(yA, float)), resample_means(np.asarray(yB, float))
    d = mA - mB; est = float(np.mean(yA) - np.mean(yB))
    return est, float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(d.std(ddof=1))

def iaaft(x, rng, n_iter=50):
    """Iterative amplitude-adjusted Fourier-transform surrogate of a multichannel series (T x n): keeps each
    channel's amplitude distribution exactly and the power spectra and cross-spectra approximately
    (common random phases across channels, Schreiber and Schmitz 1996; Prichard and Theiler 1994)."""
    x = np.asarray(x, float); T, n = x.shape
    srt = np.sort(x, 0); amp = np.abs(np.fft.rfft(x, axis=0))
    phase = np.exp(2j * np.pi * rng.random((amp.shape[0], 1))); phase[0] = 1
    if T % 2 == 0: phase[-1] = 1
    y = np.fft.irfft(np.fft.rfft(x, axis=0) * phase, n=T, axis=0)
    for _ in range(n_iter):
        ranks = np.argsort(np.argsort(y, 0), 0); y = np.take_along_axis(srt, ranks, 0)
        Y = np.fft.rfft(y, axis=0); y = np.fft.irfft(amp * np.exp(1j * np.angle(Y)), n=T, axis=0)
    ranks = np.argsort(np.argsort(y, 0), 0)
    return np.take_along_axis(srt, ranks, 0)

def rank_p(stat_obs, stat_surr):
    """One-sided Monte Carlo p value: (1 + #{surrogate >= observed}) / (1 + K)."""
    stat_surr = np.asarray(stat_surr); return (1 + np.sum(stat_surr >= stat_obs)) / (1 + len(stat_surr))

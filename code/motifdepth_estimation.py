
import numpy as np, math, itertools
import motifdepth_core as md

def simulate_isotropic(T, n, lags, rng, burn=0, circular=False):
    """Exact stationary Gaussian sampling: n i.i.d. channels with autocovariance gamma_0 = 1, gamma_k = lags[k].
    A circular process of length N = T + 2P + 1 (P = largest lag) is drawn by circulant embedding and its first T
    samples are returned. Every pair of retained instants is then less than N - P samples apart on the circle, so the
    retained record has the exact finite-support (non-circular) covariance and no wraparound dependence between its
    start and its end. circular=True returns the circular record of length T itself (archived protocol).
    Returns T x n array."""
    T = int(T); P = max([int(k) for k in lags] + [0])
    N = T if circular else T + 2 * P + 1
    w = np.arange(N) * 2 * np.pi / N
    f = np.ones(N)
    for k, g in lags.items(): f += 2 * g * np.cos(k * w)
    if f.min() < 0: raise ValueError("spectral density negative")
    Z = rng.standard_normal((N, n))
    X = np.fft.ifft(np.fft.fft(Z, axis=0) * np.sqrt(f)[:, None], axis=0).real
    return X[:T]

def edges_from_nodes(X):
    """Instantaneous edge time series E_ij(t)=x_i(t)x_j(t), i<=j (T x n(n+1)/2) and index list."""
    T, n = X.shape; iu = np.triu_indices(n)
    return X[:, iu[0]] * X[:, iu[1]], iu

def gauge_lift(E, iu, n):
    """Recover s(t)x(t) from the rank-one edge matrix E(t)=x(t)x(t)^T (edge-only input)."""
    T = E.shape[0]; idx = np.zeros((n, n), dtype=int)
    idx[iu[0], iu[1]] = np.arange(len(iu[0])); idx[iu[1], iu[0]] = np.arange(len(iu[0]))
    d = E[:, idx[np.arange(n), np.arange(n)]]
    ref = np.argmax(d, axis=1)
    rowref = np.take_along_axis(E, idx[ref], axis=1)  # E_{ref,i}(t)
    sgn = np.sign(rowref); sgn[sgn == 0] = 1
    return np.sqrt(np.maximum(d, 0)) * sgn

def walk_layout(steps, nch_colors=None):
    L = len(steps); ts = md.walk_times(steps); c = md.colour_cycle(L)
    tmin = min(ts); ts = [t - tmin for t in ts]
    times = {}
    for l in range(L):
        for col in (c[(l - 1) % L], c[l]): times.setdefault(col, []).append(ts[l])
    return times, max(ts)

def motif_series(X, steps):
    """Per-time motif value averaged over all ordered assignments of distinct channels to colours.
    X: T x n (node or gauge-lifted node series). Returns Y(t), t=0..T-span-1."""
    times, span = walk_layout(steps)
    T, n = X.shape; Tv = T - span
    U = []
    for col in sorted(times):
        u = np.ones((Tv, n))
        for tau in times[col]: u = u * X[tau:tau + Tv]
        U.append(u)
    if len(U) == 2:
        a, b = U
        S = a.sum(1) * b.sum(1) - (a * b).sum(1); cnt = n * (n - 1)
    else:
        a, b, c = U
        A, B, C = a.sum(1), b.sum(1), c.sum(1)
        S = A * B * C - (a * b).sum(1) * C - (a * c).sum(1) * B - (b * c).sum(1) * A + 2 * (a * b * c).sum(1); cnt = n * (n - 1) * (n - 2)
    return S / cnt

def batch_mean_se(y, B=None):
    T = len(y); B = B or max(50, T // 100)
    nb = T // B
    if nb < 5: B = max(1, T // 5); nb = T // B
    m = y[:nb * B].reshape(nb, B).mean(1)
    return y.mean(), m.std(ddof=1) / np.sqrt(nb)

def zstat(yA, yB):
    mA, sA = batch_mean_se(yA); mB, sB = batch_mean_se(yB)
    return (mA - mB) / np.sqrt(sA ** 2 + sB ** 2 + 1e-300), mA, mB, sA, sB

def candidate_walks(S, Lmax):
    """All relation-lattice vectors z (sum z_i p_i = 0) with ||z||_1 <= Lmax, up to sign,
    each realised as a Steinitz-ordered closed walk. Zero-padding is not used here."""
    r = len(S); out = {}
    box = Lmax
    def rec(i, z, rem):
        if i == r:
            if sum(zi * p for zi, p in zip(z, S)) == 0 and any(z):
                key = tuple(z); neg = tuple(-v for v in z)
                if neg not in out: out[key] = None
            return
        for v in range(-rem, rem + 1): rec(i + 1, z + [v], rem - abs(v))
    rec(0, [], Lmax)
    walks = []
    for z in out:
        steps = []
        pos = [p for p, zi in zip(S, z) for _ in range(max(zi, 0))]
        neg = [-p for p, zi in zip(S, z) for _ in range(max(-zi, 0))]
        x = 0; seq = []
        pos.sort(reverse=True); neg.sort()
        while pos or neg:
            if x <= 0 and pos: s = pos.pop(0)
            elif neg: s = neg.pop(0)
            else: s = pos.pop(0)
            seq.append(s); x += s
        walks.append((sum(abs(v) for v in z), z, seq))
    walks.sort(key=lambda w: (w[0], w[1]))
    return walks

def detect_support(Xh, Kmax=12, alpha=0.01):
    """Gauge-invariant lag-support detection from order-2 edge statistics:
    rho_k = mean_i Cov(E_ii(t),E_ii(t+k)) = 2 gamma_k^2 (isotropic). BH-FDR over k."""
    from scipy.stats import norm
    D = Xh ** 2; D = D - D.mean(0)
    T, n = D.shape; ks = list(range(1, Kmax + 1)); z = []; est = []
    for k in ks:
        y = (D[:-k] * D[k:]).mean(1)
        m, se = batch_mean_se(y); z.append(m / se); est.append(np.sqrt(max(m, 0) / 2))
    p = 2 * norm.sf(np.abs(z)); order = np.argsort(p); m_ = len(p); keep = np.zeros(m_, bool)
    thr = alpha * (np.arange(1, m_ + 1)) / m_
    passed = p[order] <= thr
    if passed.any(): keep[order[:np.max(np.where(passed)[0]) + 1]] = True
    return [k for k, kp in zip(ks, keep) if kp and z[ks.index(k)] > 0], np.array(est), np.array(z)

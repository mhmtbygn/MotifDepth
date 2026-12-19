"""Nonlinear and non-Gaussian test systems (shared by run_nonlinear.py and run_nonlinear_surrogates.py)."""

import sys, os, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("code"))
import motifdepth_estimation as me, motifdepth_baselines as mb

T = 20000

def standardise(X):
    X = X - X.mean(0); return X / X.std(0)

def lorenz(rng, n_copies=4, dt=0.01, sub=5, eps=0.0):
    N = T * sub + 5000; out = []
    for c in range(n_copies):
        x = rng.normal(size=3) + np.array([1, 1, 20]); xs = []
        for t in range(N):
            dx = np.array([10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]])
            x = x + dt * dx
            if t >= 5000 and (t - 5000) % sub == 0: xs.append(x[:2].copy())
        out.append(np.array(xs))
    return standardise(np.concatenate(out, 1)[:T])

def rossler(rng, n_copies=4, dt=0.05, sub=4):
    N = T * sub + 4000; out = []
    for c in range(n_copies):
        x = rng.normal(size=3); xs = []
        for t in range(N):
            dx = np.array([-x[1] - x[2], x[0] + 0.2 * x[1], 0.2 + x[2] * (x[0] - 5.7)])
            x = x + dt * dx
            if t >= 4000 and (t - 4000) % sub == 0: xs.append(x[:2].copy())
        out.append(np.array(xs))
    return standardise(np.concatenate(out, 1)[:T])

def kuramoto(rng, n=12, K=0.8, dt=0.05, sub=2):
    w = rng.normal(1.0, 0.3, n); th = rng.uniform(0, 2 * np.pi, n)
    A = (rng.random((n, n)) < 0.3).astype(float); A = np.triu(A, 1); A = A + A.T
    xs = []
    for t in range(T * sub + 2000):
        th = th + dt * (w + K / n * (A * np.sin(th[None, :] - th[:, None])).sum(1)) + np.sqrt(dt) * 0.2 * rng.normal(size=n)
        if t >= 2000 and (t - 2000) % sub == 0: xs.append(np.sin(th))
    return standardise(np.array(xs))

def logistic_cml(rng, n=12, r=3.9, eps=0.3):
    x = rng.random(n); xs = []
    f = lambda v: r * v * (1 - v)
    for t in range(T + 1000):
        fx = f(x); x = (1 - eps) * fx + eps / 2 * (np.roll(fx, 1) + np.roll(fx, -1))
        if t >= 1000: xs.append(x.copy())
    return standardise(np.array(xs))

def henon(rng, n=6, eps=0.05):
    x = rng.uniform(-0.1, 0.1, n); y = rng.uniform(-0.1, 0.1, n); xs = []
    for t in range(T + 1000):
        xm = x.mean()
        xn = 1 - 1.4 * ((1 - eps) * x + eps * xm) ** 2 + y; y = 0.3 * x; x = xn
        if t >= 1000: xs.append(np.r_[x, y])
    return standardise(np.array(xs))

def ising(rng, n=12, beta=0.6):
    s = rng.choice([-1, 1], n); xs = []
    for t in range(T + 500):
        for k in range(n):
            i = rng.integers(n); h = s[(i - 1) % n] + s[(i + 1) % n]
            s[i] = 1 if rng.random() < 1 / (1 + np.exp(-2 * beta * h)) else -1
        if t >= 500: xs.append(s.copy())
    return np.array(xs, float) - 0.0

def wilson_cowan(rng, n=6, dt=0.1, sub=2):
    S = lambda v: 1 / (1 + np.exp(-v))
    E = rng.random(n) * 0.1; I = rng.random(n) * 0.1; C = (rng.random((n, n)) < 0.4) * 0.5; np.fill_diagonal(C, 0)
    xs = []
    for t in range(T * sub + 2000):
        dE = -E + S(16 * E - 12 * I + C @ E - 4 + rng.normal(0, 1.0, n))
        dI = -I + S(15 * E - 3 * I - 3.7 + rng.normal(0, 1.0, n))
        E = E + dt * dE; I = I + dt * dI
        if t >= 2000 and (t - 2000) % sub == 0: xs.append(np.r_[E, I])
    return standardise(np.array(xs))

def fitzhugh(rng, n=8, dt=0.05, sub=4, c=0.1):
    v = rng.normal(size=n); w = rng.normal(size=n); xs = []
    for t in range(T * sub + 4000):
        dv = v - v ** 3 / 3 - w + 0.5 + c * (np.roll(v, 1) - 2 * v + np.roll(v, -1)) + 0.3 * rng.normal(size=n) / np.sqrt(dt)
        dw = 0.08 * (v + 0.7 - 0.8 * w)
        v = v + dt * dv; w = w + dt * dw
        if t >= 4000 and (t - 4000) % sub == 0: xs.append(v.copy())
    return standardise(np.array(xs))

def var1(rng, n=12):
    A = rng.normal(size=(n, n)); A = 0.8 * A / np.max(np.abs(np.linalg.eigvals(A)))
    x = np.zeros(n); xs = []
    for t in range(T + 500):
        x = A @ x + rng.normal(size=n)
        if t >= 500: xs.append(x.copy())
    return standardise(np.array(xs))

def gauss_ma(rng, n=12):
    return me.simulate_isotropic(T, n, {2: 0.24, 3: 0.24}, rng)

SYSTEMS = {"Lorenz": lorenz, "Rossler": rossler, "Kuramoto": kuramoto, "Logistic CML": logistic_cml,
           "Henon (coupled)": henon, "Ising (Glauber)": ising, "Wilson-Cowan": wilson_cowan,
           "FitzHugh-Nagumo": fitzhugh, "VAR(1) Gaussian": var1, "Gaussian MA {2,3}": gauss_ma}


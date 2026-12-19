"""Estimation experiments (MotifDepth). Usage: python code/run_experiments.py <experiment> [<experiment> ...]
Each experiment appends rows to data/R_<experiment>.csv and skips (condition, kind, rep) rows that already
exist, so an interrupted run resumes where it stopped.

Experiments
  main        S={2,3} isotropic, n=12: MotifDepth vs all edge-only baselines (eFC over all edge pairs, cumulant edge trispectrum,
              matched-support exhaustive search, cumulant-based adaptive order selection)
              and node-access references; T = 5k, 10k (100+100 pairs), 20k, 40k (200+200 pairs).
  calib       null calibration with 1000 null pairs; permutation test, cross-fitting, Holm, block size (nb = 20, 40, 80).
  depth       two-lag supports {k,k+1} (depth 3..15), a = 0.24, T = 20k and 100k; ordering combination and other variants.
  amp         lag magnitude weak/medium/strong at depth 5 and 7.
  lagsets     2..6 lags in the support.
  cov         isotropic, anisotropic and full matrix lag covariances; projected the projected matrix statistic statistic.
  channels    n = 2, 3, 8, 16, 32, 64.
  obs         diagonal edges observed vs off-diagonal edges only, n = 2, 3, 12.
  infinite    VAR(1), VAR(2), VARMA(1,1) and state-space models (gauge and non-sign-family changes).
  robust      noise (white, impulsive, coloured), MCAR and burst missingness.
  ablation    components of mdp.
  order2      directed (lead-lag reversal) and magnitude differences at order 2: complete versus partial order-2 family.
  cert        certificates (format 1) with estimation evidence and decision certificates.
"""
import sys, os, time, itertools, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_core as md, motifdepth_estimation as me, motifdepth_baselines as mb, motifdepth_procedure as mdp, stats_tools as st

OUT = os.environ.get("EXP_OUT", "data")
QUICK = int(os.environ.get("EXP_QUICK", "0"))
def out_path(exp): return os.path.join(OUT, f"R_{exp}.csv")

def done_keys(exp):
    p = out_path(exp)
    if not os.path.exists(p): return set(), []
    d = pd.read_csv(p); d["kind"] = d["kind"].fillna("null")
    return set(zip(d.cond, d.kind, d.rep)), d.to_dict("records")

def save(exp, rows):
    pd.DataFrame(rows).to_csv(out_path(exp), index=False)

def seed_of(*parts):
    import hashlib
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:12], 16)

# ------------------------------------------------------------------ process generators
def iso_pair(T, n, S, mags, b, kind, rng):
    lagsA = dict(zip(S, mags)); lagsB = {p: m * (-1) ** bb for p, m, bb in zip(S, mags, b)} if kind == "alt" else lagsA
    return me.simulate_isotropic(T, n, lagsA, rng), me.simulate_isotropic(T, n, lagsB, rng)

def matrix_pair(T, n, S, mags, b, kind, rng, structure, cond_rng):
    lags = {}
    for p, m in zip(S, mags):
        if structure == "anisotropic": G = np.diag(m * cond_rng.uniform(0.5, 1.5, n))
        elif structure == "full":       # dense non-symmetric coupling on top of an isotropic part
            M = cond_rng.normal(size=(n, n)); G = m * (np.eye(n) + 0.5 * M / np.linalg.norm(M, 2))
        else: G = m * np.eye(n)
        lags[p] = G
    tot = sum(np.linalg.norm(G, 2) for G in lags.values())
    if tot > 0.48:
        for p in lags: lags[p] *= 0.48 / tot
    G0 = np.eye(n)
    lagsB = mdp.sign_family(lags, S, b) if kind == "alt" else lags
    return mdp.simulate_matrix(T, G0, lags, rng), mdp.simulate_matrix(T, G0, lagsB, rng)

def var_sim(T, A_list, M_list, rng, n, burn=500, C=None, meas=0.0):
    """VARMA: x(t) = sum_i A_i x(t-i) + e(t) + sum_j M_j e(t-j); with C: state-space observation x = C s + v."""
    Tt = T + burn; e = rng.standard_normal((Tt, A_list[0].shape[0])); s = np.zeros_like(e)
    p = len(A_list); q = len(M_list)
    for t in range(Tt):
        v = e[t].copy()
        for j, M in enumerate(M_list):
            if t - j - 1 >= 0: v += M @ e[t - j - 1]
        for i, A in enumerate(A_list):
            if t - i - 1 >= 0: v += A @ s[t - i - 1]
        s[t] = v
    s = s[burn:]
    if C is not None: s = s @ C.T + meas * rng.standard_normal((T, C.shape[0]))
    return s / s.std(0)

def rand_stable(n, radius, rng):
    M = rng.normal(size=(n, n)); ev = np.max(np.abs(np.linalg.eigvals(M))); return radius * M / ev

# ------------------------------------------------------------------ method sets
def run_variants(XA, XB, variants, S_known=None):
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB); n = XA.shape[1]; res = {}
    for name, kw in variants.items():
        t0 = time.perf_counter(); o = mdp.motifdepth(EA, EB, iu, n, **{"order2": "extended", **kw})
        res[name] = dict(status=o["status"], Dhat=o["Dhat"], p=o["p_global"], p1=o.get("p_order1"), p2=o.get("p_order2"),
                         p3=o.get("p_lattice"), S=str(o.get("S_hat")), reason=o.get("reason", ""), d=o.get("effect_d", np.nan),
                         ncand=o.get("n_candidates", 0), time=time.perf_counter() - t0)
    return res, (EA, EB, iu)

def flat(res):
    row = {}
    for name, r in res.items():
        for k, v in r.items(): row[f"{name}|{k}"] = v
    return row

DEFAULT = {"motifdepth": dict()}

def loop(exp, conds, make_pair, variants, npairs, extra=None):
    """conds: list of (cond_name, params dict). make_pair(params, kind, rng) -> (XA, XB).
    variants: dict, or a function of params, or a function of (params, kind, rep) returning a dict.
    npairs: int, function of params, or either of them returning a dict {kind: number of pairs}.
    EXP_CONDS (comma-separated condition names) and EXP_KINDS (alt, null) restrict a run to some conditions or pair
    kinds, e.g. to split one experiment over two processes with different EXP_OUT folders; results do not depend on
    the split, because every row has its own seed."""
    import inspect
    only = [c for c in os.environ.get("EXP_CONDS", "").split(",") if c]
    if only: conds = [c for c in conds if c[0] in only]
    keys, rows = done_keys(exp); t0 = time.time()
    for cname, prm in conds:
        npr_all = npairs(prm) if callable(npairs) else npairs
        kinds = [k for k in os.environ.get("EXP_KINDS", "alt,null").split(",") if k]
        for kind in kinds:
            npr = npr_all.get(kind, 0) if isinstance(npr_all, dict) else npr_all
            if QUICK: npr = min(npr, QUICK)
            for rep in range(npr):
                if (cname, kind, rep) in keys: continue
                rng = np.random.default_rng(seed_of(exp, cname, kind, rep))
                XA, XB = make_pair(prm, kind, rng)
                if callable(variants):
                    v = variants(prm, kind, rep) if len(inspect.signature(variants).parameters) == 3 else variants(prm)
                else: v = variants
                res, E = run_variants(XA, XB, v)
                row = dict(exp=exp, cond=cname, kind=kind, rep=rep, **{k: v_ for k, v_ in prm.items() if not isinstance(v_, (list, dict, np.ndarray))},
                           params=json.dumps({k: (v_ if not isinstance(v_, np.ndarray) else v_.tolist()) for k, v_ in prm.items()}, default=str))
                row.update(flat(res))
                if extra is not None: row.update(extra(prm, XA, XB, E))
                rows.append(row)
                if len(rows) % 20 == 0: save(exp, rows)
        save(exp, rows); print(exp, cname, round(time.time() - t0, 1), flush=True)
    save(exp, rows)

# ------------------------------------------------------------------ experiments
def exp_main():
    rmot = mb.make_random_motifs(np.random.default_rng(999))
    exh = [w[2] for w in me.candidate_walks(list(range(1, 7)), 5)]
    edge = {"Static edge mean": mb.f_edge_mean, "Edge FC (eFC, all edge pairs)": mb.f_efc_full,
            "Edge time-series autocovariance": mb.f_lag_edge, "Co-fluctuation RSS": mb.f_rss,
            "Edge bispectrum (3rd-order cumulants)": mb.f_edge_bisp, "Edge trispectrum (4th-order cumulants)": mb.f_edge_trisp_cum,
            "Graph spectral signature": mb.f_graph_spec, "Graphlet degree signature": mb.f_graphlet,
            "Temporal network motifs": mb.f_temporal_motif, "Random order-5 motifs": mb.f_motif_set(rmot),
            "Exhaustive cycle motifs (order<=5)": mb.f_motif_set(exh)}
    node = {"[node] Pearson correlation": mb.g_pearson, "[node] Lagged correlation": mb.g_lagcorr,
            "[node] Partial correlation": mb.g_partial, "[node] Node bispectrum": mb.g_bisp, "[node] Node trispectrum": mb.g_trisp_cum}
    def extra(prm, XA, XB, E):
        EA, EB, iu = E; n = XA.shape[1]; XhA = me.gauge_lift(EA, iu, n); XhB = me.gauge_lift(EB, iu, n); r = {}
        for name, f in edge.items():
            t0 = time.perf_counter(); r[name + "|p"] = mb.two_sample_p(f(EA, iu, n, XhA), f(EB, iu, n, XhB))[0]; r[name + "|time"] = time.perf_counter() - t0
        t0 = time.perf_counter(); p, F, S = mb.matched_exhaustive_p(EA, EB, iu, n)
        r["Matched-support exhaustive cycles|p"] = p; r["Matched-support exhaustive cycles|time"] = time.perf_counter() - t0
        r["Matched-support exhaustive cycles|n_motifs"] = F
        t0 = time.perf_counter(); p, sel, ps = mb.cumulant_adaptive_p(EA, EB, iu, n)
        r["Cumulant adaptive order selection|p"] = p; r["Cumulant adaptive order selection|time"] = time.perf_counter() - t0
        r["Cumulant adaptive order selection|order"] = sel
        for name, g in node.items():
            t0 = time.perf_counter(); r[name + "|p"] = mb.two_sample_p(g(XA), g(XB))[0]; r[name + "|time"] = time.perf_counter() - t0
        return r
    conds = [(f"T{T}", dict(T=T, n=12)) for T in [5000, 10000, 20000, 40000]]
    loop("main", conds, lambda p, k, r: iso_pair(p["T"], 12, [2, 3], [0.24, 0.24], [1, 0], k, r), DEFAULT,
         lambda p: 200 if p["T"] >= 20000 else 100, extra)

def exp_calib():
    """Null calibration with 1000 null pairs and 200 alternative pairs at 20k samples. Every pair runs the default
    procedure, one ordering per lattice vector, the partial order-2 family, the block-permutation test and
    cross-fitting; the first 200 pairs of each kind also run Holm's procedure and 20 or 80 blocks."""
    full = {"motifdepth": dict(), "single_ordering": dict(n_orderings=1), "partial_order2": dict(n_orderings=1, order2="partial"),
            "permutation": dict(test="perm"), "crossfit": dict(crossfit=True)}
    extra_v = {"holm": dict(weights=None), "nb20": dict(nb=20), "nb80": dict(nb=80)}
    def variants(p, kind, rep): return {**full, **(extra_v if rep < 200 else {})}
    conds = [("T20000", dict(T=20000))]
    loop("calib", conds, lambda p, k, r: iso_pair(p["T"], 12, [2, 3], [0.24, 0.24], [1, 0], k, r), variants, {"alt": 200, "null": 1000})

def exp_depth():
    conds = []
    for k in range(1, 8):
        S = [k, k + 1]; b = [1, 0] if (k + 1) % 2 == 1 else [0, 1]     # flip the lag whose partner is odd (the parity corollary)
        D = md.depth_bfs(S, b); assert D == 2 * k + 1
        for T in [20000, 100000]:
            conds.append((f"S{k}{k+1}_T{T}", dict(T=T, S=S, b=b, D=D)))
    variants = lambda p: ({"motifdepth": dict(), "motifdepth_single": dict(n_orderings=1), "motifdepth_diag": dict(mode="diag", n_orderings=1),
                           "motifdepth_oracleS": dict(S_known=p["S"])}
                          if p["T"] <= 20000 else {"motifdepth": dict(), "motifdepth_single": dict(n_orderings=1)})
    loop("depth", conds, lambda p, kd, r: iso_pair(p["T"], 12, p["S"], [0.24, 0.24], p["b"], kd, r), variants,
         lambda p: 100)

def exp_amp():
    conds = []
    for S, b, D in [([2, 3], [1, 0], 5), ([3, 4], [0, 1], 7)]:
        assert md.depth_bfs(S, b) == D
        for lab, a in [("weak", 0.12), ("medium", 0.18), ("strong", 0.24)]:   # 0.25 is the spectral-positivity limit for two equal lags
            conds.append((f"D{D}_{lab}", dict(T=20000, S=S, b=b, D=D, a=a)))
    loop("amp", conds, lambda p, k, r: iso_pair(p["T"], 12, p["S"], [p["a"], p["a"]], p["b"], k, r), DEFAULT, 100)

def exp_lagsets():
    sets = {2: ([2, 3], [1, 0]), 3: ([1, 3, 4], [0, 0, 1]), 4: ([1, 2, 4, 5], [0, 1, 0, 0]), 5: ([1, 2, 3, 5, 6], [0, 0, 1, 0, 0]),
            6: ([1, 2, 3, 4, 5, 6], [0, 1, 0, 0, 0, 0])}
    conds = []
    for r_, (S, b) in sets.items():
        D = md.depth_bfs(S, b); conds.append((f"r{r_}", dict(T=50000, S=S, b=b, D=D, r=r_)))
    def mk(p, k, rng):
        mags = [0.45 / len(p["S"])] * len(p["S"]); return iso_pair(p["T"], 12, p["S"], mags, p["b"], k, rng)
    loop("lagsets", conds, mk, lambda p: {"motifdepth": dict(max_candidates=60), "motifdepth_oracleS": dict(S_known=p["S"], max_candidates=60)}, 100)

def exp_cov():
    conds = [(f"{s}", dict(T=20000, structure=s, n=12)) for s in ["isotropic", "anisotropic", "full"]]
    # longer recordings for the non-isotropic structures, whose mean single-channel cycle product is about 1/4 of the
    # isotropic one at equal spectral norm
    conds += [(f"{s}_T100000", dict(T=100000, structure=s, n=12)) for s in ["anisotropic", "full"]]
    def mk(p, k, rng):
        return matrix_pair(p["T"], 12, [2, 3], [0.24, 0.24], [1, 0], k, rng, p["structure"], np.random.default_rng(7))
    variants = lambda p: ({"motifdepth": dict(), "motifdepth_single": dict(n_orderings=1), "motifdepth_diag": dict(mode="diag", n_orderings=1),
                            "motifdepth_projected": dict(mode="projected")} if p["T"] <= 20000 else
                          {"motifdepth": dict(), "motifdepth_single": dict(n_orderings=1)})
    loop("cov", conds, mk, variants, 100)

def exp_channels():
    conds = [(f"n{n}", dict(T=20000, n=n)) for n in [2, 3, 8, 16, 32, 64]]
    loop("channels", conds, lambda p, k, r: iso_pair(p["T"], p["n"], [2, 3], [0.24, 0.24], [1, 0], k, r), DEFAULT, 100)

def exp_obs():
    conds = [(f"n{n}", dict(T=20000, n=n)) for n in [2, 3, 12]]
    variants = {"diag_observed": dict(), "offdiag_only": dict(diag=False)}
    loop("obs", conds, lambda p, k, r: iso_pair(p["T"], p["n"], [2, 3], [0.24, 0.24], [1, 0], k, r), variants, 100)

def exp_infinite():
    n = 6; crng = np.random.default_rng(11)
    A1 = rand_stable(n, 0.6, crng); A2a = rand_stable(n, 0.3, crng); A2b = rand_stable(n, 0.3, crng); M1 = rand_stable(n, 0.5, crng)
    F = rand_stable(4, 0.7, crng); C = crng.normal(size=(n, 4))
    models = {
        "VAR1_flipA_gauge": (lambda k, r: var_sim(20000, [A1], [], r, n), lambda k, r: var_sim(20000, [-A1 if k == "alt" else A1], [], r, n)),
        "VAR2_flipA2": (lambda k, r: var_sim(20000, [0.5 * A1, A2a], [], r, n), lambda k, r: var_sim(20000, [0.5 * A1, -A2a if k == "alt" else A2a], [], r, n)),
        "VARMA11_flipM": (lambda k, r: var_sim(20000, [A1], [M1], r, n), lambda k, r: var_sim(20000, [A1], [-M1 if k == "alt" else M1], r, n)),
        "StateSpace_flipF_gauge": (lambda k, r: var_sim(20000, [F], [], r, 4, C=C, meas=0.5), lambda k, r: var_sim(20000, [-F if k == "alt" else F], [], r, 4, C=C, meas=0.5)),
    }
    conds = [(m, dict(T=20000, model=m)) for m in models]
    def mk(p, k, rng):
        fa, fb = models[p["model"]]; return fa(k, rng), fb(k, rng)
    loop("infinite", conds, mk, DEFAULT, 100)

def exp_robust():
    conds = [("none", dict(T=20000, kind_="none", level=0.0))]
    for f in ["gaussian", "impulsive", "colored"]:
        for lv in [0.25, 0.5, 1.0]: conds.append((f"{f}_{lv}", dict(T=20000, kind_=f, level=lv)))
    for lv in [0.1, 0.2, 0.3]: conds.append((f"mcar_{lv}", dict(T=20000, kind_="mcar", level=lv)))
    for lv in [0.1, 0.2, 0.3]: conds.append((f"burst_{lv}", dict(T=20000, kind_="burst", level=lv)))
    def corrupt(X, p, rng):
        k, lv = p["kind_"], p["level"]
        if k == "gaussian": return X + lv * rng.standard_normal(X.shape)
        if k == "impulsive": return X + lv * rng.standard_normal(X.shape) * (rng.random(X.shape) < 0.05) / np.sqrt(0.05)
        if k == "colored":
            e = rng.standard_normal(X.shape); y = np.zeros_like(e)
            for t in range(len(e)): y[t] = (0.8 * y[t - 1] if t else 0) + e[t]
            return X + lv * y / y.std(0)
        if k == "mcar":            # missing instants; the series is closed up (windows spanning a gap are lost)
            keep = rng.random(len(X)) >= lv; Y = X.copy(); Y[~keep] = np.nan; return Y     # missing instants (NaN, ignored by every statistic)
        if k == "burst":           # missing bursts of 50 samples covering a fraction lv of the record
            Y = X.copy(); nbu = int(lv * len(X) / 50)
            for s in rng.integers(0, len(X) - 50, size=nbu): Y[s:s + 50] = np.nan
            return Y
        return X
    def mk(p, k, rng):
        XA, XB = iso_pair(p["T"], 12, [2, 3], [0.24, 0.24], [1, 0], k, rng)
        return corrupt(XA, p, rng), corrupt(XB, p, rng)
    loop("robust", conds, mk, {"motifdepth": dict()}, 100)

def exp_ablation():
    variants = {"full": dict(), "single_ordering": dict(n_orderings=1), "mean4": dict(n_orderings=4, combine="mean"),
                "crossfit": dict(crossfit=True), "holm_equal": dict(weights=None), "no_whitening": dict(whiten=False),
                "diag_motif": dict(mode="diag", n_orderings=1), "oracle_support": dict(S_known=[2, 3]), "partial_order2": dict(order2="partial"),
                "permutation": dict(test="perm"), "nb20": dict(nb=20), "nb80": dict(nb=80)}
    loop("ablation", [("T20000", dict(T=20000))], lambda p, k, r: iso_pair(p["T"], 12, [2, 3], [0.24, 0.24], [1, 0], k, r), variants, 100)

def exp_order2():
    """Order-2 differences that the partial order-2 family cannot see. Reversal: Gamma_1^A has entries a on the
    sub-diagonal (x_{i+1}(t+1) driven by x_i(t)) and Gamma_1^B = (Gamma_1^A)^T (direction reversed); the exact depth
    is 2 because Cov(E_jj(t+1), E_ii(t)) = 2 (Gamma_1)_{ji}^2 differs, while the diagonal autocovariances and the
    mean off-diagonal autocovariance coincide. Magnitude: isotropic lag-2 magnitude 0.24 against 0.12 (both families
    see it). 100 alternative and 100 null pairs per condition, T = 20k."""
    def reversal_pair(T, n, a, kind, rng):
        G = np.zeros((n, n)); G[np.arange(1, n), np.arange(n - 1)] = a
        GB = G.T.copy() if kind == "alt" else G
        return mdp.simulate_matrix(T, np.eye(n), {1: G}, rng), mdp.simulate_matrix(T, np.eye(n), {1: GB}, rng)
    conds = [("reversal_n12", dict(T=20000, n=12, structure="reversal", D=2)), ("reversal_n3", dict(T=20000, n=3, structure="reversal", D=2)),
             ("magnitude_n12", dict(T=20000, n=12, structure="magnitude", D=2))]
    def mk(p, k, rng):
        if p["structure"] == "reversal": return reversal_pair(p["T"], p["n"], 0.24, k, rng)
        lagsA = {2: 0.24, 3: 0.24}; lagsB = {2: 0.12, 3: 0.24} if k == "alt" else lagsA
        return me.simulate_isotropic(p["T"], p["n"], lagsA, rng), me.simulate_isotropic(p["T"], p["n"], lagsB, rng)
    loop("order2", conds, mk, {"motifdepth": dict(), "partial_order2": dict(order2="partial")}, 100)

def exp_cert():
    """Certificates (format 1) for seven cases, written to certificates/. Five cases carry estimation evidence from one
    pair of recordings (T = 50k, 12 channels) and the full decision certificate of the procedure (gzip-compressed JSON);
    the identical pair (b = 0) and a depth-15 pair are oracle certificates."""
    import certificate as cg, gzip
    from fractions import Fraction
    os.makedirs("certificates", exist_ok=True); rows = []
    for f in os.listdir("certificates"):
        if f.startswith("cert_"): os.remove(os.path.join("certificates", f))
    cases = [([2, 3], [1, 0], True), ([1, 2], [0, 1], True), ([1, 3], [1, 0], True), ([3, 5, 7], [0, 1, 0], True), ([1, 2], [1, 0], True),
             ([1, 2], [0, 0], False), ([7, 8], [0, 1], False)]
    for S, b, with_est in cases:
        mags = [0.15] * 3 if len(S) == 3 else [0.24] * len(S)
        est = None; o = None
        if with_est:
            rng = np.random.default_rng(seed_of("cert", tuple(S), tuple(b)))
            XA, XB = iso_pair(50000, 12, S, mags, b, "alt", rng)
            EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB)
            o = mdp.motifdepth(EA, EB, iu, 12, certify="full", order2="extended")
            walk = None
            if not md.is_gauge(S, b):
                ell, steps = md.depth_bfs(S, b, True); ev = o["certificate"].get("evidence")
                if o["status"] == "distinguishable" and ev and ev["family"] == "lattice" and ev["feature"]["order"] == ell:
                    # the statistic that separated the recordings: certify its walk and reuse its block means
                    walk = ev["feature"]["steps"]
                    est = cg.estimation_evidence(np.array(ev["block_means_A"]), np.array(ev["block_means_B"]), ev["bonferroni_factor"], decision=o["certificate"])
                else:
                    W = mdp.whitening_matrix(EA, EB, iu, 12); YA = me.motif_series(mdp.lift(EA, iu, 12, W), steps); YB = me.motif_series(mdp.lift(EB, iu, 12, W), steps)
                    est = cg.estimation_evidence(mdp.blocks(YA), mdp.blocks(YB), max(1, o["n_candidates"]), decision=o["certificate"])
                est.update(motifdepth_status=o["status"], motifdepth_Dhat=(None if not np.isfinite(o["Dhat"]) else int(o["Dhat"])))
        c = cg.generate_certificate(S, b, mags=[Fraction(m).limit_denominator(1000) for m in mags], estimation=est, walk=walk if with_est else None)
        tag = f"S{'-'.join(map(str, S))}_b{''.join(map(str, b))}"
        if with_est and est is None:                      # gauge pair: the decision certificate is stored separately
            dfn = f"certificates/decision_{tag}_T50k.json.gz"
            with gzip.open(dfn, "wt") as fh: json.dump(o["certificate"], fh)
        fn = f"certificates/cert_{tag}" + ("_T50k.json.gz" if est is not None else ".json")
        op = gzip.open if fn.endswith(".gz") else open
        with op(fn, "wt") as fh: json.dump(c, fh, indent=None if fn.endswith(".gz") else 1)
        bt = (est or {}).get("bootstrap", {})
        rows.append(dict(S=str(S), b=str(b), gauge=c["gauge"], identical=c["identical"], depth=c["depth"],
                         motifdepth_status=(o or {}).get("status"), motifdepth_Dhat=(o or {}).get("Dhat"), p_global=(o or {}).get("p_global"),
                         est=bt.get("estimate"), ci_lo=(bt.get("ci95") or [None, None])[0], ci_hi=(bt.get("ci95") or [None, None])[1],
                         d=(est or {}).get("effect_d"), p_sep=(est or {}).get("p_bonferroni"),
                         exact=c.get("estimation_motif", {}).get("exact_difference_abs"), file=fn,
                         decision_file=(f"certificates/decision_{tag}_T50k.json.gz" if with_est and est is None else "")))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out_path("cert"), index=False)
    # archived manifest of evidence digests (the verifier compares certificates with it)
    man = {}
    for r in rows:
        for key in ("file", "decision_file"):
            fn = r.get(key)
            if not fn: continue
            op = gzip.open if fn.endswith(".gz") else open
            with op(fn, "rt") as fh: c = json.load(fh)
            e = c.get("estimation", {})
            man[os.path.basename(fn)] = dict(estimation=e.get("evidence_sha256"), decision=(e.get("decision") or (c if c.get("type") == "decision" else {})).get("evidence_sha256"))
    with open("certificates/MANIFEST.json", "w") as fh: json.dump(man, fh, indent=1)

EXPS = {k[4:]: v for k, v in globals().items() if k.startswith("exp_")}
if __name__ == "__main__":
    for e in sys.argv[1:]: EXPS[e]()

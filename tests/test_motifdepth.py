"""Unit tests for MotifDepth (run with: python -m pytest -q tests)."""
import os, sys, json, itertools, subprocess
from fractions import Fraction
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.join(HERE, "..", "code")
sys.path.insert(0, CODE)
import motifdepth_core as md, motifdepth_estimation as me, motifdepth_procedure as mdp, certificate as cg

def test_two_lag_law_matches_search():
    for p, q in itertools.permutations(range(1, 9), 2):
        for flip, b in (("p", [1, 0]), ("q", [0, 1])):
            assert md.two_lag_formula(p, q, flip) == md.depth_bfs([p, q], b) == md.depth_brute([p, q], b, box=max(p, q) + 1)

def test_bfs_equals_ilp_and_bounds():
    rng = np.random.default_rng(0)
    for _ in range(60):
        r = int(rng.integers(2, 5)); S = sorted(rng.choice(np.arange(1, 13), size=r, replace=False).tolist())
        b = rng.integers(0, 2, size=r).tolist()
        D = md.depth_bfs(S, b); assert D == md.depth_ilp(S, b)
        assert np.isinf(D) == md.is_gauge(S, b)
        if np.isfinite(D): assert 3 <= D <= 2 * max(S) - 1

def test_lattice_walks_match_reference_enumeration():
    for S in ([2, 3], [1, 3, 4], [2, 5, 7]):
        lat, _ = mdp.lattice_walks(S, 2 * max(S) - 1, 10 ** 6)
        ref = [w for w in me.candidate_walks(S, 2 * max(S) - 1) if w[0] >= 3]
        assert sorted(tuple(w[1]) for w in lat) == sorted(tuple(w[1]) for w in ref)
        for L, z, seq in lat:
            assert sum(seq) == 0 and len(seq) == L

def _scalar_moment(times, g):
    v = [t for t in times for _ in (0, 1)]
    return md.hafnian(np.array([[g(a - b) for b in v] for a in v]))

def test_matrix_theorem_closed_form():
    rng = np.random.default_rng(1)
    for S, b in (([2, 3], [1, 0]), ([1, 3], [1, 0]), ([3, 5, 7], [0, 1, 0]), ([1, 2], [0, 1])):
        ell, steps = md.depth_bfs(S, b, True); mags = rng.uniform(0.05, 0.2, len(S)) * rng.choice([-1, 1], len(S))
        dA = {0: 1.0, **{p: m for p, m in zip(S, mags)}}; dB = {0: 1.0, **{p: m * (-1) ** bb for p, m, bb in zip(S, mags, b)}}
        gA = lambda k: dA.get(abs(k), 0.0); gB = lambda k: dB.get(abs(k), 0.0)
        pos = list(np.cumsum([0] + steps[:-1]))
        diff = _scalar_moment(pos, gA) - _scalar_moment(pos, gB)
        pred = 2 ** (ell + 1) * abs(np.prod([gA(s) for s in steps]))
        assert abs(abs(diff) - pred) <= 1e-9 * pred

def test_gauge_leaves_edges_unchanged():
    rng = np.random.default_rng(2); X = me.simulate_isotropic(500, 4, {2: 0.2, 3: 0.2}, rng)
    G = X * ((-1.0) ** np.arange(len(X)))[:, None]
    assert np.allclose(me.edges_from_nodes(X)[0], me.edges_from_nodes(G)[0])

def test_gauge_lift_reproduces_edge_products():
    rng = np.random.default_rng(3); X = me.simulate_isotropic(400, 5, {2: 0.2, 3: 0.2}, rng)
    E, iu = me.edges_from_nodes(X); Xh = me.gauge_lift(E, iu, 5)
    assert np.allclose(me.edges_from_nodes(Xh)[0], E)

def test_certificates_verify_and_tampering_fails(tmp_path):
    files = []
    for S, b in (([2, 3], [1, 0]), ([1, 3], [1, 0]), ([1, 2], [1, 0]), ([1, 2], [0, 0]), ([3, 4], [0, 1]), ([7, 8], [0, 1])):
        c = cg.generate_certificate(S, b, mags=[Fraction(1, 5)] * len(S)); f = tmp_path / f"c{len(files)}.json"
        f.write_text(json.dumps(c)); files.append(str(f))
    ok = subprocess.run([sys.executable, os.path.join(CODE, "verify_certificate.py")] + files, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout
    assert ok.stdout.count("FULLY_VERIFIED") == len(files)
    for field, val in (("depth", None), ("parity", None), ("identical", True)):
        c = json.loads(open(files[0]).read())
        c[field] = (c[field] + 2) if val is None else val
        bad = tmp_path / f"bad_{field}.json"; bad.write_text(json.dumps(c))
        r = subprocess.run([sys.executable, os.path.join(CODE, "verify_certificate.py"), str(bad)], capture_output=True, text=True)
        assert r.returncode == 1 and "VERIFICATION_FAILED" in r.stdout, (field, r.stdout)
    c = json.loads(open(files[0]).read()); c["separating_moment"]["edges"][0] = [0, 1, 0]; bad = tmp_path / "bad_moment.json"
    bad.write_text(json.dumps(c))
    assert subprocess.run([sys.executable, os.path.join(CODE, "verify_certificate.py"), str(bad)], capture_output=True).returncode == 1
    c = json.loads(open(files[0]).read()); c["note"] = "extra"; extra = tmp_path / "extra.json"; extra.write_text(json.dumps(c))
    r = subprocess.run([sys.executable, os.path.join(CODE, "verify_certificate.py"), str(extra)], capture_output=True, text=True)
    assert r.returncode == 2 and "PARTIALLY_VERIFIED" in r.stdout

def test_theorem3b_lag_convention():
    """E_A prod F_k - E_B prod F_k = 2^(l+1) prod_k w_k' Gamma_{-s_k} w_{k+1} with Gamma_k = E[x(t+k) x(t)'];
    the transposed lag gives a different value for non-symmetric lag matrices."""
    rng = np.random.default_rng(11); S, b, n = [1, 2], [0, 1], 3
    ell, steps = md.depth_bfs(S, b, True); t = md.walk_times(steps)
    G = {p: 0.1 * rng.normal(size=(n, n)) for p in S}; GB = {p: (-1) ** bb * G[p] for p, bb in zip(S, b)}
    W = [rng.normal(size=n) for _ in range(ell)]
    def lag(Gd, k): return np.eye(n) if k == 0 else (Gd[k] if k > 0 else Gd[-k].T) if abs(k) in Gd else np.zeros((n, n))
    def moment(Gd):
        v = [k for k in range(ell) for _ in (0, 1)]
        C = np.array([[W[a] @ lag(Gd, t[a] - t[c]) @ W[c] for c in v] for a in v])
        return md.hafnian(C)
    diff = moment(G) - moment(GB)
    good = 2 ** (ell + 1) * np.prod([W[k] @ lag(G, -(t[(k + 1) % ell] - t[k])) @ W[(k + 1) % ell] for k in range(ell)])
    wrong = 2 ** (ell + 1) * np.prod([W[k] @ lag(G, t[(k + 1) % ell] - t[k]) @ W[(k + 1) % ell] for k in range(ell)])
    assert abs(diff - good) <= 1e-10 * abs(good) and abs(diff - wrong) > 1e-3 * abs(good)

def test_offdiagonal_two_channels_tests_padded_order():
    rng = np.random.default_rng(5)
    XA = me.simulate_isotropic(20000, 2, {2: 0.24, 3: 0.24}, rng); XB = me.simulate_isotropic(20000, 2, {2: -0.24, 3: 0.24}, rng)
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB)
    o = mdp.motifdepth(EA, EB, iu, 2, diag=False, S_known=[2, 3], return_all=True)
    assert set(o["per_order"]) == {6}                  # the edge-observation parity theorem: two channels, off-diagonal edge only, odd depth 5 -> 6
    o = mdp.motifdepth(EA, EB, iu, 2, diag=True, S_known=[2, 3], return_all=True)
    assert set(o["per_order"]) == {5}

def test_complete_order2_family_sees_directed_reversal():
    rng = np.random.default_rng(6); n = 6; G = np.zeros((n, n)); G[np.arange(1, n), np.arange(n - 1)] = 0.3
    XA = mdp.simulate_matrix(20000, np.eye(n), {1: G}, rng); XB = mdp.simulate_matrix(20000, np.eye(n), {1: G.T.copy()}, rng)
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB)
    o = mdp.motifdepth(EA, EB, iu, n); assert o["status"] == "distinguishable" and o["Dhat"] == 2
    o = mdp.motifdepth(EA, EB, iu, n, order2="partial"); assert not (o["status"] == "distinguishable" and o["Dhat"] == 2)

def test_decision_certificate_and_variants():
    import verify_certificate as vc
    rng = np.random.default_rng(7)
    XA = me.simulate_isotropic(20000, 12, {1: 0.24, 2: 0.24}, rng); XB = me.simulate_isotropic(20000, 12, {1: 0.24, 2: -0.24}, rng)
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB)
    o = mdp.motifdepth(EA, EB, iu, 12, certify="full")
    state, _ = vc.verify(json.loads(json.dumps(o["certificate"]))); assert state == vc.FULL
    for kw in (dict(test="perm"), dict(crossfit=True), dict(n_orderings=1), dict(mode="projected")):
        r = mdp.motifdepth(EA, EB, iu, 12, **kw); assert r["status"] in ("distinguishable", "unresolved")

def test_outcomes():
    rng = np.random.default_rng(4)
    XA = me.simulate_isotropic(20000, 12, {1: 0.24, 2: 0.24}, rng); XB = me.simulate_isotropic(20000, 12, {1: 0.24, 2: -0.24}, rng)
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB)
    o = mdp.motifdepth(EA, EB, iu, 12)
    assert o["status"] == "distinguishable" and o["Dhat"] == 3
    g = mdp.motifdepth(EA, EA, iu, 12, S_known=[1, 2], b_known=[1, 0])
    assert g["status"] == "gauge-equivalent"

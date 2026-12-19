"""Tampering test of the independent verifier. Each field of a stored certificate is altered in turn and the
verifier state is recorded. Writes data/R_cert_tamper.csv (one row per alteration).

Expected outcome: every altered value gives VERIFICATION_FAILED, an added field that no rule covers gives
PARTIALLY_VERIFIED, and the unaltered certificate gives FULLY_VERIFIED. A consistent forgery of the estimation evidence
(block means changed and every statistic, the bootstrap and the digest recomputed) is PARTIALLY_VERIFIED when no
archived manifest lists the certificate and VERIFICATION_FAILED when certificates/MANIFEST.json is present."""
import copy, json, gzip, os, sys, shutil, tempfile
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_certificate as vc          # the verifier itself imports no MotifDepth module

def load(f):
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh: return json.load(fh)

def bump(x, rel=1e-3):
    return x * (1 + rel) + (rel if x == 0 else 0.0)

def alterations(c):
    e = c["estimation"]; dc = e["decision"]
    yield "depth", lambda d: d.update(depth=d["depth"] + 1)
    yield "lattice vector z", lambda d: d["z"].__setitem__(0, d["z"][0] + 1)
    yield "walk", lambda d: d.update(walk=d["walk"][1:] + d["walk"][:1])
    yield "positions", lambda d: d["positions"].__setitem__(1, d["positions"][1] + 1)
    yield "parity witness", lambda d: d.update(parity=d["parity"] + 2)
    yield "gauge flag", lambda d: d.update(gauge=True)
    yield "identical flag", lambda d: d.update(identical=True)
    yield "gauge pattern", lambda d: d.update(gauge_pattern=[1 - v for v in d["gauge_pattern"]])
    yield "separating moment (factors)", lambda d: d["separating_moment"]["edges"].__setitem__(0, [0, 1, 0])
    yield "separating moment (description)", lambda d: d["separating_moment"].update(description="E[E_01(0) ...]")
    yield "coloured motif (colours)", lambda d: d["estimation_motif"]["edges"].__setitem__(0, [0, 0, d["estimation_motif"]["edges"][0][2]])
    yield "exact difference (single channel)", lambda d: d["separating_moment"].update(exact_difference_abs="1/3")
    yield "exact difference (coloured cycle)", lambda d: d["estimation_motif"].update(exact_difference_abs="1/3")
    yield "magnitudes", lambda d: d["magnitudes"].update({next(iter(d["magnitudes"])): "1/5"})
    yield "block mean (A)", lambda d: d["estimation"]["block_means_A"].__setitem__(0, bump(d["estimation"]["block_means_A"][0], 0.5))
    yield "number of candidates", lambda d: d["estimation"].update(n_candidates=d["estimation"]["n_candidates"] + 1)
    yield "Welch t", lambda d: d["estimation"].update(welch_t=bump(d["estimation"]["welch_t"]))
    yield "Welch degrees of freedom", lambda d: d["estimation"].update(welch_df=bump(d["estimation"]["welch_df"]))
    yield "raw p value", lambda d: d["estimation"].update(p_raw=d["estimation"]["p_raw"] * 2)
    yield "Bonferroni p value", lambda d: d["estimation"].update(p_bonferroni=d["estimation"]["p_bonferroni"] * 2)
    yield "effect size", lambda d: d["estimation"].update(effect_d=bump(d["estimation"]["effect_d"]))
    yield "bootstrap estimate", lambda d: d["estimation"]["bootstrap"].update(estimate=bump(d["estimation"]["bootstrap"]["estimate"]))
    yield "bootstrap interval", lambda d: d["estimation"]["bootstrap"]["ci95"].__setitem__(0, bump(d["estimation"]["bootstrap"]["ci95"][0]))
    yield "bootstrap seed", lambda d: d["estimation"]["bootstrap"].update(seed=d["estimation"]["bootstrap"]["seed"] + 1)
    yield "decision status", lambda d: d["estimation"]["decision"].update(status="unresolved")
    yield "decision order", lambda d: d["estimation"]["decision"].update(Dhat=d["estimation"]["decision"]["Dhat"] + 1)
    yield "decision family p (order 2)", lambda d: d["estimation"]["decision"]["families"]["order2"].update(p=d["estimation"]["decision"]["families"]["order2"]["p"] / 10)
    yield "decision block mean (order 1)", lambda d: d["estimation"]["decision"]["all_block_means"]["order1"]["A"][0].__setitem__(0, 1e3)
    yield "decision candidate order", lambda d: d["estimation"]["decision"]["all_block_means"]["lattice"][0]["desc"][0].update(order=99)
    yield "decision weights", lambda d: d["estimation"]["decision"].update(weights=[0.8, 0.1, 0.1])
    yield "summary status", lambda d: d["estimation"].update(motifdepth_status="unresolved")
    D_ = lambda d: d["estimation"]["decision"]; EV = lambda d: d["estimation"]["decision"]["evidence"]
    yield "decision blocks per recording", lambda d: D_(d).update(nb=D_(d)["nb"] + 1)
    yield "decision cross-fitting flag", lambda d: D_(d).update(crossfit=not D_(d)["crossfit"])
    yield "decision number of channels", lambda d: D_(d).update(n=D_(d)["n"] + 1)
    yield "decision observation model", lambda d: D_(d).update(diag_observed=not D_(d)["diag_observed"])
    yield "decision order-2 family", lambda d: D_(d).update(order2="partial")
    yield "decision largest lag Kmax", lambda d: D_(d).update(Kmax=D_(d)["Kmax"] - 1)
    yield "decision projection pairs", lambda d: D_(d).update(projection_pairs=D_(d)["projection_pairs"] + 1)
    yield "decision reason", lambda d: D_(d).update(reason="support: fewer than two lags detected")
    yield "decision order bound", lambda d: D_(d).update(L_bound=D_(d)["L_bound"] + 2)
    yield "decision number of candidates", lambda d: D_(d).update(n_candidates=D_(d)["n_candidates"] - 1)
    yield "decision lattice candidates", lambda d: D_(d)["families"]["lattice"].update(n_candidates=D_(d)["families"]["lattice"]["n_candidates"] + 1)
    yield "decision support", lambda d: D_(d)["support"].__setitem__(0, D_(d)["support"][0] + [5])
    yield "decision format version", lambda d: D_(d).update(version=2)
    yield "evidence lattice vector", lambda d: EV(d)["feature"]["z"].__setitem__(0, EV(d)["feature"]["z"][0] + 1)
    yield "evidence walk steps", lambda d: EV(d)["feature"].update(steps=EV(d)["feature"]["steps"][1:] + EV(d)["feature"]["steps"][:1])
    yield "evidence statistic", lambda d: EV(d)["feature"].update(statistic="diag")
    yield "evidence half", lambda d: EV(d).update(half=1)
    yield "evidence Bonferroni factor", lambda d: EV(d).update(bonferroni_factor=EV(d)["bonferroni_factor"] + 1)
    yield "removed field (walk)", lambda d: d.pop("walk")
    yield "added field", lambda d: d.update(note="not part of the format")
    yield "added field (decision)", lambda d: D_(d).update(note="not part of the format")

def forged(c):
    """Consistent forgery: the block means of recording A are scaled and every statistic, the bootstrap and the
    evidence digest are recomputed, so that only an archived record of the digest can expose it."""
    d = copy.deepcopy(c); e = d["estimation"]; A = [1.5 * x for x in e["block_means_A"]]; B = e["block_means_B"]
    t, df, p, dd = vc._welch(A, B); k = e["n_candidates"]
    e.update(block_means_A=A, welch_t=t, welch_df=df, p_raw=p, p_bonferroni=min(1.0, p * k), effect_d=dd)
    est, lo, hi, se = vc._bootstrap(A, B, e["bootstrap"]["n_boot"], e["bootstrap"]["seed"])
    e["bootstrap"].update(estimate=est, ci95=[lo, hi], se=se); e["evidence_sha256"] = vc.digest(dict(A=A, B=B))
    return d

def state_on_disk(c, name, with_manifest):
    """Verifier state of a certificate written to a fresh folder, with or without the archived manifest."""
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, name)
        with gzip.open(path, "wt") as fh: json.dump(c, fh)
        if with_manifest: shutil.copy("certificates/MANIFEST.json", os.path.join(tmp, "MANIFEST.json"))
        st, R = vc.verify(c); vc.check_manifest(path, c, R); return R.state()
    finally: shutil.rmtree(tmp)

def main():
    base = "certificates/cert_S2-3_b10_T50k.json.gz"; c = load(base); rows = []
    state, _ = vc.verify(copy.deepcopy(c)); rows.append(dict(alteration="none", state=state))
    for name, f in alterations(c):
        d = copy.deepcopy(c)
        try: f(d); state, _ = vc.verify(d)
        except Exception as exc: state = vc.FAILED
        rows.append(dict(alteration=name, state=state)); print(name, state, flush=True)
    # consistent forgery of a certificate whose estimation evidence is not the decision's separating statistic
    base2 = "certificates/cert_S3-5-7_b010_T50k.json.gz"; c2 = load(base2); name2 = os.path.basename(base2)
    fewer = copy.deepcopy(c2); fewer["estimation"].update(n_candidates=1, p_bonferroni=fewer["estimation"]["p_raw"])
    for label, cc, man in [("unaltered (manifest)", c2, True), ("candidate count 1 with matching Bonferroni p", fewer, True),
                           ("consistent forgery (no manifest)", forged(c2), False), ("consistent forgery (manifest)", forged(c2), True)]:
        st = state_on_disk(cc, name2, man); rows.append(dict(alteration=label, state=st)); print(label, st, flush=True)
    D = pd.DataFrame(rows); D.to_csv("data/R_cert_tamper.csv", index=False)
    print(D.state.value_counts().to_dict())

if __name__ == "__main__":
    main()

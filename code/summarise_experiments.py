"""Summaries of the estimation experiments (data/R_*.csv), the surrogate study (E16b) and the matrix-theorem checks
(E17) used by the summaries and figures. summarise_experiments() returns a dict R2 and writes
data/summary_*.csv."""
import os, json
import numpy as np, pandas as pd
import stats_tools as st

ALPHA = 0.05

def _load(name):
    p = f"data/R_{name}.csv"
    if not os.path.exists(p): return None
    d = pd.read_csv(p); d["kind"] = d["kind"].fillna("null"); return d

def rate(flags):
    flags = np.asarray(flags, bool); k, n = int(flags.sum()), len(flags)
    lo, hi = st.wilson(k, n); return dict(k=k, n=n, rate=k / n if n else np.nan, lo=lo, hi=hi)

TRUE_DEPTH = {"main": lambda r: 5, "calib": lambda r: 5, "amp": lambda r: r["D"], "depth": lambda r: r["D"], "lagsets": lambda r: r["D"],
              "cov": lambda r: 5, "channels": lambda r: 5, "robust": lambda r: 5, "ablation": lambda r: 5, "order2": lambda r: 2,
              "obs": None, "infinite": None}

def obs_depth(n, variant):
    """the edge-observation parity theorem: with two channels and off-diagonal edges only, the observed graph is bipartite and the odd depth 5 rises to 6."""
    return 6 if (n == 2 and variant == "offdiag_only") else 5

def motifdepth_rates(d, variant="motifdepth", by="cond", truth=None):
    """Detection power (alt) and Type I (null) of a procedure variant: 'distinguishable' at any order counts as a
    rejection. With truth (a function of the row giving the exact depth), the correct-depth rate is the share of
    alternative pairs declared distinguishable at exactly that order."""
    out = []
    for c, g in d.groupby(by, sort=False):
        g = g[g[f"{variant}|status"].notna()]
        if not len(g): continue                       # variant not run under this condition
        a = g[g.kind == "alt"]; z = g[g.kind == "null"]
        ra = rate(a[f"{variant}|status"] == "distinguishable"); rz = rate(z[f"{variant}|status"] == "distinguishable")
        if truth is not None and len(a):
            Dt = np.array([truth(r) for r in a.to_dict("records")], float)
            rc = rate((a[f"{variant}|status"] == "distinguishable").values & (a[f"{variant}|Dhat"].astype(float).values == Dt))
        else: rc = dict(rate=np.nan, lo=np.nan, hi=np.nan)
        dh = a[a[f"{variant}|status"] == "distinguishable"][f"{variant}|Dhat"]
        reasons = z[z[f"{variant}|status"] == "unresolved"][f"{variant}|reason"].fillna("").astype(str).str.replace("sample size: no difference", "no difference", regex=False).str.split(":").str[0].value_counts().to_dict()
        out.append(dict(cond=c, variant=variant, power=ra["rate"], power_lo=ra["lo"], power_hi=ra["hi"], n_alt=ra["n"],
                        correct=rc["rate"], correct_lo=rc["lo"], correct_hi=rc["hi"],
                        typeI=rz["rate"], typeI_lo=rz["lo"], typeI_hi=rz["hi"], n_null=rz["n"],
                        Dhat_mode=float(dh.mode().iloc[0]) if len(dh) else np.nan, Dhat_share_mode=float((dh == dh.mode().iloc[0]).mean()) if len(dh) else np.nan,
                        Dhat_counts=json.dumps({str(k): int(v) for k, v in dh.value_counts().items()}),
                        unresolved_alt_reasons=json.dumps(a[a[f"{variant}|status"] == "unresolved"][f"{variant}|reason"].fillna("").astype(str).str.replace("sample size: no difference", "no difference", regex=False).str.split(":").str[0].value_counts().to_dict()),
                        time_med=float(g[f"{variant}|time"].median())))
    return pd.DataFrame(out)

def summarise_experiments():
    R2 = {}
    # ---------------- main comparison
    M = _load("main")
    if M is not None:
        meths = [c[:-2] for c in M.columns if c.endswith("|p") and not c.startswith("motifdepth")]
        if "Cumulant adaptive order selection|order" in M:            # correct order of the adaptive cumulant baseline
            R2["cumulant_order"] = {int(T): float(((g[g.kind == "alt"]["Cumulant adaptive order selection|order"]) == 5).mean()) for T, g in M.groupby("T")}
        rows = []
        for c, g in M.groupby("cond", sort=False):
            a, z = g[g.kind == "alt"], g[g.kind == "null"]
            T = int(g["T"].iloc[0])
            rv = rate(a["motifdepth|status"] == "distinguishable"); rz = rate(z["motifdepth|status"] == "distinguishable")
            rc = rate((a["motifdepth|status"] == "distinguishable") & (a["motifdepth|Dhat"] == 5))
            rows.append(dict(T=T, method="MotifDepth", power=rv["rate"], power_lo=rv["lo"], power_hi=rv["hi"], typeI=rz["rate"], typeI_lo=rz["lo"], typeI_hi=rz["hi"],
                             n_alt=rv["n"], n_null=rz["n"], time_ms=1e3 * g["motifdepth|time"].median(),
                             correct=rc["rate"], correct_lo=rc["lo"], correct_hi=rc["hi"],
                             Dhat5=float((a["motifdepth|Dhat"] == 5).mean()), Dhat_other=float(((a["motifdepth|status"] == "distinguishable") & (a["motifdepth|Dhat"] != 5)).mean())))
            for m in meths:
                ra = rate(a[m + "|p"] < ALPHA); rz = rate(z[m + "|p"] < ALPHA)
                rows.append(dict(T=T, method=m, power=ra["rate"], power_lo=ra["lo"], power_hi=ra["hi"], typeI=rz["rate"], typeI_lo=rz["lo"], typeI_hi=rz["hi"],
                                 n_alt=ra["n"], n_null=rz["n"], time_ms=1e3 * g[m + "|time"].median()))
        MS = pd.DataFrame(rows); MS.to_csv("data/summary_main.csv", index=False); R2["main"] = MS.to_dict("records")
        # paired McNemar: MotifDepth vs each edge-only baseline (alternative pairs)
        mc = []
        for c, g in M.groupby("cond", sort=False):
            a = g[g.kind == "alt"]; T = int(g["T"].iloc[0]); md_ = (a["motifdepth|status"] == "distinguishable").values
            for m in meths:
                if m.startswith("[node]"): continue
                b = (a[m + "|p"] < ALPHA).values; n01, n10, p = st.mcnemar_exact(md_, b)
                est, lo, hi = st.paired_diff_ci(md_.astype(float), b.astype(float), seed=T)
                mc.append(dict(T=T, method=m, md_only=n10, base_only=n01, p_mcnemar=p, diff=est, diff_lo=lo, diff_hi=hi))
        MC = pd.DataFrame(mc); MC.to_csv("data/summary_mcnemar.csv", index=False); R2["mcnemar"] = MC.to_dict("records")
    # ---------------- calibration: 1000 null pairs, permutation test, cross-fitting, Holm, block size
    C = _load("calib")
    if C is not None:
        vs = ["motifdepth", "single_ordering", "partial_order2", "permutation", "crossfit", "holm", "nb20", "nb80"]
        R2["calib"] = pd.concat([motifdepth_rates(C, v, truth=TRUE_DEPTH["calib"]) for v in vs if f"{v}|status" in C]).to_dict("records")
        z = C[C.kind == "null"]; W = dict(order1=0.1, order2=0.1, lattice=0.8); fam = {}
        for v in ["motifdepth", "single_ordering", "partial_order2", "permutation", "crossfit"]:
            zz = z[z[f"{v}|status"].notna()]
            f1 = zz[f"{v}|p1"] < W["order1"] * ALPHA; f2 = zz[f"{v}|p2"] < W["order2"] * ALPHA; f3 = zz[f"{v}|p3"] < W["lattice"] * ALPHA
            r_any = rate(f1 | f2 | f3)
            fam[v] = dict(n=int(len(zz)), order1=float(f1.mean()), order2=float(f2.mean()), lattice=float(f3.mean()), any=r_any["rate"],
                          any_lo=r_any["lo"], any_hi=r_any["hi"], k=r_any["k"])
        R2["calib_orders"] = fam
        pd.DataFrame(R2["calib"]).to_csv("data/summary_calib.csv", index=False)
    # ---------------- generic experiments
    for name in ["depth", "amp", "lagsets", "cov", "channels", "obs", "infinite", "robust", "ablation", "order2"]:
        d = _load(name)
        if d is None: continue
        variants = sorted({c.split("|")[0] for c in d.columns if c.endswith("|status")})
        parts = []
        for v in variants:
            tr = TRUE_DEPTH.get(name)
            if name == "obs": tr = (lambda vv: (lambda r: obs_depth(int(r["n"]), vv)))(v)
            parts.append(motifdepth_rates(d, v, truth=tr))
        S = pd.concat(parts)
        extra = d.groupby("cond", sort=False).first().reset_index()
        keep = ["cond"] + [c for c in ["T", "S", "D", "a", "r", "n", "structure", "model", "kind_", "level"] if c in extra.columns and c not in S.columns]
        S = S.merge(extra[keep], on="cond", how="left")
        S.to_csv(f"data/summary_{name}.csv", index=False); R2[name] = S.to_dict("records")
    # ---------------- effective signal of the covariance structures (same construction as run_experiments.matrix_pair)
    sig = {}
    for structure in ["isotropic", "anisotropic", "full"]:
        crng = np.random.default_rng(7); n = 12; lags = {}
        for p in (2, 3):
            m = 0.24
            if structure == "anisotropic": G = np.diag(m * crng.uniform(0.5, 1.5, n))
            elif structure == "full":
                Mx = crng.normal(size=(n, n)); G = m * (np.eye(n) + 0.5 * Mx / np.linalg.norm(Mx, 2))
            else: G = m * np.eye(n)
            lags[p] = G
        tot = sum(np.linalg.norm(G, 2) for G in lags.values())
        if tot > 0.48:
            for p in lags: lags[p] *= 0.48 / tot
        d2, d3 = np.abs(np.diag(lags[2])), np.abs(np.diag(lags[3]))
        sig[structure] = dict(norm=float(np.linalg.norm(lags[2], 2)), total=float(sum(np.linalg.norm(G, 2) for G in lags.values())), mean_diag=float((d2.mean() + d3.mean()) / 2),
                              cycle_ratio=float((d2 ** 3 * d3 ** 2).mean() / 0.24 ** 5))
    R2["cov_signal"] = sig
    # ---------------- nonlinear surrogate protocol
    if os.path.exists("data/E16b_nonlinear_surrogates.csv"):
        N = pd.read_csv("data/E16b_nonlinear_surrogates.csv")
        g = N.groupby(["system", "role"]).agg(n=("seed", "size"), reject=("D_hat", lambda s: float(np.isfinite(s).mean())),
                                              D_mode=("D_hat", lambda s: float(s.replace(np.inf, 99).mode().iloc[0])),
                                              kurt=("excess_kurtosis", "mean"), gauge=("gauge_max_abs_edge_diff", "max"),
                                              p2_med=("p2", "median"), p3_med=("p3", "median")).reset_index()
        g.to_csv("data/summary_nonlinear.csv", index=False); R2["nonlinear"] = g.to_dict("records")
    # ---------------- certificates and matrix theorem checks
    if os.path.exists("data/R_cert.csv"): R2["cert"] = pd.read_csv("data/R_cert.csv").to_dict("records")
    if os.path.exists("data/R_cert_tamper.csv"):
        Tm = pd.read_csv("data/R_cert_tamper.csv"); special = ["none", "added field", "added field (decision)", "unaltered (manifest)",
                                                                "consistent forgery (no manifest)", "consistent forgery (manifest)"]
        alt = Tm[~Tm.alteration.isin(special)]; st_ = lambda a: str(Tm[Tm.alteration == a].state.iloc[0]) if (Tm.alteration == a).any() else ""
        R2["tamper"] = dict(n_alter=int(len(alt)), n_failed=int((alt.state == "VERIFICATION_FAILED").sum()),
                            unaltered=st_("none"), added=st_("added field"), added_decision=st_("added field (decision)"),
                            unaltered_manifest=st_("unaltered (manifest)"), forgery_nomanifest=st_("consistent forgery (no manifest)"),
                            forgery_manifest=st_("consistent forgery (manifest)"), alterations=alt.alteration.tolist())
    if os.path.exists("data/E17_matrix_identifiability.csv"):
        E = pd.read_csv("data/E17_matrix_identifiability.csv")
        R2["thm6"] = E.groupby("test").agg(n=("rel_err", "size"), max_rel_err=("rel_err", "max"), ell_min=("ell", "min"), ell_max=("ell", "max"),
                                           n_dims=("n", lambda s: sorted(s.unique().tolist()))).reset_index().to_dict("records")
        X = pd.read_csv("data/E17_exhaustive_matrix.csv"); R2["thm6_ex"] = X.to_dict("records")
        T2 = E[E.test == "T2_matrix_projection"]
        if "min_eig" in T2 and "min_eig" in X:
            R2["thm6_pos"] = dict(min_bound=float(min(T2.norm_bound.min(), X.norm_bound.min())), min_eig=float(min(T2.min_eig.min(), X.min_eig.min())),
                                  n_families=int(len(T2) + X.groupby(["S", "b", "kind"]).ngroups))
    if os.path.exists("data/E17_per_instant_exact.csv"):
        P4 = pd.read_csv("data/E17_per_instant_exact.csv")
        asym = P4[~P4.symmetric_lags]
        R2["thm6_t4"] = dict(n=len(P4), exact=int(P4.exact_equal.sum()), nonzero=int(P4.nonzero.sum()), ell_min=int(P4.ell.min()), ell_max=int(P4.ell.max()),
                             n_asym=int(len(asym)), transposed_equal_asym=int(asym.transposed_formula_equal.sum()), positivity=int(P4.positivity_certified.sum()),
                             min_bound=float(P4.positivity_bound.min()), min_eig=float(P4.min_eig_grid.min()),
                             n_dims=sorted(P4.n.unique().tolist()), n_anti=int((P4.kind == "antisymmetric").sum()), n_mixed=int((P4.kind == "mixed").sum()),
                             n_supports=int(P4.S.astype(str).str.cat(P4.b.astype(str)).nunique()))
    if os.path.exists("data/R_eeg.csv"):
        E = pd.read_csv("data/R_eeg.csv", keep_default_na=False, na_values=[""])
        E["Dhat"] = pd.to_numeric(E["Dhat"], errors="coerce").replace([np.inf], np.nan)
        rows = []
        for (prep, kind), g in E.groupby(["prep", "kind"], sort=False):
            r = rate(g.status == "distinguishable")
            orders = g.loc[g.status == "distinguishable", "Dhat"].dropna().astype(int).value_counts().sort_index().to_dict()
            fams = g.loc[g.status == "distinguishable", "separating_family"].value_counts().to_dict()
            rows.append(dict(prep=prep, kind=kind, n=r["n"], k=r["k"], rate=r["rate"], lo=r["lo"], hi=r["hi"],
                             orders=json.dumps({str(k_): int(v) for k_, v in orders.items()}), families=json.dumps(fams),
                             median_time_s=float(g.time_s.median()), T=int(g["T"].iloc[0]), nb=int(g["nb"].iloc[0])))
        R2["eeg"] = rows; R2["eeg_rows"] = E.to_dict("records")
        pd.DataFrame(rows).to_csv("data/summary_eeg.csv", index=False)
    return R2

if __name__ == "__main__":
    import sys; sys.path.insert(0, "code"); R2 = summarise_experiments()
    for k, v in R2.items(): print(k, (len(v) if hasattr(v, "__len__") else v))

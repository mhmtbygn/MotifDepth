# Figures of the estimation experiments: finite-sample comparison, depth and sample complexity, robustness and
# observation models, nonlinear systems (Fourier-surrogate rank test) and certificates with independent verification.
# Executed by make_figures.py in a namespace that already holds np, pd, plt, mpl, fs, nx, json, the fig9_11 helpers
# (_brain_net, chord_diagram, make_graph) and st (stats_tools).
import json, subprocess, sys, os, gzip

def _rates(d, col_status=None, col_p=None):
    a, z = d[d.kind == "alt"], d[d.kind == "null"]
    fa = (a[col_status] == "distinguishable") if col_status else (a[col_p] < 0.05)
    fz = (z[col_status] == "distinguishable") if col_status else (z[col_p] < 0.05)
    ka, na = int(fa.sum()), len(fa); kz, nz = int(fz.sum()), len(fz)
    return ka / max(na, 1), st.wilson(ka, na), kz / max(nz, 1), st.wilson(kz, nz)

SHORT = {"Exhaustive cycle motifs (order<=5)": "Exhaustive cycles \u2264 5", "Random order-5 motifs": "Random order-5 motifs",
         "Edge trispectrum (4th-order cumulants)": "Edge trispectrum (4th cum.)", "Edge bispectrum (3rd-order cumulants)": "Edge bispectrum (3rd cum.)",
         "Edge time-series autocovariance": "Edge autocovariance", "Edge FC (eFC, all edge pairs)": "eFC (all edge pairs)", "Co-fluctuation RSS": "Co-fluctuation RSS",
         "Graph spectral signature": "Graph spectral signature", "Graphlet degree signature": "Graphlet degree signature", "Temporal network motifs": "Temporal network motifs",
         "Static edge mean": "Static edge mean", "[node] Lagged correlation": "Lagged correlation *", "[node] Pearson correlation": "Pearson correlation *",
         "[node] Partial correlation": "Partial correlation *", "[node] Node bispectrum": "Node bispectrum *", "[node] Node trispectrum": "Node trispectrum *",
         "Matched-support exhaustive cycles": "Matched-support exhaustive", "Cumulant adaptive order selection": "Cumulant order selection"}

def figure_finite():
    d = pd.read_csv("data/R_main.csv"); d["kind"] = d["kind"].fillna("null"); Ts = sorted(d["T"].unique())
    meths = [c[:-2] for c in d.columns if c.endswith("|p") and not c.startswith("motifdepth")]   # motifdepth|p is MotifDepth itself
    edge = [m for m in meths if not m.startswith("[node]")]; node = [m for m in meths if m.startswith("[node]")]
    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_axes([0.08, 0.57, 0.4, 0.36])
    sty = [("MotifDepth", None, fs.OURS, "o", 2.0, "-"), ("Matched-support exhaustive", "Matched-support exhaustive cycles", fs.SYS_A, "v", 1.2, "-"),
           ("Exhaustive cycles \u2264 5", "Exhaustive cycle motifs (order<=5)", fs.TEAL, "s", 1.2, "-"),
           ("Random order-5 motifs", "Random order-5 motifs", fs.ORANGE, "^", 1.2, "-"), ("Lagged correlation (node access)", "[node] Lagged correlation", fs.GREY, "D", 1.2, "--")]
    for lab, m, c, mk, lw, ls in sty:
        pw, lo, hi = [], [], []
        for T in Ts:
            g = d[d["T"] == T]; p, (l, h), _, _ = _rates(g, "motifdepth|status") if m is None else _rates(g, col_p=m + "|p")
            pw.append(p); lo.append(l); hi.append(h)
        ax.fill_between(Ts, lo, hi, color=c, alpha=0.15, lw=0); ax.plot(Ts, pw, marker=mk, color=c, lw=lw, ms=4, label=lab, ls=ls)
    others = [m for m in edge if m not in ("Exhaustive cycle motifs (order<=5)", "Random order-5 motifs", "Matched-support exhaustive cycles")]
    best = [max(_rates(d[d["T"] == T], col_p=m + "|p")[0] for m in others) for T in Ts]
    ax.plot(Ts, best, color=fs.SYS_B, lw=1.0, marker="x", ms=4, label=f"Best of {len(others)} other edge baselines")
    ax.axhline(0.05, color="k", lw=0.5, ls=":"); ax.text(Ts[-1], -0.045, "\u03b1 = 0.05", fontsize=7, ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_xticks(Ts); ax.set_xticklabels([f"{T//1000}k" for T in Ts]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel("Recording length T (samples)"); ax.set_ylabel("Detection power, 95% Wilson band"); ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", fontsize=7, bbox_to_anchor=(-0.02, -0.17), ncol=2, columnspacing=1.0, handlelength=1.8)
    fs.letter(ax, "a", dx=-0.14)
    ax = fig.add_axes([0.665, 0.57, 0.31, 0.36]); Tm = 20000 if 20000 in Ts else Ts[-1]; g = d[d["T"] == Tm]
    allm = [("MotifDepth", None)] + [(SHORT.get(m, m), m) for m in edge] + [(SHORT.get(m, m), m) for m in node]
    pw = []; t1 = []
    for lab, m in allm:
        r = _rates(g, "motifdepth|status") if m is None else _rates(g, col_p=m + "|p"); pw.append(r[0]); t1.append(r[2])
    y = np.arange(len(allm))[::-1]
    cols = [fs.OURS if m is None else (fs.GREY if m.startswith("[node]") else fs.SKY) for _, m in allm]
    ax.barh(y + 0.18, pw, height=0.34, color=cols, label="power"); ax.barh(y - 0.18, t1, height=0.34, color="white", edgecolor=fs.DGREY, hatch="////", lw=0.5, label="Type I error")
    ax.set_yticks(y); ax.set_yticklabels([lab for lab, _ in allm], fontsize=7); ax.axvline(0.05, color="k", lw=0.5, ls=":"); ax.set_xlim(0, 1.02)
    na = int((g.kind == "alt").sum()); nz = int((g.kind == "null").sum())
    ax.set_xlabel(f"Rate at T = {Tm//1000}k ({na} alt / {nz} null pairs)"); ax.legend(loc="lower right", fontsize=7)
    ax.text(1.0, -0.25, "* node access (not edge-only)", transform=ax.transAxes, ha="right", fontsize=7, color=fs.DGREY)
    fs.letter(ax, "b", dx=-0.62)
    ax = fig.add_axes([0.08, 0.08, 0.4, 0.26]); a = d[d.kind == "alt"]
    cats = [("D\u0302 = 5 (correct)", lambda s, D: (s == "distinguishable") & (D == 5), fs.OURS),
            ("unresolved", lambda s, D: s == "unresolved", fs.LGREY), ("other order", lambda s, D: (s == "distinguishable") & (D != 5), fs.SYS_B)]
    bottom = np.zeros(len(Ts))
    for lab, f, c in cats:
        frac = np.array([f(a[a["T"] == T]["motifdepth|status"], a[a["T"] == T]["motifdepth|Dhat"]).mean() for T in Ts])
        ax.bar(range(len(Ts)), frac, bottom=bottom, color=c, width=0.6, label=lab); bottom += frac
    z = d[d.kind == "null"]; fp = [(z[z["T"] == T]["motifdepth|status"] == "distinguishable").mean() for T in Ts]
    ax.plot(range(len(Ts)), fp, "k_", ms=14, mew=1.5, label="detection under null")
    ax.set_xticks(range(len(Ts))); ax.set_xticklabels([f"{T//1000}k" for T in Ts]); ax.set_xlabel("Recording length T")
    ax.set_ylabel("Share of alternative pairs"); ax.set_ylim(0, 1.36); ax.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=0.8)
    fs.letter(ax, "c", dx=-0.14)
    ax = fig.add_axes([0.665, 0.08, 0.31, 0.26]); g = d[d["T"] == Tm]
    tm = [("MotifDepth", 1e3 * g["motifdepth|time"].median())] + [(SHORT.get(m, m), 1e3 * g[m + "|time"].median()) for m in edge]
    tm = sorted(tm, key=lambda x: x[1])
    ax.barh(range(len(tm)), [t for _, t in tm], color=[fs.OURS if l == "MotifDepth" else fs.SKY for l, _ in tm])
    ax.set_yticks(range(len(tm))); ax.set_yticklabels([l for l, _ in tm], fontsize=7); ax.set_xscale("log")
    ax.set_xlabel(f"Median time per pair (ms), T = {Tm//1000}k"); fs.letter(ax, "d", dx=-0.62)
    return fig

def figure_depth():
    D = pd.read_csv("data/R_depth.csv"); D["kind"] = D["kind"].fillna("null")
    M = pd.read_csv("data/sample_complexity_model.csv")
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_axes([0.08, 0.58, 0.38, 0.35])
    for T, c, mk in [(20000, fs.SYS_A, "o"), (100000, fs.OURS, "s")]:
        g = D[D["T"] == T]; ds = sorted(g.D.unique()); pw = []; lo = []; hi = []
        for dd in ds:
            p, (l, h), _, _ = _rates(g[g.D == dd], "motifdepth|status"); pw.append(p); lo.append(l); hi.append(h)
        ax.fill_between(ds, lo, hi, color=c, alpha=0.15, lw=0); ax.plot(ds, pw, marker=mk, color=c, lw=1.4, ms=4, label=f"observed, T = {T//1000}k")
        m = M[(M.a == 0.24) & (M["T"] == T) & (M.statistic == "gls")].sort_values("D"); ax.plot(m.D, m.pred_power, color=c, lw=1.0, ls="--", label=f"model, T = {T//1000}k")
    ax.axhline(0.05, color="k", lw=0.5, ls=":"); ax.set_xticks(range(3, 16, 2)); ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Motif depth D (two-lag supports, a = 0.24)"); ax.set_ylabel("Power, 95% Wilson band"); ax.legend(loc="upper right", fontsize=7)
    fs.letter(ax, "a", dx=-0.17)
    ax = fig.add_axes([0.6, 0.58, 0.37, 0.35])
    for a_, c in [(0.12, fs.SKY), (0.18, fs.ORANGE), (0.24, fs.OURS)]:
        m = M[(M.a == a_) & (M["T"] == 20000) & (M.statistic == "gls")].sort_values("D")
        ax.fill_between(m.D, m.T80_lo, m.T80_hi, color=c, alpha=0.2, lw=0); ax.semilogy(m.D, m.T80, "o-", color=c, ms=3.5, lw=1.2, label=f"a = {a_}")
    ax.axhline(2e4, color=fs.GREY, lw=0.6, ls=":"); ax.text(15.3, 1.5e4, "20k", fontsize=7, ha="right", va="top", color=fs.DGREY)
    ax.axhline(1e5, color=fs.GREY, lw=0.6, ls=":"); ax.text(15.3, 1.4e5, "100k", fontsize=7, ha="right", va="bottom", color=fs.DGREY)
    ax.set_xlabel("Motif depth D"); ax.set_ylabel(r"Model length for 80% power, $T_{80}$"); ax.legend(loc="upper left", fontsize=7)
    ax.set_xticks(range(3, 16, 2)); fs.letter(ax, "b", dx=-0.2)
    ax = fig.add_axes([0.08, 0.09, 0.38, 0.33]); g = D[D["T"] == 20000]
    vs = [("motifdepth", "default (GLS orderings)", fs.OURS), ("motifdepth_single", "one ordering", fs.TEAL), ("motifdepth_diag", "single-channel squares", fs.ORANGE), ("motifdepth_oracleS", "known support", fs.GREY)]
    ds = sorted(g.D.unique()); w = 0.2
    for k, (v, lab, c) in enumerate(vs):
        if f"{v}|status" not in g: continue
        pw = [_rates(g[g.D == dd], f"{v}|status")[0] for dd in ds]
        ax.bar(np.arange(len(ds)) + (k - 1.5) * w, pw, width=w, color=c, label=lab)
    ax.set_xticks(range(len(ds))); ax.set_xticklabels([str(int(x)) for x in ds]); ax.set_xlabel("Motif depth D (T = 20k)"); ax.set_ylabel("Power")
    ax.set_ylim(0, 1.25); ax.legend(loc="upper right", fontsize=7, ncol=2, columnspacing=0.8); fs.letter(ax, "c", dx=-0.17)
    ax = fig.add_axes([0.6, 0.09, 0.37, 0.33])
    if os.path.exists("data/R_amp.csv"):
        Am = pd.read_csv("data/R_amp.csv"); Am["kind"] = Am["kind"].fillna("null")
        for Dd, c, mk in [(5, fs.OURS, "o"), (7, fs.TEAL, "s")]:
            g = Am[Am.D == Dd]; xs = sorted(g.a.unique()); pw = [_rates(g[g.a == x], "motifdepth|status")[0] for x in xs]
            ax.plot(xs, pw, marker=mk, color=c, lw=1.3, ms=4, label=f"D = {Dd}, observed")
            m = M[(M.D == Dd) & (M["T"] == 20000) & (M.statistic == "gls")].sort_values("a"); ax.plot(m.a, m.pred_power, color=c, lw=1.0, ls="--", label=f"D = {Dd}, model")
    ax.axhline(0.05, color="k", lw=0.5, ls=":"); ax.set_xlabel("Lag magnitude a (T = 20k)"); ax.set_ylabel("Power"); ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper left", fontsize=7); fs.letter(ax, "d", dx=-0.2)
    return fig

def figure_robust():
    R = pd.read_csv("data/R_robust.csv"); R["kind"] = R["kind"].fillna("null")
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_axes([0.08, 0.58, 0.38, 0.35]); base = R[R.cond == "none"]
    for f, c, mk, lab in [("gaussian", fs.SYS_A, "o", "white Gaussian"), ("impulsive", fs.ORANGE, "s", "impulsive"), ("colored", fs.SYS_B, "^", "coloured AR(1), \u03c6 = 0.8")]:
        lv = [0.0, 0.25, 0.5, 1.0]; P = []; L = []; H = []
        for l in lv:
            g = base if l == 0 else R[R.cond == f"{f}_{l}"]; p, (lo, hi), _, _ = _rates(g, "motifdepth|status"); P.append(p); L.append(lo); H.append(hi)
        ax.fill_between(lv, L, H, color=c, alpha=0.13, lw=0); ax.plot(lv, P, marker=mk, color=c, lw=1.3, ms=4, label=lab)
    ax.set_xlabel(r"Noise standard deviation $\sigma$"); ax.set_ylabel("Power (any order)"); ax.set_ylim(-0.02, 1.05); ax.legend(loc="center right", fontsize=7)
    fs.letter(ax, "a", dx=-0.17)
    ax = fig.add_axes([0.6, 0.58, 0.37, 0.35]); conds = ["none", "gaussian_0.5", "impulsive_0.5", "colored_0.25", "colored_1.0"]
    labs = ["none", "Gauss.\n0.5", "impuls.\n0.5", "colour.\n0.25", "colour.\n1.0"]; bottom = np.zeros(len(conds))
    for lab, f_, c in [("D\u0302 = 2", lambda s, D: (s == "distinguishable") & (D == 2), fs.ORANGE), ("D\u0302 = 5", lambda s, D: (s == "distinguishable") & (D == 5), fs.OURS),
                       ("other", lambda s, D: (s == "distinguishable") & ~D.isin([2, 5]), fs.SYS_B), ("unresolved", lambda s, D: s == "unresolved", fs.LGREY)]:
        fr = np.array([f_(R[(R.cond == c_) & (R.kind == "alt")]["motifdepth|status"], R[(R.cond == c_) & (R.kind == "alt")]["motifdepth|Dhat"]).mean() for c_ in conds])
        ax.bar(range(len(conds)), fr, bottom=bottom, color=c, width=0.6, label=lab); bottom += fr
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(labs, fontsize=7); ax.set_ylabel("Share of alternative pairs"); ax.set_ylim(0, 1.3)
    ax.legend(loc="upper center", ncol=4, fontsize=7, columnspacing=0.6, handlelength=1.0); fs.letter(ax, "b", dx=-0.2)
    ax = fig.add_axes([0.08, 0.09, 0.38, 0.33])
    for kind_, c, mk, lab in [("mcar", fs.OURS, "o", "MCAR instants"), ("burst", fs.TEAL, "s", "bursts of 50 samples")]:
        lv = [0.0, 0.1, 0.2, 0.3]; P = []; T1 = []
        for l in lv:
            g = base if l == 0 else R[R.cond == f"{kind_}_{l}"]; r = _rates(g, "motifdepth|status"); P.append(r[0]); T1.append(r[2])
        ax.plot(lv, P, marker=mk, color=c, lw=1.3, ms=4, label=f"power, {lab}"); ax.plot(lv, T1, marker=mk, color=c, lw=0.8, ls="--", mfc="white", ms=4, label=f"Type I, {lab}")
    ax.axhline(0.05, color="k", lw=0.5, ls=":"); ax.set_xlabel(r"Missing fraction $\rho$"); ax.set_ylabel("Rate"); ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7); fs.letter(ax, "c", dx=-0.17)
    ax = fig.add_axes([0.6, 0.09, 0.37, 0.33])
    if os.path.exists("data/R_channels.csv"):
        C = pd.read_csv("data/R_channels.csv"); C["kind"] = C["kind"].fillna("null"); ns = sorted(C.n.unique())
        P = [_rates(C[C.n == n_], "motifdepth|status")[0] for n_ in ns]; T1 = [_rates(C[C.n == n_], "motifdepth|status")[2] for n_ in ns]
        ax.plot(ns, P, "o-", color=fs.OURS, lw=1.3, ms=4, label="power, diagonal edges observed")
        ax.plot(ns, T1, "o--", color=fs.OURS, lw=0.8, mfc="white", ms=4, label="Type I")
    if os.path.exists("data/R_obs.csv"):
        O = pd.read_csv("data/R_obs.csv"); O["kind"] = O["kind"].fillna("null"); ns = sorted(O.n.unique())
        P = [_rates(O[O.n == n_], "offdiag_only|status")[0] for n_ in ns]
        ax.plot(ns, P, "s-", color=fs.TEAL, lw=1.3, ms=4, label="power, off-diagonal edges only")
    ax.set_xscale("log", base=2); ax.set_xticks([2, 3, 8, 16, 32, 64]); ax.set_xticklabels(["2", "3", "8", "16", "32", "64"])
    ax.axhline(0.05, color="k", lw=0.5, ls=":"); ax.set_xlabel("Number of channels n (T = 20k)"); ax.set_ylabel("Rate"); ax.set_ylim(-0.03, 1.5); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(loc="upper left", fontsize=7, borderaxespad=0.2, labelspacing=0.3); fs.letter(ax, "d", dx=-0.2)
    return fig

def figure_nonlinear():
    N = pd.read_csv("data/E16b_nonlinear_surrogates.csv"); systems = list(dict.fromkeys(N.system))
    fig = plt.figure(figsize=(7.2, 3.8))
    ax = fig.add_axes([0.2, 0.25, 0.22, 0.66]); d = N[N.role == "data"]
    M = np.array([[np.median(-np.log10(d[d.system == s][c])) for c in ("p2", "p3")] for s in systems])
    im_ = ax.imshow(M, cmap="magma_r", aspect="auto", vmin=0, vmax=2)
    for i in range(len(systems)):
        for j in range(2): ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 1.4 else "k")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["order 2", "order 3"]); ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([s.replace("Rossler", "R\u00f6ssler").replace("Henon", "H\u00e9non") for s in systems], fontsize=7)
    cb = fig.colorbar(im_, ax=ax, fraction=0.07, pad=0.04); cb.set_label(r"median $-\log_{10}p$ (rank test, $p\geq0.01$)", fontsize=7); cb.ax.tick_params(labelsize=7)
    ax.set_title("Recording vs 99 Fourier surrogates", fontsize=7.5); fs.letter(ax, "a", dx=-0.75)
    ax = fig.add_axes([0.56, 0.25, 0.2, 0.66]); y = np.arange(len(systems))[::-1]
    rd = [np.isfinite(N[(N.system == s) & (N.role == "data")].D_hat).mean() for s in systems]
    rs = [np.isfinite(N[(N.system == s) & (N.role == "surrogate_as_data")].D_hat).mean() if ((N.system == s) & (N.role == "surrogate_as_data")).any() else np.nan for s in systems]
    nd = [int((N[(N.system == s) & (N.role == "data")]).shape[0]) for s in systems]
    ax.barh(y + 0.18, rd, height=0.34, color=fs.OURS, label="recording")
    ax.barh(y - 0.18, np.nan_to_num(rs), height=0.34, color="white", edgecolor=fs.DGREY, hatch="////", lw=0.5, label="surrogate used as data")
    for yy, n_ in zip(y, nd): ax.text(1.02, yy, f"n={n_}", fontsize=7, va="center", color=fs.DGREY)
    ax.axvline(0.05, color="k", lw=0.5, ls=":"); ax.set_yticks(y); ax.set_yticklabels([]); ax.set_xlim(0, 1.0); ax.set_xlabel("Share rejected (Holm, \u03b1 = 0.05)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7); fs.letter(ax, "b", dx=-0.1)
    ax = fig.add_axes([0.86, 0.25, 0.12, 0.66])
    k = [N[(N.system == s) & (N.role == "data")].excess_kurtosis.mean() for s in systems]
    ax.barh(y, k, color=[fs.GREY if "Gaussian" in s else fs.ORANGE for s in systems], height=0.6)
    ax.axvline(0, color="k", lw=0.5); ax.set_yticks(y); ax.set_yticklabels([]); ax.set_xlabel("Excess kurtosis"); fs.letter(ax, "c", dx=-0.3)
    return fig

def figure_cert():
    CERT = pd.read_csv("data/R_cert.csv")
    ver = subprocess.run([sys.executable, "code/verify_certificate.py"] + list(CERT.file), capture_output=True, text=True).stdout
    def _load(f):
        op = gzip.open if f.endswith(".gz") else open
        with op(f, "rt") as fh: return json.load(fh)
    nrow = len(CERT); hrow = 0.84 / (nrow + 0.4)
    fig = plt.figure(figsize=(7.2, 6.4))
    ax = fig.add_axes([0.02, 0.56, 0.96, 0.4]); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fs.letter(ax, "a", dx=0.0, dy=0.99)
    cols = ["Case (flipped lag)", "Infinite case", "z*", "Walk", "D", "Exact |\u0394|", "Estimate [95% CI]", "D\u0302\u03b1", "Verifier"]
    xs = [0.012, 0.155, 0.245, 0.325, 0.47, 0.51, 0.62, 0.885, 0.955]
    ax.add_patch(Rectangle((0.0, 0.86), 1.0, 0.1, color=fs.BAND, lw=0))
    for x, c in zip(xs, cols): ax.text(x, 0.91, c, fontsize=7, va="center", ha="left" if x < 0.88 else "center", color=fs.BAND_TXT, fontweight="bold")
    bgs = [fs.PEACH, fs.BEIGE, fs.GREEN, fs.BLUE, fs.LAV]
    sci = lambda v: ("0" if v == 0 else f"{v:.1e}").replace("e-0", "e\u2212").replace("e+00", "")
    for i, r in CERT.iterrows():
        c = _load(r.file); y0 = 0.86 - (i + 1) * hrow
        ax.add_patch(Rectangle((0.0, y0 + 0.006), 1.0, hrow - 0.012, color=bgs[i % 5], lw=0)); yc = y0 + hrow / 2
        S = c["S"]; b = c["b"]; flipped = [p for p, bb in zip(S, b) if bb]
        case = "S={" + ",".join(map(str, S)) + "} (" + (",".join(map(str, flipped)) or "none") + ")"
        dh = "\u2014" if pd.isna(r.motifdepth_status) else ("unres." if not np.isfinite(float(r.motifdepth_Dhat)) else str(int(float(r.motifdepth_Dhat))))
        if c["gauge"]: vals = [case, "identical" if c.get("identical") else "gauge", "\u2014", "\u2014", "\u221e", "\u2014", "\u2014", dh, ""]
        else:
            ex = float(eval(c["estimation_motif"]["exact_difference_abs"].replace("/", "/"))) if "estimation_motif" in c else np.nan
            est = c.get("estimation", {}); bt = est.get("bootstrap", {})
            e_s = "\u2014" if not bt else f"{sci(bt['estimate'])} [{sci(bt['ci95'][0])}, {sci(bt['ci95'][1])}]"
            walk = "(" + ",".join(map(str, c["walk"])) + ")"
            if len(walk) > 22: walk = walk[:20] + "\u2026)"
            vals = [case, "no", "(" + ",".join(map(str, c["z"])) + ")", walk, str(c["depth"]), sci(ex), e_s, dh, ""]
        okv = f"{r.file}: FULLY_VERIFIED" in ver; vals[-1] = "full" if okv else ("partial" if f"{r.file}: PARTIALLY_VERIFIED" in ver else "failed")
        for k, (x, v) in enumerate(zip(xs, vals)):
            col = fs.OURS if k in (4, 7) else ((fs.GRN if okv else fs.RED) if k == 8 else "k")
            ax.text(x, yc, v, fontsize=7, va="center", ha="left" if x < 0.88 else "center", color=col, fontweight="bold" if k in (4, 7, 8) else "normal")
    ax.text(0.0, 0.03, "Exact |\u0394|: A\u2212B difference of the coloured cycle (rational arithmetic). Estimate: bootstrap of the 40 block means, T = 50k, 12 channels.\n"
            "D\u0302\u03b1: minimum statistically significant order; unres. = unresolved at T = 50k (not a claim of D = \u221e); \u2014 = oracle certificate only.\n"
            "Infinite case: identical (b = 0) or gauge (b = gauge pattern, the temporal-gauge theorem). Verifier: full = every field re-derived by the independent verifier.", fontsize=7, color=fs.DGREY, va="top")
    G = make_graph("Hierarchical modular", 64, 5); k = 8; modules = {u: u // 8 for u in range(64)}
    A = nx.to_numpy_array(G, nodelist=sorted(G.nodes())); T3 = (A @ A) * A
    edge_w = {(u, v): int(T3[u, v]) for u, v in G.edges()}; node_w = {u: int(T3[u].sum() // 2) for u in G.nodes()}
    ax = fig.add_axes([0.02, 0.0, 0.5, 0.48]); chord_diagram(ax, G, modules, edge_w, node_w, {m: f"M{m+1}" for m in range(k)})
    for i, (lab, cc) in enumerate([("in \u2265 3 triangles", fs.RED), ("in 2 triangles", fs.ORANGE), ("in 1 triangle", fs.YELLOW)]):
        ax.plot([-1.48, -1.36], [-1.12 - 0.1 * i] * 2, color=cc, lw=2); ax.text(-1.32, -1.12 - 0.1 * i, lab, fontsize=7, va="center")
    ax.text(0.62, -1.42, "bars: triangles per node", fontsize=7, color=fs.DGREY); fs.letter(ax, "b", dx=0.0, dy=0.98)
    ax = fig.add_axes([0.53, 0.06, 0.46, 0.44]); B = A.copy(); removed = []
    while np.trace(B @ B @ B) > 0.5:
        S3 = (B @ B) * B; i, j = np.unravel_index(np.argmax(np.triu(S3, 1)), S3.shape); B[i, j] = B[j, i] = 0; removed.append((i, j))
    rem = set(removed) | set((j, i) for i, j in removed)
    ecol = lambda u, v: (fs.RED, 1.6, 3) if (u, v) in rem else (fs.GREY, 0.45, 1)
    Gs = nx.Graph(); Gs.add_nodes_from(sorted(G.nodes())); Gs.add_edges_from(G.edges())
    _brain_net(ax, Gs, np.random.default_rng(77), f"Targeted set: {len(removed)} of {G.number_of_edges()} edges ({100*len(removed)/G.number_of_edges():.0f}%) raise $D_G$ from 3 to 4",
               ecol, [fs.MODULE_COLS[modules[u] % 8] for u in sorted(G.nodes())])
    fs.letter(ax, "c", dx=0.0, dy=0.98)
    return fig

# Figure: conceptual architecture of MotifDepth (run inside the analysis kernel; uses md, me, fs, pd, np, plt)
from matplotlib.patches import Rectangle

def figure1():
    W, H = 7.2, 8.9
    fig = plt.figure(figsize=(W, H))
    fx = lambda x: x / W
    fy = lambda y: y / H
    m = 0.06; gap = 0.03; pw = (W - 2 * m - 3 * gap) / 4; ph = 2.1
    # ---------------- band 1
    y = H - 0.42
    fs.band(fig, fx(m), fy(y), fx(W - 2 * m), fy(0.36), "Edge measurement",
            r"only instantaneous products $E_{ij}(t)=x_i(t)\,x_j(t)$ are observed")
    y0 = y - ph - 0.02
    cols = [fs.PEACH, fs.BEIGE, fs.GREEN, fs.BLUE]
    heads = ["Node dynamics", "Edge time series", "Temporal gauge", "Lag-covariance support"]
    for k in range(4):
        fs.panel_bg(fig, fx(m + k * (pw + gap)), fy(y0), fx(pw), fy(ph), cols[k], heads[k], header_h=0.13)
    rng = np.random.default_rng(4)
    X = me.simulate_isotropic(4096, 6, {2: 0.24, 3: 0.24}, rng)[:90]
    a = fig.add_axes([fx(m + 0.16), fy(y0 + 0.28), fx(pw - 0.26), fy(ph - 0.62)]); a.set_axis_off()
    tc = [fs.PINK, fs.SKY, fs.ORANGE, fs.TEAL]
    for i in range(4):
        a.plot(X[:, i] * 0.32 + i * 1.15, color=tc[i], lw=0.8)
        a.text(-3, i * 1.15, rf"$x_{i+1}$", fontsize=7.5, ha="right", va="center", color=fs.DGREY)
    a.annotate("", xy=(1, -0.07), xytext=(0, -0.07), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k"))
    a.text(0.0, -0.13, "Time", transform=a.transAxes, fontsize=7, va="top")
    a = fig.add_axes([fx(m + pw + gap + 0.27), fy(y0 + 0.3), fx(pw - 0.4), fy(ph - 0.72)])
    E, iu = me.edges_from_nodes(X[:, :4]); od = np.where(iu[0] != iu[1])[0]
    a.imshow(E[:, od].T, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2, interpolation="nearest")
    a.set_yticks(range(len(od))); a.set_yticklabels([f"{iu[0][o]+1}{iu[1][o]+1}" for o in od], fontsize=7); a.set_xticks([])
    for s in a.spines.values(): s.set_visible(False)
    a.tick_params(length=0); a.set_xlabel("Time", fontsize=7, labelpad=2)
    a.text(-0.34, 1.02, "edge", transform=a.transAxes, fontsize=7)
    a = fig.add_axes([fx(m + 2 * (pw + gap) + 0.1), fy(y0 + 0.1), fx(pw - 0.2), fy(ph - 0.42)]); a.set_axis_off()
    t = np.arange(40); xs = X[:40, 0]; g = xs * ((-1.0) ** t)
    a.plot(t, xs + 1.7, color=fs.SYS_A, lw=0.8); a.plot(t, g + 1.7, color=fs.SYS_B, lw=0.8, ls=(0, (2, 1)))
    a.text(0, 4.6, r"$x(t)$", color=fs.SYS_A, fontsize=7.5)
    a.text(16, 4.6, r"$(-1)^t\,x(t)$", color=fs.SYS_B, fontsize=7.5)
    a.plot(t, xs ** 2 - 2.6, color=fs.DGREY, lw=0.8)
    a.text(0, -0.55, "identical edges", fontsize=7, color=fs.DGREY)
    a.set_ylim(-3.2, 5.2)
    a = fig.add_axes([fx(m + 3 * (pw + gap) + 0.32), fy(y0 + 0.36), fx(pw - 0.44), fy(ph - 0.76)])
    ks = np.arange(0, 6); gA = np.array([1, 0, 0.24, 0.24, 0, 0]); gB = np.array([1, 0, -0.24, 0.24, 0, 0])
    a.vlines(ks - 0.13, 0, gA, color=fs.SYS_A, lw=1.6); a.plot(ks - 0.13, gA, "o", color=fs.SYS_A, ms=3)
    a.vlines(ks + 0.13, 0, gB, color=fs.SYS_B, lw=1.6); a.plot(ks + 0.13, gB, "s", color=fs.SYS_B, ms=3)
    a.axhline(0, color="k", lw=0.5); a.set_ylim(-0.4, 1.12); a.set_xticks(ks)
    a.set_xlabel("Lag k", labelpad=1); a.set_ylabel(r"$\gamma_k$", labelpad=1)
    a.text(1.5, 0.8, "A", color=fs.SYS_A, fontsize=7.5, fontweight="bold"); a.text(2.4, 0.8, "B", color=fs.SYS_B, fontsize=7.5, fontweight="bold")
    a.text(1.95, 0.8, "vs", fontsize=7, color=fs.DGREY)
    a.patch.set_alpha(0)
    fs.chevron(fig, 0.5, fy(y0 - 0.34), w=0.14, h=fy(0.28))
    # ---------------- band 2
    y = y0 - 0.36 - 0.42
    fs.band(fig, fx(m), fy(y), fx(W - 2 * m), fy(0.36), "Temporal lag graph construction",
            r"Cayley graph Cay($\mathbb{Z},\pm S$), sign labels $b$, parity expansion and relation lattice $\mathcal{L}(S)$")
    y1 = y - ph - 0.02
    heads = ["Cayley lag graph", "Parity-expanded graph", "Minimal odd closed walk", "Channel edge-colouring"]
    for k in range(4):
        fs.panel_bg(fig, fx(m + k * (pw + gap)), fy(y1), fx(pw), fy(ph), cols[k], heads[k], header_h=0.13)
    a = fig.add_axes([fx(m + 0.1), fy(y1 + 0.05), fx(pw - 0.2), fy(ph - 0.35)]); a.set_axis_off(); a.set_aspect("equal")
    N = 12; ang = np.pi / 2 - 2 * np.pi * np.arange(N) / N; P = np.c_[np.cos(ang), np.sin(ang)]
    for i in range(N):
        j = (i + 2) % N; a.plot(*P[[i, j]].T, color=fs.SYS_B, lw=0.9, ls=(0, (2, 1.2)), zorder=1)
        j = (i + 3) % N; a.plot(*P[[i, j]].T, color=fs.NAVY, lw=0.9, zorder=1)
    for i in range(N): fs.node(a, *P[i], 0.085, fs.ICE if i % 2 else fs.ROSE)
    for i in range(0, N, 3): a.text(*(P[i] * 1.25), str(i), ha="center", va="center", fontsize=7)
    a.plot([-1.2, -0.8], [-1.6, -1.6], color=fs.SYS_B, lw=1.0, ls=(0, (2, 1.2))); a.text(-0.7, -1.6, "lag 2 (sign differs)", va="center", fontsize=7)
    a.plot([-1.2, -0.8], [-1.9, -1.9], color=fs.NAVY, lw=1.0); a.text(-0.7, -1.9, "lag 3", va="center", fontsize=7)
    a.set_xlim(-1.45, 1.45); a.set_ylim(-2.1, 1.4)
    a = fig.add_axes([fx(m + pw + gap + 0.12), fy(y1 + 0.2), fx(pw - 0.24), fy(ph - 0.55)]); a.set_axis_off()
    pos = np.arange(-2, 4)
    for par in (0, 1):
        for x in pos:
            for s, c, flip in [(2, fs.SYS_B, 1), (3, fs.NAVY, 0)]:
                y2 = x + s
                if -2 <= y2 <= 3:
                    a.plot([x, y2], [par, par ^ flip], color=c, lw=0.6, alpha=0.5, zorder=1, ls=(0, (2, 1)) if flip else "-")
    steps = [3, -2, -2, 3, -2]; xx = [0]; pp = [0]
    for s in steps: xx.append(xx[-1] + s); pp.append(pp[-1] ^ (1 if abs(s) == 2 else 0))
    a.plot(xx, pp, color=fs.OURS, lw=1.8, zorder=2)
    for par in (0, 1):
        for x in pos: fs.node(a, x, par, 0.13, fs.LAV if par == 0 else fs.ROSE, z=4)
    for x in pos: a.text(x, -0.38, str(x), ha="center", va="top", fontsize=7)
    a.set_xlim(-2.6, 3.6); a.set_ylim(-1.2, 2.0); a.set_aspect("equal")
    a.text(-2.5, 1.25, "parity 1", fontsize=7); a.text(-2.5, -1.05, "parity 0  (position)", fontsize=7)
    a.text(0.8, 1.72, "start (0,0) \u2192 end (0,1)", fontsize=7, ha="center", color=fs.OURS)
    a = fig.add_axes([fx(m + 2 * (pw + gap) + 0.1), fy(y1 + 0.15), fx(pw - 0.2), fy(ph - 0.5)]); a.set_axis_off()
    a.plot([-0.5, 6.5], [0, 0], color=fs.DGREY, lw=0.6)
    seq = [0, 2, 4, 6, 3, 0]
    for k in range(5):
        x0, x1 = seq[k], seq[k + 1]; lag = abs(x1 - x0)
        fs.arc(a, x0, x1, 0, 0.27 * lag * (1 if k < 3 else -1), fs.SYS_B if lag == 2 else fs.NAVY, lw=1.3, ls=(0, (2, 1)) if lag == 2 else "-")
    for t_ in range(7):
        fs.node(a, t_, 0, 0.17, fs.ICE if t_ in seq else "white", z=5)
        a.text(t_ + 0.0, 0.0, str(t_), ha="center", va="center", fontsize=6.5 if False else 7, zorder=6)
    a.set_xlim(-0.7, 6.7); a.set_ylim(-1.7, 1.6); a.set_aspect("equal")
    a.text(3, 1.28, "3\u00d7(+2) + 2\u00d7(\u22123) = 0", ha="center", fontsize=7)
    a.text(3, -1.45, "flipped lag used 3 times (odd)", ha="center", fontsize=7, color=fs.SYS_B)
    a = fig.add_axes([fx(m + 3 * (pw + gap) + 0.12), fy(y1 + 0.06), fx(pw - 0.24), fy(ph - 0.38)]); a.set_axis_off(); a.set_aspect("equal")
    ang = np.pi / 2 + 2 * np.pi * np.arange(5) / 5; P = np.c_[np.cos(ang), np.sin(ang)]
    ccol = {0: fs.PINK, 1: fs.SKY, 2: fs.ORANGE}; c = md.colour_cycle(5)
    labels = ["E\u2081\u2083(0)", "E\u2081\u2082(2)", "E\u2081\u2082(4)", "E\u2081\u2082(6)", "E\u2082\u2083(3)"]
    for l in range(5): a.plot(*P[[l, (l + 1) % 5]].T, color=ccol[c[l]], lw=2.4, zorder=1, solid_capstyle="round")
    for l in range(5):
        fs.node(a, *P[l], 0.14, "white", z=4); a.text(*(P[l] * 1.45), labels[l], ha="center", va="center", fontsize=7)
    for k, (nm, cc) in enumerate([("channel 1", fs.PINK), ("channel 2", fs.SKY), ("channel 3", fs.ORANGE)]):
        a.plot([-1.25, -0.95], [-1.62 - 0.32 * k] * 2, color=cc, lw=2.4); a.text(-0.85, -1.62 - 0.32 * k, nm, va="center", fontsize=7)
    a.set_xlim(-1.7, 1.7); a.set_ylim(-2.45, 1.6)
    fs.chevron(fig, 0.5, fy(y1 - 0.34), w=0.14, h=fy(0.28))
    # ---------------- band 3
    y = y1 - 0.36 - 0.42
    fs.band(fig, fx(m), fy(y), fx(W - 2 * m), fy(0.36), "Discrimination and certification",
            "oracle mode (exact); estimation mode tests order 1, order 2, then lattice motifs up to 2 max S \u2212 1")
    ph3 = 1.95; y2 = y - ph3 - 0.02; pw3 = (W - 2 * m - 2 * gap) / 3
    hd = ["Oracle: exact depth landscape", "Exact moments by order", "Symbolic certificate"]
    for k in range(3):
        fs.panel_bg(fig, fx(m + k * (pw3 + gap)), fy(y2), fx(pw3), fy(ph3), fs.LAV, hd[k], header_h=0.15)
    E1 = pd.read_csv("data/E1_two_lag_grid.csv"); sub = E1[E1.flip == 'p']
    Mx = np.full((8, 8), np.nan)
    for _, r in sub.iterrows():
        if r.p <= 8 and r.q <= 8: Mx[int(r.q) - 1, int(r.p) - 1] = r.D_bfs
    a = fig.add_axes([fx(m + 0.42), fy(y2 + 0.36), fx(pw3 - 0.78), fy(ph3 - 0.7)])
    im_ = a.imshow(np.where(np.isfinite(Mx), Mx, np.nan), origin="lower", cmap="viridis", vmin=3, vmax=15, extent=[0.5, 8.5, 0.5, 8.5])
    for i in range(8):
        for j in range(8):
            if i != j and np.isinf(Mx[i, j]):
                a.text(j + 1, i + 1, "\u221e", ha="center", va="center", fontsize=7, color=fs.GREY)
    a.set_xlabel("Flipped lag p", labelpad=1); a.set_ylabel("Partner lag q", labelpad=1); a.set_xticks([1, 4, 8]); a.set_yticks([1, 4, 8])
    cb = fig.colorbar(im_, ax=a, fraction=0.05, pad=0.03); cb.set_label("D", fontsize=7); cb.ax.tick_params(labelsize=7)
    EX = pd.read_csv("data/E5_exhaustive_lower_order.csv"); sub = EX[(EX.p == 2) & (EX.q == 3)]
    a = fig.add_axes([fx(m + pw3 + gap + 0.45), fy(y2 + 0.36), fx(pw3 - 0.62), fy(ph3 - 0.7)])
    frac = (sub.n_differ / sub.n_moments).values
    a.bar(sub.order, frac * 100, color=[fs.OURS if f > 0 else fs.LGREY for f in frac], width=0.6)
    for o, f in zip(sub.order, frac):
        a.text(o, f * 100 + 0.01, "0" if f == 0 else f"{f*100:.2f}%", ha="center", va="bottom", fontsize=7)
    a.set_xticks(sub.order); a.set_xlabel("Edge-moment order m", labelpad=1); a.set_ylabel("Moments that differ (%)", labelpad=1)
    a.set_ylim(0, 0.3); a.patch.set_alpha(0)
    a = fig.add_axes([fx(m + 2 * (pw3 + gap) + 0.1), fy(y2 + 0.08), fx(pw3 - 0.2), fy(ph3 - 0.42)]); a.set_axis_off()
    lines = [("Lag support", "{2, 3}"), ("Sign difference", "lag 2"), ("Relation", "3\u00b72 = 2\u00b73"),
             ("Separating cycle", "0\u21922\u21924\u21926\u21923\u21920"), ("Minimum depth", "D = 5"),
             ("Orders 1\u20134", "all equal (exact)"), ("Wick values", "\u00b1a\u00b3b\u00b2")]
    for k, (l, v) in enumerate(lines):
        a.text(0.0, 1 - k * 0.145, l, fontsize=7, color=fs.DGREY, va="top")
        a.text(1.0, 1 - k * 0.145, v, fontsize=7, ha="right", va="top",
               fontweight="bold" if l == "Minimum depth" else "normal", color=fs.OURS if l == "Minimum depth" else "k")
    fs.band(fig, fx(m), fy(y2 - 0.42), fx(W - 2 * m), fy(0.34),
            "Outputs: distinguishable at order D / gauge-equivalent (D = \u221e) / unresolved with reason; separating cycle and verifiable certificate")
    return fig

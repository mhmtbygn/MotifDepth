# Figure: indistinguishable dynamic-network construction (lags {2,3}, sign of lag 2 flipped)
def figure2():
    W, H = 7.2, 5.4
    fig = plt.figure(figsize=(W, H))
    a_, b_ = 0.24, 0.24
    w = np.linspace(0, np.pi, 400)
    fA = 1 + 2 * a_ * np.cos(2 * w) + 2 * b_ * np.cos(3 * w)
    fB = 1 - 2 * a_ * np.cos(2 * w) + 2 * b_ * np.cos(3 * w)
    # a node spectra
    ax = fig.add_axes([0.07, 0.62, 0.22, 0.3])
    ax.plot(w, fA, color=fs.SYS_A, lw=1.3); ax.plot(w, fB, color=fs.SYS_B, lw=1.3, ls=(0, (3, 1.5)))
    ax.set_xlabel(r"Frequency $\omega$ (rad)"); ax.set_ylabel(r"Node spectrum $f(\omega)$")
    ax.set_xticks([0, np.pi / 2, np.pi]); ax.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"])
    ax.text(0.15, 1.92, "A", color=fs.SYS_A, fontweight="bold"); ax.text(0.15, 0.25, "B", color=fs.SYS_B, fontweight="bold")
    ax.set_title("Node level: spectra differ", fontsize=7.5)
    fs.letter(ax, "a", dx=-0.3)
    # b edge autocovariance (order 2): Cov(E_ii(t),E_ii(t+k)) = 2 gamma_k^2
    ax = fig.add_axes([0.38, 0.62, 0.22, 0.3])
    ks = np.arange(0, 7); gA = np.array([1, 0, a_, b_, 0, 0, 0]); gB = np.array([1, 0, -a_, b_, 0, 0, 0])
    ax.bar(ks - 0.17, 2 * gA ** 2, width=0.32, color=fs.SYS_A, label="A")
    ax.bar(ks + 0.17, 2 * gB ** 2, width=0.32, color="white", edgecolor=fs.SYS_B, hatch="////", lw=0.8, label="B")
    ax.set_yscale("symlog", linthresh=0.05); ax.set_ylim(0, 3)
    ax.set_yticks([0, 0.1, 1]); ax.set_yticklabels(["0", "0.1", "1"])
    ax.set_xlabel("Lag k"); ax.set_ylabel(r"Edge autocovariance $2\gamma_k^2$")
    ax.legend(loc="upper right", handlelength=1.2)
    ax.set_title("Edge level: order 2 identical", fontsize=7.5)
    fs.letter(ax, "b", dx=-0.3)
    # c schematic channel layout
    ax = fig.add_axes([0.63, 0.52, 0.36, 0.44])
    im, mask = fs.brain_ax(ax, alpha=0.95)
    rng = np.random.default_rng(12)
    P = fs.brain_positions(12, rng, margin=55, mask=mask)
    P = P[np.argsort(P[:, 0])]
    for i in range(12):
        for j in range(i + 1, 12):
            ax.plot(*P[[i, j]].T, color=fs.GREY, lw=0.35, alpha=0.45, zorder=1)
    tri = [3, 6, 9]; cc = [fs.PINK, fs.SKY, fs.ORANGE]
    edges = [(0, 1, fs.PINK), (0, 2, fs.ORANGE), (1, 2, fs.SKY)]
    for a, b, c in edges: ax.plot(*P[[tri[a], tri[b]]].T, color=fs.BROWN, lw=2.2, zorder=3, solid_capstyle="round")
    nodecols = [fs.ICE, fs.ROSE, fs.LGREY, fs.SKY, fs.SALMON, fs.GREY]
    for i in range(12):
        if i in tri:
            k = tri.index(i); fs.node(ax, *P[i], 16, cc[k], ec=fs.DGREY, lw=0.8, z=6)
            ax.text(P[i, 0], P[i, 1] - 28, f"ch {k+1}", ha="center", va="bottom", fontsize=7, zorder=7)
        else:
            fs.node(ax, *P[i], 11, nodecols[i % 6], ec=fs.DGREY, lw=0.5, z=5)
    ax.text(0.5, -0.02, "Channel triple carrying the separating motif", transform=ax.transAxes, ha="center", va="top", fontsize=7)
    fs.letter(ax, "c", dx=-0.02, dy=0.98)
    # d order-wise simulated statistics
    F2 = pd.read_csv("data/Fig2_order_statistics.csv")
    names = list(dict.fromkeys(F2.stat))
    short = ["Order 2\nlagged edge product", "Order 3\ntriangle cycle", "Order 4\nfour-cycle", "Order 5\nseparating cycle"]
    for k, nm in enumerate(names):
        ax = fig.add_axes([0.07 + k * 0.125, 0.1, 0.085, 0.3])
        for j, (s, c, mk) in enumerate([("A", fs.SYS_A, "o"), ("B", fs.SYS_B, "s")]):
            v = F2[(F2.stat == nm) & (F2.system == s)].value.values
            xj = j + np.random.default_rng(k * 10 + j).uniform(-0.15, 0.15, len(v))
            ax.scatter(xj, v, s=6, color=c, alpha=0.55, marker=mk, lw=0)
            ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color="k", lw=1.2)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["A", "B"]); ax.set_xlim(-0.6, 1.6)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2)); ax.yaxis.get_offset_text().set_fontsize(7)
        ax.set_title(short[k], fontsize=7, loc="center")
        if k == 0:
            ax.set_ylabel("Estimate per realisation"); fs.letter(ax, "d", dx=-0.75)
    # e exact Wick values as a function of a
    ax = fig.add_axes([0.62, 0.1, 0.33, 0.3])
    av = np.linspace(0.0, 0.25, 60)
    m5A = av ** 3 * b_ ** 2; m5B = -av ** 3 * b_ ** 2
    m4 = []
    for a in av:
        g = md.gamma_scalar({2: a, 3: b_}); m4.append(md.edge_moment_isotropic(md.cycle_motif([2, 2, -2, -2]), g))
    ax.plot(av, np.array(m4) * 1e3, color=fs.GREY, lw=1.6, label="order 4 (A = B)")
    ax.plot(av, m5A * 1e3, color=fs.SYS_A, lw=1.3, label=r"order 5, A: $+a^3b^2$")
    ax.plot(av, m5B * 1e3, color=fs.SYS_B, lw=1.3, ls=(0, (3, 1.5)), label=r"order 5, B: $-a^3b^2$")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"Lag-2 magnitude $a$  ($b = 0.24$)"); ax.set_ylabel(r"Exact moment ($\times10^{-3}$)")
    ax.legend(loc="upper left", handlelength=1.6)
    ax.set_title("Exact Wick values", fontsize=7.5)
    fs.letter(ax, "e", dx=-0.2)
    return fig

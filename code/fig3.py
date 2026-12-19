# Figure: mathematical derivation of the minimum separating cycle (lags {2,3})
def figure3():
    W, H = 7.2, 5.6
    fig = plt.figure(figsize=(W, H))
    # ---- a: Wick pairing diagram per channel
    ax = fig.add_axes([0.03, 0.5, 0.46, 0.45]); ax.set_axis_off()
    ax.set_xlim(-0.5, 7.2); ax.set_ylim(-3.3, 1.4)
    fs.letter(ax, "a", dx=0.0, dy=0.98)
    ax.text(0.0, 1.25, r"$\mathbb{E}[E_{13}(0)\,E_{12}(2)\,E_{12}(4)\,E_{12}(6)\,E_{23}(3)]$: Wick pairings per channel", fontsize=7.5)
    rows = [("channel 1", fs.PINK, [0, 2, 4, 6], [((0, 2), (4, 6), r"$a\cdot a$", True), ((0, 4), (2, 6), r"$\gamma_4\gamma_4=0$", False), ((0, 6), (2, 4), r"$\gamma_6\gamma_2=0$", False)]),
            ("channel 2", fs.SKY, [2, 3, 4, 6], [((2, 4), (6, 3), r"$a\cdot b$", True), ((2, 6), (4, 3), r"$\gamma_4\gamma_1=0$", False), ((2, 3), (4, 6), r"$\gamma_1\gamma_2=0$", False)]),
            ("channel 3", fs.ORANGE, [0, 3], [((0, 3), None, r"$b$", True)])]
    yb = 0.55
    for name, col, times, pairings in rows:
        ax.text(-0.45, yb, name, fontsize=7, color=fs.DGREY, va="center")
        for k, (p1, p2, val, ok) in enumerate(pairings):
            x0 = 1.35 + k * 1.95
            tpos = {t: x0 + 0.38 * j for j, t in enumerate(sorted(times))}
            for pr in [p1, p2]:
                if pr is None: continue
                fs.arc(ax, tpos[pr[0]], tpos[pr[1]], yb + 0.05, 0.32 + 0.08 * abs(sorted(times).index(pr[0]) - sorted(times).index(pr[1])),
                       col if ok else fs.LGREY, lw=1.4 if ok else 0.9)
            for t, xx in tpos.items():
                fs.node(ax, xx, yb, 0.09, "white", ec=col, lw=0.9)
                ax.text(xx, yb - 0.2, str(t), ha="center", va="top", fontsize=7)
            ax.text(x0 + 0.55, yb - 0.58, val, ha="center", fontsize=7, color="k" if ok else fs.GREY)
        yb -= 1.35
    ax.text(0.0, -3.2, r"Product of surviving pairings: $b\cdot a^2\cdot ab=a^3b^2$ in A, $-a^3b^2$ in B", fontsize=7.5)
    # ---- b: relation lattice with l1 balls
    ax = fig.add_axes([0.57, 0.56, 0.36, 0.37])
    zz = np.arange(-7, 8)
    for zp in zz:
        for zq in zz:
            ax.plot(zp, zq, ".", color=fs.LGREY, ms=2.5, zorder=1)
    for r_ in [3, 5, 7]:
        ax.plot([r_, 0, -r_, 0, r_], [0, r_, 0, -r_, 0], color=fs.GREY, lw=0.5, ls=":", zorder=0)
        ax.text(-r_ * 0.5 - 0.2, -r_ * 0.5 - 0.2, rf"$\|z\|_1={r_}$", fontsize=7, color=fs.GREY, ha="right", va="top")
    ax.plot([-7, 7], [7 * 2 / 3, -7 * 2 / 3], color=fs.DGREY, lw=0.7, zorder=1)
    for k in range(-2, 3):
        if k == 0: continue
        zp, zq = 3 * k, -2 * k
        odd = (zp % 2 != 0)
        ax.scatter(zp, zq, s=34, color=fs.OURS if odd else "white", edgecolor=fs.OURS, lw=1.1, zorder=3)
    ax.annotate(r"$z^\star=(3,-2)$, $\|z^\star\|_1=5$", xy=(3, -2), xytext=(0.6, -6.9), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.OURS), color=fs.OURS)
    ax.set_xlim(-7.5, 7.5); ax.set_ylim(-7.5, 7.5); ax.set_aspect("equal")
    ax.set_xlabel(r"$z_p$ (net uses of lag 2)"); ax.set_ylabel(r"$z_q$ (net uses of lag 3)")
    ax.scatter([], [], s=34, color=fs.OURS, label=r"$z_p$ odd: separates")
    ax.scatter([], [], s=34, color="white", edgecolor=fs.OURS, label=r"$z_p$ even: blind")
    ax.legend(loc="upper right", handletextpad=0.3, fontsize=7)
    ax.set_title(r"Relation lattice $2z_p+3z_q=0$", fontsize=7.5)
    fs.letter(ax, "b", dx=-0.25)
    # ---- c: BFS distance in the parity-expanded graph
    ax = fig.add_axes([0.07, 0.09, 0.38, 0.3])
    S = [2, 3]; P = 3; dist = {}
    from collections import deque
    dq = deque([(0, 0)]); dist[(0, 0)] = 0
    while dq:
        x, par = dq.popleft()
        for p in S:
            for s in (p, -p):
                y = x + s
                if y <= -P or y > P: continue
                st = (y, par ^ (1 if p == 2 else 0))
                if st not in dist: dist[st] = dist[(x, par)] + 1; dq.append(st)
    cmap = plt.get_cmap("viridis")
    for (x, par), d in dist.items():
        ax.scatter(x, par, s=230, color=cmap(d / 6), edgecolor=fs.DGREY, lw=0.5, zorder=3)
        ax.text(x, par, str(d), ha="center", va="center", fontsize=7, color="white" if d < 4 else "k", zorder=4)
    ax.scatter(0, 1, s=420, facecolor="none", edgecolor=fs.OURS, lw=1.6, zorder=5)
    ax.text(0.45, 1.33, "goal (0, odd): distance 5 = D", fontsize=7, color=fs.OURS)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["even", "odd"]); ax.set_ylabel("Parity of flipped steps")
    ax.set_xticks(range(-2, 4)); ax.set_xlabel(r"Walk position in $(-P,P]$, $P=3$")
    ax.set_ylim(-0.6, 1.7); ax.set_xlim(-2.6, 3.6)
    ax.set_title("Parity-expanded BFS (all 12 states)", fontsize=7.5)
    fs.letter(ax, "c", dx=-0.17)
    # ---- d: census of nonzero Wick matchings by number of flipped-lag pairings
    C = pd.read_csv("data/Fig3_matching_parity_census.csv")
    ax = fig.add_axes([0.57, 0.09, 0.38, 0.3])
    orders = sorted(C.order.unique()); width = 0.16
    maxf = int(C.flipped.max())
    cmapf = {f: (fs.OURS if f % 2 else plt.get_cmap("Greys")(0.35 + 0.12 * f)) for f in range(maxf + 1)}
    for j, f in enumerate(range(maxf + 1)):
        vals = [C[(C.order == o) & (C.flipped == f)].n_matchings.sum() for o in orders]
        tot = [C[C.order == o].n_matchings.sum() for o in orders]
        frac = np.array(vals) / np.array(tot)
        ax.bar(np.array(orders) + (j - maxf / 2) * width, frac, width=width, color=cmapf[f],
               edgecolor=fs.DGREY, lw=0.3, label=f"{f} flipped" + (" (odd)" if f % 2 else ""))
    ax.set_xticks(orders); ax.set_xlabel("Edge-moment order m"); ax.set_ylabel("Share of nonzero matchings")
    ax.legend(loc="upper left", ncol=3, fontsize=7, handlelength=1, columnspacing=0.8)
    ax.annotate("139 of 17 277", xy=(5 + (3 - maxf / 2) * width, 139/17277), xytext=(3.05, 0.0045), fontsize=7, color=fs.OURS, arrowprops=dict(arrowstyle="-", lw=0.6, color=fs.OURS))
    ax.set_yscale("log"); ax.set_ylim(3e-3, 4)
    ax.set_title("Odd-parity matchings first appear at m = 5", fontsize=7.5)
    fs.letter(ax, "d", dx=-0.2)
    return fig

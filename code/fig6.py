# Figure: exact theoretical verification
def figure6():
    W, H = 7.2, 5.8
    fig = plt.figure(figsize=(W, H))
    E1 = pd.read_csv("data/E1_two_lag_grid.csv"); E2 = pd.read_csv("data/E2_general_supports.csv")
    # a: agreement of four independent depth computations
    ax = fig.add_axes([0.08, 0.6, 0.25, 0.32])
    tot = [len(E1), len(E2[E2.r <= 4]), len(E2[E2.r > 4])]
    agree = [int(((E1.D_formula == E1.D_bfs) & (E1.D_bfs == E1.D_ilp) & (E1.D_ilp == E1.D_brute)).sum()),
             int(((E2.D_bfs == E2.D_ilp) & (E2.D_bfs == E2.D_brute))[E2.r <= 4].sum()),
             int((E2.D_bfs == E2.D_ilp)[E2.r > 4].sum())]
    labels = ["two lags\n(formula, BFS,\nILP, brute)", "r = 3, 4\n(BFS, ILP,\nbrute)", "r = 5, 6\n(BFS, ILP)"]
    ax.bar(range(3), tot, color=fs.LGREY, width=0.6, label="cases")
    ax.bar(range(3), agree, color=fs.OURS, width=0.36, label="all methods agree")
    for i, (t_, a_) in enumerate(zip(tot, agree)): ax.text(i, t_ + 12, f"{a_}/{t_}", ha="center", fontsize=7)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("Number of (S, b) cases")
    ax.set_ylim(0, 760); ax.legend(loc="upper left", fontsize=7, ncol=2, columnspacing=0.8)
    fs.letter(ax, "a", dx=-0.32)
    # b: exhaustive lower-order checks
    EX = pd.read_csv("data/E5_exhaustive_lower_order.csv")
    ax = fig.add_axes([0.42, 0.6, 0.25, 0.32])
    cases = [(1, 3, fs.TEAL, "o", "{1*,3}, D = 4"), (2, 3, fs.SYS_B, "s", "{2*,3}, D = 5"), (3, 5, fs.NAVY, "^", "{3*,5}, D = 8")]
    for p, q, c, mk, lab in cases:
        d = EX[(EX.p == p) & (EX.q == q)].sort_values("order")
        frac = d.n_differ / d.n_moments
        ax.plot(d.order, np.where(frac > 0, frac, 1e-6), marker=mk, color=c, lw=1, ms=4, label=lab)
    ax.axhline(1e-6, color=fs.GREY, lw=0.5, ls=":"); ax.text(1.05, 1.6e-6, "exactly zero", fontsize=7, color=fs.GREY)
    ax.set_yscale("log"); ax.set_ylim(5e-7, 0.05); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Edge-moment order m")
    ax.set_ylabel("Share of moments that differ"); ax.legend(loc="upper left", fontsize=7)
    fs.letter(ax, "b", dx=-0.3)
    # c: designed-motif difference vs depth
    W1 = pd.read_csv("data/E1_designed_motif_wick.csv"); W2 = pd.read_csv("data/E2_designed_motif_wick.csv")
    ax = fig.add_axes([0.76, 0.6, 0.21, 0.32])
    jit = np.random.default_rng(3)
    ax.scatter(W1.D + jit.uniform(-0.15, 0.15, len(W1)), W1["diff"].abs(), s=8, color=fs.SYS_A, alpha=0.7, lw=0, label="two lags (a = b = 0.2)")
    ax.scatter(W2.D + jit.uniform(-0.15, 0.15, len(W2)), W2["diff"].abs(), s=8, color=fs.ORANGE, marker="s", alpha=0.7, lw=0, label="r = 3-6, random a")
    ax.set_yscale("log"); ax.set_xlabel("Depth D"); ax.set_ylabel(r"$|M_D(A)-M_D(B)|$ (exact)"); ax.set_ylim(1e-14, 0.05)
    ax.legend(loc="lower left", fontsize=7, handletextpad=0.2)
    fs.letter(ax, "c", dx=-0.42)
    # d: matrix-lag gauge and mixing invariance
    G = pd.read_csv("data/E7_matrix_gauge_check.csv"); Mi = pd.read_csv("data/E7_mixing_invariance.csv")
    ax = fig.add_axes([0.08, 0.1, 0.38, 0.33])
    floor = 1e-16
    ax.plot(G.order, np.maximum(G.max_rel_diff_gauge, floor), "o-", color=fs.GRN, lw=1.2, ms=4, label=r"matrix lags $\{2,4,6\}$ vs gauge (relative)")
    ax.plot(G.order, np.maximum(G.max_abs_diff_flip4, floor), "s-", color=fs.SYS_B, lw=1.2, ms=4, label="matrix lags, lag 4 flipped (D = 3)")
    ax.plot(Mi.order, np.maximum(Mi.max_abs_diff, floor), "^-", color=fs.NAVY, lw=1.2, ms=4, label=r"mixed $LX$ vs $LY$, $\{2^*,3\}$ (D = 5)")
    ax.set_yscale("log"); ax.set_ylim(3e-17, 3e3); ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Edge-moment order m")
    ax.set_ylabel("Maximum difference over random moments")
    ax.text(1.0, 3e-14, "exact zero (floor)", fontsize=7, color=fs.GREY)
    ax.legend(loc="lower left", fontsize=7, bbox_to_anchor=(0.0, 1.0), ncol=1, frameon=False)
    fs.letter(ax, "d", dx=-0.21)
    # e: edge-observation parity theorem
    EG = pd.read_csv("data/E11_edge_observation_parity.csv")
    ax = fig.add_axes([0.6, 0.1, 0.36, 0.33])
    graphs = list(dict.fromkeys(EG.graph)); sups = list(dict.fromkeys(EG.S + " " + EG.b))
    M = np.zeros((len(graphs), len(sups))); L = np.zeros_like(M)
    for i, g in enumerate(graphs):
        for j, s in enumerate(sups):
            r = EG[(EG.graph == g) & ((EG.S + " " + EG.b) == s)].iloc[0]; M[i, j] = r.D_G; L[i, j] = r.ell
    im_ = ax.imshow(M - L, cmap=mpl.colors.ListedColormap([fs.ICE, fs.ROSE]), vmin=0, vmax=1, aspect="auto")
    for i in range(len(graphs)):
        for j in range(len(sups)):
            ax.text(j, i, f"{int(M[i,j])}", ha="center", va="center", fontsize=7.5, fontweight="bold" if M[i, j] > L[i, j] else "normal")
    supl = {"[2, 3] [1, 0]": "{2*,3}\n\u2113 = 5", "[1, 2] [0, 1]": "{1,2*}\n\u2113 = 3", "[1, 3] [1, 0]": "{1*,3}\n\u2113 = 4"}
    ax.set_xticks(range(len(sups))); ax.set_xticklabels([supl[s] for s in sups], fontsize=7)
    gl = {"K3 (3 channels, all off-diagonal)": "K3 (og 3)", "K2 (2 channels)": "K2 (bipartite)", "C4 (bipartite)": "C4 (bipartite)", "C5 (odd girth 5)": "C5 (og 5)"}
    ax.set_yticks(range(len(graphs))); ax.set_yticklabels([gl[g] for g in graphs], fontsize=7)
    ax.tick_params(length=0)
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(r"Observed-edge depth $D_G$ (shaded: $D_G=\ell+1$)", fontsize=7.5)
    fs.letter(ax, "e", dx=-0.35, dy=1.06)
    return fig

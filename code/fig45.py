# Figure (general temporal lag graphs) and (MotifDepth morphospace)
def circulant_panel(ax, S, b, N=14, title=""):
    ax.set_axis_off(); ax.set_aspect("equal")
    ang = np.pi / 2 - 2 * np.pi * np.arange(N) / N; P = np.c_[np.cos(ang), np.sin(ang)]
    lagcols = [fs.NAVY, fs.TEAL, fs.ORANGE, fs.MAG]
    for k, (p, bi) in enumerate(zip(S, b)):
        for i in range(N):
            j = (i + p) % N
            ax.plot(*P[[i, j]].T, color=fs.SYS_B if bi else lagcols[k], lw=0.7, ls=(0, (2, 1.2)) if bi else "-", alpha=0.75, zorder=1)
    D, steps = md.depth_bfs(S, b, True)
    pos = 0; path = [0]
    for s in steps: pos = pos + s; path.append(pos)
    for u, v in zip(path[:-1], path[1:]):
        ax.plot(*P[[u % N, v % N]].T, color=fs.OURS, lw=2.0, zorder=2, solid_capstyle="round")
    for i in range(N):
        fs.node(ax, *P[i], 0.075, fs.ROSE if i in [q % N for q in path] else fs.ICE, z=4)
    lab = ", ".join(f"{p}{'*' if bi else ''}" for p, bi in zip(S, b))
    ax.text(0, 1.38, "S = {" + lab + "}", ha="center", fontsize=7.5)
    ax.text(0, -1.42, f"D = {D}", ha="center", fontsize=7.5, color=fs.OURS, fontweight="bold")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.6, 1.55)

def figure4():
    W, H = 7.2, 6.2
    fig = plt.figure(figsize=(W, H))
    exs = [([2, 3], [1, 0]), ([3, 5, 7], [0, 1, 0]), ([4, 6, 9], [1, 0, 0]), ([5, 6], [0, 1])]
    for k, (S, b) in enumerate(exs):
        ax = fig.add_axes([0.02 + k * 0.245, 0.64, 0.22, 0.33]); circulant_panel(ax, S, b)
        if k == 0: fs.letter(ax, "a", dx=0.02, dy=0.95)
    fig.text(0.5, 0.625, r"Cayley lag graphs drawn on $\mathbb{Z}/14\mathbb{Z}$; dashed lags have a sign difference (*); purple: minimal separating closed walk",
             ha="center", fontsize=7, color=fs.DGREY)
    # b heatmap of two-lag depth
    E1 = pd.read_csv("data/E1_two_lag_grid.csv"); sub = E1[E1.flip == 'p']
    M = np.full((12, 12), np.nan)
    for _, r in sub.iterrows(): M[int(r.q) - 1, int(r.p) - 1] = r.D_bfs
    ax = fig.add_axes([0.07, 0.09, 0.26, 0.42])
    im_ = ax.imshow(np.where(np.isfinite(M), M, np.nan), origin="lower", cmap="viridis", vmin=3, vmax=23, extent=[0.5, 12.5, 0.5, 12.5])
    for i in range(12):
        for j in range(12):
            if i != j and np.isinf(M[i, j]): ax.text(j + 1, i + 1, "\u221e", ha="center", va="center", fontsize=7, color=fs.GREY)
    ax.set_xlabel("Flipped lag p"); ax.set_ylabel("Partner lag q"); ax.set_xticks([1, 4, 8, 12]); ax.set_yticks([1, 4, 8, 12])
    cb = fig.colorbar(im_, ax=ax, fraction=0.046, pad=0.03, orientation="horizontal", location="top"); cb.set_label("D = (p+q)/gcd(p,q)", fontsize=7); cb.ax.tick_params(labelsize=7)
    fs.letter(ax, "b", dx=-0.25, dy=1.22)
    # c D vs pairwise bound (r = 3..6)
    E2 = pd.read_csv("data/E2_general_supports.csv"); E2 = E2[np.isfinite(E2.D_bfs)]
    ax = fig.add_axes([0.42, 0.09, 0.24, 0.42])
    rc = {3: fs.TEAL, 4: fs.ORANGE, 5: fs.PINK, 6: fs.NAVY}; mk = {3: "o", 4: "s", 5: "^", 6: "D"}
    jit = np.random.default_rng(0)
    for r in [3, 4, 5, 6]:
        d = E2[E2.r == r]
        ax.scatter(d.pair + jit.uniform(-0.25, 0.25, len(d)), d.D_bfs + jit.uniform(-0.2, 0.2, len(d)), s=7, color=rc[r], marker=mk[r], alpha=0.6, lw=0, label=f"r = {r}")
    ax.plot([2, 32], [2, 32], color="k", lw=0.6, ls="--"); ax.text(14.5, 13.0, "D = bound", fontsize=7)
    ax.set_xlabel(r"Pairwise bound $\min (p_i+p_j)/g_{ij}$"); ax.set_ylabel("Exact depth D (BFS = ILP)")
    ax.set_xlim(2, 32); ax.set_ylim(2, 14.8); ax.legend(loc="upper left", markerscale=1.8, handletextpad=0.2)
    fs.letter(ax, "c", dx=-0.25, dy=1.03)
    # d exhaustive maximum depth
    DM = pd.read_csv("data/E2_Dmax_vs_P.csv")
    ax = fig.add_axes([0.75, 0.09, 0.22, 0.42])
    ax.plot(DM.P, DM.bound, color=fs.GREY, lw=2.5, alpha=0.6, label="2P \u2212 1 bound")
    ax.plot(DM.P, DM.D_max, "o", color=fs.OURS, ms=4, label="exhaustive maximum")
    ax.set_xlabel("Largest lag P"); ax.set_ylabel("Maximum finite depth")
    ax.legend(loc="upper left")
    ax.text(6.2, 6, "attained by\nS = {P\u22121, P}", fontsize=7, color=fs.DGREY)
    fs.letter(ax, "d", dx=-0.3, dy=1.03)
    return fig

def figure5():
    W, H = 7.2, 3.2
    fig = plt.figure(figsize=(W, H))
    MS = pd.read_csv("data/E_morphospace.csv"); F = MS[~MS.gauge].copy()
    jit = np.random.default_rng(1)
    ax = fig.add_axes([0.07, 0.17, 0.26, 0.7])
    sc = ax.scatter(F.P + jit.uniform(-0.28, 0.28, len(F)), F.D + jit.uniform(-0.25, 0.25, len(F)), c=F.log10_signal, cmap="magma_r", s=6 + 4 * F.diversity, alpha=0.8, lw=0)
    Ps = np.arange(2, 9); ax.plot(Ps, 2 * Ps - 1, color=fs.OURS, lw=1.2); ax.text(4.6, 12.5, "Pareto front\nD = 2P \u2212 1", color=fs.OURS, fontsize=7)
    ax.set_xlabel("Largest lag P (support complexity)"); ax.set_ylabel("Minimum motif depth D")
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label(r"$\log_{10}|\Delta|$ (order-D signal)", fontsize=7); cb.ax.tick_params(labelsize=7)
    fs.letter(ax, "a", dx=-0.25)
    ax = fig.add_axes([0.45, 0.17, 0.22, 0.7])
    rc = {2: fs.NAVY, 3: fs.TEAL, 4: fs.ORANGE}; mk = {2: "o", 3: "s", 4: "^"}
    for r in [2, 3, 4]:
        d = F[F.r == r]
        ax.scatter(d.D + jit.uniform(-0.2, 0.2, len(d)), d.log10_signal, s=7, color=rc[r], marker=mk[r], alpha=0.6, lw=0, label=f"r = {r} lags")
    ok = np.isfinite(F.log10_signal)
    sl, ic = np.polyfit(F.D[ok], F.log10_signal[ok], 1)
    xx = np.linspace(3, 15, 10); ax.plot(xx, ic + sl * xx, color="k", lw=0.8, ls="--")
    ax.text(6.0, ic + sl * 4.2, f"slope {sl:.2f}\ndecades per order", fontsize=7)
    ax.set_xlabel("Minimum motif depth D"); ax.set_ylabel(r"$\log_{10}|\Delta|$")
    ax.legend(loc="lower left", markerscale=1.8, handletextpad=0.2)
    fs.letter(ax, "b", dx=-0.3)
    ax = fig.add_axes([0.77, 0.17, 0.2, 0.7])
    for r in [2, 3, 4]:
        allr = MS[MS.r == r]; d = allr.D.replace(np.inf, 99).values
        ks = np.arange(3, 16)
        surv = [(d >= k).mean() for k in ks]
        ax.step(ks, surv, where="post", color=rc[r], lw=1.3, label=f"r = {r}")
        ax.plot(16.2, (allr.gauge).mean(), marker=mk[r], color=rc[r], ms=4, clip_on=False)
    ax.set_yscale("log"); ax.set_ylim(0.08, 1.3); ax.set_xlim(3, 16.6)
    ax.set_xticks([3, 6, 9, 12, 15]); ax.set_xlabel("Order k"); ax.set_ylabel(r"Share of sign patterns with $D \geq k$")
    ax.text(15.6, 0.32, "D = \u221e\n(gauge)", fontsize=7, ha="right", color=fs.DGREY)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.0, columnspacing=0.6)
    fs.letter(ax, "c", dx=-0.3)
    return fig

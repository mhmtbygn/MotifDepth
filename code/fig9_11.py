# Figure (topology and scalability) and shared drawing helpers (schematic layout region, chord diagram) used by the certificate figure
import networkx as nx
from matplotlib.patches import Rectangle, FancyBboxPatch, Wedge

def _brain_net(ax, G, rng, title, ecol_fn, node_cols=None, alpha_brain=0.9):
    im, mask = fs.brain_ax(ax, alpha=alpha_brain)
    P = fs.brain_positions(G.number_of_nodes(), rng, margin=45, mask=mask)
    # order nodes along x so modules map to regions
    order = np.argsort(P[:, 0] + 0.3 * P[:, 1]); P = P[order]
    pos = {u: P[i] for i, u in enumerate(G.nodes())}
    for u, v in G.edges():
        c, lw, z = ecol_fn(u, v)
        ax.plot(*np.array([pos[u], pos[v]]).T, color=c, lw=lw, alpha=0.85, zorder=z, solid_capstyle="round")
    for k, u in enumerate(G.nodes()):
        fc = node_cols[k] if node_cols is not None else fs.ICE
        fs.node(ax, *pos[u], 9, fc, ec=fs.DGREY, lw=0.4, z=6)
    ax.set_title(title, fontsize=7.5, loc="center")
    return pos

def figure9():
    W, H = 7.2, 5.9
    fig = plt.figure(figsize=(W, H))
    kinds = ["Erd\u0151s\u2013R\u00e9nyi", "Watts\u2013Strogatz", "Barab\u00e1si\u2013Albert", "Hierarchical modular"]
    for k, kind in enumerate(kinds):
        ax = fig.add_axes([0.01 + k * 0.245, 0.62, 0.235, 0.34])
        G = make_graph(kind, 32, 3); A = nx.to_numpy_array(G); T3 = (A @ A) * A
        idx = {u: i for i, u in enumerate(G.nodes())}
        def ecol(u, v, T3=T3, idx=idx):
            t = T3[idx[u], idx[v]]
            return (fs.RED, 1.3, 3) if t >= 2 else ((fs.ORANGE, 1.0, 2) if t == 1 else (fs.GREY, 0.5, 1))
        deg = A.sum(1); cols = [fs.ROSE if d_ >= np.percentile(deg, 75) else fs.ICE for d_ in deg]
        _brain_net(ax, G, np.random.default_rng(10 + k), f"{kind} (N = 32)", ecol, cols)
        if k == 0: fs.letter(ax, "a", dx=0.0, dy=0.98)
    fig.text(0.5, 0.605, "edges in \u2265 2 triangles (red), 1 triangle (orange), none (grey); triangles give odd girth 3, so the observed-edge depth equals \u2113",
             ha="center", fontsize=7, color=fs.DGREY)
    CV = pd.read_csv("data/E10_edge_loss_curves.csv")
    ax = fig.add_axes([0.08, 0.09, 0.27, 0.42])
    tc = {"Erd\u0151s\u2013R\u00e9nyi": fs.SYS_A, "Watts\u2013Strogatz": fs.TEAL, "Barab\u00e1si\u2013Albert": fs.ORANGE, "Stochastic block": fs.PINK,
          "Random geometric": fs.GRN, "Hierarchical modular": fs.OURS, "Cayley C_N(1,2)": fs.NAVY, "Multilayer (flattened)": fs.BROWN}
    sub = CV[(CV.N == 256) & (CV.ell == 5)]
    for t, c in tc.items():
        d = sub[sub.topology == t].groupby("frac").D.apply(lambda s: (s > 5).mean())
        lab = t.replace("Cayley C_N(1,2)", "Cayley $C_N(1,2)$").replace(" (flattened)", "")
        ax.plot(d.index, d.values, color=c, lw=1.2, label=lab)
    ax.set_xlabel("Fraction of edges removed at random"); ax.set_ylabel(r"P($D_G = \ell+1$), $\ell = 5$, N = 256")
    ax.legend(loc="upper left", fontsize=7, handlelength=1.2); ax.set_ylim(-0.02, 1.05)
    fs.letter(ax, "b", dx=-0.25)
    TH = pd.read_csv("data/E10_edge_loss_thresholds.csv")
    ax = fig.add_axes([0.45, 0.09, 0.22, 0.42])
    s2 = TH[(TH.N == 256) & (TH.ell == 5)].set_index("topology").loc[list(tc)]
    y = np.arange(len(s2))[::-1]
    ax.barh(y + 0.18, s2.mean_random, xerr=s2.std_random, height=0.34, color=fs.SKY, label="random", error_kw=dict(lw=0.6))
    ax.barh(y - 0.18, s2.mean_targeted, xerr=s2.std_targeted, height=0.34, color=fs.SYS_B, label="targeted", error_kw=dict(lw=0.6))
    ax.set_yticks(y); ax.set_yticklabels([t.replace("Cayley C_N(1,2)", "Cayley").replace(" (flattened)", "").replace("Stochastic block", "SBM") for t in s2.index], fontsize=7)
    ax.set_xlabel("Edge fraction removed until $D_G=\\ell+1$"); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7, handlelength=1.2)
    fs.letter(ax, "c", dx=-0.62)
    ax = fig.add_axes([0.76, 0.09, 0.21, 0.42])
    if os.path.exists("data/E12_runtime.csv"):
        RT = pd.read_csv("data/E12_runtime.csv"); ch = RT[RT.kind == "channels"]
        ax.loglog(ch.n, ch.t_motif * 1e3, "o-", color=fs.OURS, ms=4, lw=1.2, label="order-5 motif")
        ax.loglog(ch.n, ch.t_edges * 1e3, "s-", color=fs.SKY, ms=3.5, lw=1.0, label="edges")
        ax.loglog(ch.n, ch.t_support * 1e3, "^-", color=fs.TEAL, ms=3.5, lw=1.0, label="support")
        g = ch.dropna(subset=["t_gauge_lift"]); ax.loglog(g.n, g.t_gauge_lift * 1e3, "d-", color=fs.ORANGE, ms=3.5, lw=1.0, label="gauge lift")
        ax.set_xlabel("Channels n (T = 4000)"); ax.set_ylabel("Wall time (ms)"); ax.set_ylim(0.15, 4e4)
        ax.set_xticks([16, 64, 256]); ax.set_xticklabels(["16", "64", "256"]); ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ax.legend(loc="lower right", fontsize=7, handlelength=1.4, borderaxespad=0.2)
    fs.letter(ax, "d", dx=-0.35)
    return fig

def chord_diagram(ax, G, modules, edge_w, node_w, labels):
    ax.set_axis_off(); ax.set_aspect("equal")
    N = G.number_of_nodes(); nodes = list(G.nodes())
    mods = sorted(set(modules.values())); gapa = 0.06
    per = (2 * np.pi - gapa * len(mods)) / N
    ang = {}; a = np.pi / 2
    for m in mods:
        mem = [u for u in nodes if modules[u] == m]
        a0 = a
        for u in mem: ang[u] = a - per / 2; a -= per
        a1 = a; mid = (a0 + a1) / 2
        ax.add_patch(Wedge((0, 0), 1.06, np.degrees(a1), np.degrees(a0), width=0.03, color=fs.MODULE_COLS[m % 8], lw=0))
        ax.text(1.3 * np.cos(mid), 1.3 * np.sin(mid), labels[m], ha="center", va="center", fontsize=7, color=fs.MODULE_COLS[m % 8], fontweight="bold")
        a -= gapa
    wmax = max(edge_w.values()) if edge_w else 1
    cat = lambda w: (fs.RED, 1.1, 3) if w >= 3 else ((fs.ORANGE, 0.8, 2) if w == 2 else (fs.YELLOW, 0.6, 1))
    for (u, v), w in sorted(edge_w.items(), key=lambda kv: kv[1]):
        if w == 0: continue
        c, lw, z = cat(w); fs.chord(ax, ang[u], ang[v], 1.0, c, lw, alpha=0.9, z=z)
    nmax = max(node_w.values())
    for u in nodes:
        r0 = 1.1; L = 0.03 + 0.25 * node_w[u] / nmax
        th = ang[u]; ax.plot([r0 * np.cos(th), (r0 + L) * np.cos(th)], [r0 * np.sin(th), (r0 + L) * np.sin(th)],
                             color=fs.RED if node_w[u] >= np.percentile(list(node_w.values()), 80) else "#CFD8D8", lw=2.2, solid_capstyle="butt")
        ax.add_patch(plt.Circle((0.985 * np.cos(th), 0.985 * np.sin(th)), 0.018, color=fs.MODULE_COLS[modules[u] % 8], zorder=5))
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)

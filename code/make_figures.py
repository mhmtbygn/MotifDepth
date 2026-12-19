"""Draw every figure  (600 dpi PNG and PDF) from the data files, in a fixed order.
Usage: python code/make_figures.py [names ...]   (default: all)
Output names: figures/FigNN_<name>.png/.pdf, numbered in a fixed order."""
import os, sys, json
import numpy as np, pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt, networkx as nx
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import figstyle as fs, motifdepth_core as md, motifdepth_estimation as me, motifdepth_baselines as mb, stats_tools as st
from topology_experiments import make_graph
from matplotlib.patches import Rectangle

fs.setup(); mpl.rcParams.update({"xtick.labelsize": 7, "ytick.labelsize": 7})
NS = dict(np=np, pd=pd, plt=plt, mpl=mpl, nx=nx, fs=fs, md=md, me=me, mb=mb, st=st, json=json, make_graph=make_graph, Rectangle=Rectangle)
for f in ["fig1.py", "fig2.py", "fig3.py", "fig45.py", "fig6.py", "fig9_11.py", "figs_estimation.py"]:
    exec(open(os.path.join(HERE, f)).read(), NS)

ORDER = [("Fig01_architecture", "figure1"), ("Fig02_lag_graphs", "figure4"), ("Fig03_exact_verification", "figure6"),
         ("Fig04_construction", "figure2"), ("Fig05_derivation", "figure3"), ("Fig06_finite_sample", "figure_finite"),
         ("Fig07_depth_sample_complexity", "figure_depth"), ("Fig08_robustness_observation", "figure_robust"),
         ("Fig09_topology", "figure9"), ("Fig10_certificates", "figure_cert"), ("Fig11_nonlinear", "figure_nonlinear"),
         ("Fig12_morphospace", "figure5")]

if __name__ == "__main__":
    os.chdir(os.path.join(HERE, "..")); os.makedirs("figures", exist_ok=True)
    want = sys.argv[1:]
    for name, fn in ORDER:
        if want and name not in want and fn not in want: continue
        out = NS[fn](); fig = out[0] if isinstance(out, tuple) else out
        fig.savefig(f"figures/{name}.png", dpi=600); fig.savefig(f"figures/{name}.pdf"); plt.close(fig)
        print("saved", name, flush=True)

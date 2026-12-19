"""Application of MotifDepth to real EEG recordings: 5-s artefact segments (14 channels, 128 Hz, 640 samples).

Usage: python code/real_eeg_artifacts.py <folder with the segment .mat files> [--only NAME ...]
The EEG dataset is not part of the package. Each file holds one segment in the variable `data` (14 x 640); its name
starts with the class (0 = clean EEG, 1-7 = artefact types) followed by an underscore.

Each comparison draws 170 segments per class with a fixed seed, removes the mean of every channel in every segment
(prep 'centred'; prep 'standardised' also scales every channel of every segment to unit variance, which removes
amplitude differences), concatenates the segments into one recording per class (T = 108,800 samples) and runs
MotifDepth with 34 blocks, so that every block holds five whole segments. Comparisons: clean EEG against each artefact
type, every pair of artefact types (centred only), and ten independently drawn within-split disjoint random splits of the clean segments into two groups
(null control: both groups come from the same population, so any detection is a false positive). Two worker
processes share the comparisons; every comparison has its own seed, so the result does not depend on the order.
Output: data/R_eeg.csv (one row per comparison and preprocessing)."""
import os, sys, time, itertools, hashlib, multiprocessing as mp
import numpy as np, pandas as pd, scipy.io as sio
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import motifdepth_estimation as me, motifdepth_procedure as mdp

N_SEG, NB = 170, 34                  # segments per group; blocks per recording (five segments per block)

def load(folder):
    seg = {}
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".mat"): continue
        x = sio.loadmat(os.path.join(folder, f))["data"].astype(float)
        if x.shape[0] < x.shape[1]: x = x.T                         # samples x channels
        seg.setdefault(int(f.split("_")[0]), []).append(x - x.mean(0))
    return seg

def seed_of(*parts):
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:12], 16)

def recording(segs, idx, rng):
    order = rng.permutation(idx)
    return np.concatenate([segs[i] for i in order], 0)

def compare(name, XA, XB, kind):
    EA, iu = me.edges_from_nodes(XA); EB, _ = me.edges_from_nodes(XB); n = XA.shape[1]
    t0 = time.perf_counter(); o = mdp.motifdepth(EA, EB, iu, n, nb=NB, order2="complete"); dt = time.perf_counter() - t0
    ev = (o.get("certificate") or {}).get("evidence") or {}
    return dict(comparison=name, kind=kind, T=len(XA), n=n, nb=NB, status=o["status"], Dhat=o["Dhat"], p_order1=o["p_order1"],
                p_order2=o["p_order2"], p_lattice=o["p_lattice"], p_global=o["p_global"], support=str(o["S_hat"]),
                n_candidates=o["n_candidates"], effect_d=o.get("effect_d", np.nan), separating_family=ev.get("family", ""),
                separating_feature=str(ev.get("feature", "")), reason=o["reason"], time_s=dt)

SEG = None

def run_job(job):
    name, kind, prep, a, b = job
    rng = np.random.default_rng(seed_of("eeg", name))
    if kind == "null":
        idx = rng.permutation(len(SEG[prep][0]))[:2 * N_SEG]; ia, ib = idx[:N_SEG], idx[N_SEG:]
        XA, XB = recording(SEG[prep][0], ia, rng), recording(SEG[prep][0], ib, rng)
    else:
        ia = rng.permutation(len(SEG[prep][a]))[:N_SEG]; ib = rng.permutation(len(SEG[prep][b]))[:N_SEG]
        XA, XB = recording(SEG[prep][a], ia, rng), recording(SEG[prep][b], ib, rng)
    r = compare(name, XA, XB, kind); r["prep"] = prep
    print(prep, name, r["status"], r["Dhat"], f"{r['time_s']:.1f} s", flush=True)
    return r

def class_counts(folder):
    """Number of segments per class (data/R_eeg_classes.csv)."""
    names = [f for f in os.listdir(folder) if f.endswith(".mat")]
    d = pd.Series([int(f.split("_")[0]) for f in names]).value_counts().sort_index()
    out = pd.DataFrame(dict(cls=d.index, n_segments=d.values))
    out.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "R_eeg_classes.csv"), index=False)
    return out

def main(folder, only=None, workers=2):
    global SEG
    class_counts(folder)
    cen = load(folder)
    std = {k: [x / (x.std(0) + 1e-12) for x in v] for k, v in cen.items()}
    SEG = {"centred": cen, "standardised": std}
    jobs = []
    for prep in ("centred", "standardised"):
        jobs += [(f"clean vs clean, split {s + 1}", "null", prep, 0, 0) for s in range(10)]
        jobs += [(f"clean vs artefact {k}", "clean-artefact", prep, 0, k) for k in range(1, 8)]
    jobs += [(f"artefact {a} vs artefact {b}", "artefact-artefact", "centred", a, b) for a, b in itertools.combinations(range(1, 8), 2)]
    if only: jobs = [j for j in jobs if any(o == j[0] for o in only)]
    with mp.get_context("fork").Pool(workers) as pool: rows = pool.map(run_job, jobs, chunksize=1)
    out = pd.DataFrame(rows)
    if not only: out.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "R_eeg.csv"), index=False)
    return out

if __name__ == "__main__":
    args = sys.argv[1:]; only = None
    if "--only" in args: i = args.index("--only"); only = args[i + 1:]; args = args[:i]
    main(args[0], only)

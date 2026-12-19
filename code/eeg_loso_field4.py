"""Participant-held-out EEG classification with the fourth filename field as the
participant identifier.

Artefact files are named class_f2_f3_f4.mat. The fourth field takes 15 values
and each value holds about 12 segments of every artefact class, which matches a
15-participant recording design. Every fold below holds out all segments of one
fourth-field value, so no participant contributes to both training and test.
Clean files (class 0) carry no participant field and are excluded, as before.

Two designs are run on the same segments:
  fixed  : five fixed feature panels, RBF-SVM with C = 1, no tuning;
  nested : amplitude and band-power baseline plus moment panels, C chosen from
           (0.3, 3, 30) in inner leave-one-participant-out folds of the
           training participants only.
The nested ablation separates the edge moment orders: order 1 (lagged edge
means), order 2 (fourth-order node moments), the order-3 cycle panel and the
order-5 cycle panel. The prespecified comparison of each extended nested panel with the baseline is
a participant-cluster bootstrap of the pooled macro-F1 difference (10,000
resamples of held-out units) with Holm correction across the seven contrasts.
Participant-level Wilcoxon signed-rank tests and exact McNemar tests on pooled
predictions are reported beside it.
With --units components the held-out unit is a connected component of the
second and fourth fields, so that neither field is shared between training and
test sets (five units). --units field2 repeats the earlier recording-group
folds with the same features, as a reproduction check.

Run: OPENBLAS_NUM_THREADS=1 python code/eeg_loso_field4.py /path/to/mat_directory
     [--out data] [--jobs 4] [--units field4|components]
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, scipy, sklearn
from scipy.io import loadmat
from scipy.stats import wilcoxon, binomtest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eeg_validation_2026 import standardise, feat, probe, baseline, WALKS  # noqa: E402

LABELS = list(range(1, 8))
GRID = (0.3, 3.0, 30.0)
ORDER3 = [i for i, w in enumerate(WALKS) if len(w) == 3]
ORDER5 = [i for i, w in enumerate(WALKS) if len(w) == 5]


def parse_name(name):
    parts = Path(name).stem.split('_')
    cls = int(parts[0])
    f2 = int(parts[1])
    f4 = int(parts[3]) if len(parts) >= 4 else -1
    return cls, f2, f4


def segment_features(path):
    raw = np.asarray(loadmat(path)['data'], dtype='<f8').T.copy()
    if raw.shape != (640, 14) or not np.isfinite(raw).all():
        raise ValueError(f'invalid segment {path.name}: {raw.shape}')
    sha = hashlib.sha256(raw.tobytes()).hexdigest()
    z = standardise(raw)
    cen = raw - raw.mean(0)
    f1, f2, f3 = feat(z)
    bp, q = baseline(z)
    p, c = probe(z)
    amp = np.r_[np.log(np.maximum(cen.std(0), 1e-12)),
                np.log(np.maximum(np.mean(np.abs(np.diff(raw, axis=0)), axis=0), 1e-12)),
                np.log(np.maximum(np.quantile(np.abs(cen), .95, axis=0), 1e-12))]
    return sha, dict(f1=f1, f2=f2, f3=f3, bp=bp, q=q, p=p, c=c, amp=amp)


def load(folder, jobs, manifest):
    files = sorted(p for p in folder.glob('*.mat'))
    if not files:
        raise SystemExit(f'no .mat files in {folder}')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        res = list(pool.map(segment_features, files, chunksize=16))
    rows, feats = [], []
    for p, (sha, f) in zip(files, res):
        cls, f2, f4 = parse_name(p.name)
        rows.append(dict(file=p.name, cls=cls, field2=f2, field4=f4, sha256=sha))
        feats.append(f)
    d = pd.DataFrame(rows)
    check = None
    if manifest is not None and manifest.exists():
        m = pd.read_csv(manifest)[['file', 'sha256']].rename(columns={'sha256': 'sha_manifest'})
        j = d.merge(m, on='file', how='left')
        check = dict(files_in_manifest=int(j.sha_manifest.notna().sum()),
                     hash_mismatches=int((j.sha_manifest.notna() & (j.sha_manifest != j.sha256)).sum()),
                     files_not_in_manifest=int(j.sha_manifest.isna().sum()))
    return d, feats, check


def valid_mask(d):
    art = d[(d.cls > 0) & (d.field4 > 0)]
    cross = art.groupby('sha256').agg(n_cls=('cls', 'nunique'), n_p=('field4', 'nunique'))
    conflict = set(cross[(cross.n_cls > 1) | (cross.n_p > 1)].index)
    return ((d.cls > 0) & (d.field4 > 0) & ~d.sha256.isin(conflict) & ~d.sha256.duplicated()).to_numpy(), len(conflict)


# Worker state is set once per process (fork) to avoid pickling the matrices.
_S = {}


def _svm(C):
    return make_pipeline(StandardScaler(), SVC(C=C, kernel='rbf', gamma='scale', class_weight='balanced'))


def _f1(yt, yp):
    return f1_score(yt, yp, labels=sorted(set(yt)), average='macro', zero_division=0)


def fixed_fold(s):
    y, g, F = _S['y'], _S['g'], _S['fixed']
    tr = np.flatnonzero(g != s); te = np.flatnonzero(g == s)
    fold, pred = [], []
    for name, X in F.items():
        yp = _svm(1.0).fit(X[tr], y[tr]).predict(X[te])
        present = sorted(set(y[te]))
        fold.append(dict(model=name, participant=s, n_train=len(tr), n_test=len(te), classes_present=len(present),
                         accuracy=accuracy_score(y[te], yp), macro_f1=_f1(y[te], yp),
                         balanced_accuracy=recall_score(y[te], yp, labels=present, average='macro', zero_division=0)))
        pred += [dict(model=name, participant=s, idx=int(i), true=int(y[i]), pred=int(v)) for i, v in zip(te, yp)]
    return fold, pred


def nested_fold(s):
    y, g, F = _S['y'], _S['g'], _S['nested']
    P = sorted(set(g)); tr = np.flatnonzero(g != s); te = np.flatnonzero(g == s)
    fold, pred, inner = [], [], []
    for name, X in F.items():
        means = {}
        for C in GRID:
            sc = []
            for h in P:
                if h == s:
                    continue
                it = tr[g[tr] != h]; iv = tr[g[tr] == h]
                v = _f1(y[iv], _svm(C).fit(X[it], y[it]).predict(X[iv]))
                sc.append(v); inner.append(dict(outer=s, model=name, C=C, inner=h, macro_f1=v))
            means[C] = float(np.mean(sc))
        best = max(GRID, key=lambda C: (means[C], -C))
        yp = _svm(best).fit(X[tr], y[tr]).predict(X[te])
        fold.append(dict(model=name, participant=s, C=best, n_test=len(te), inner_mean_macro_f1=means[best],
                         macro_f1=_f1(y[te], yp), accuracy=accuracy_score(y[te], yp)))
        pred += [dict(model=name, participant=s, idx=int(i), true=int(y[i]), pred=int(v)) for i, v in zip(te, yp)]
    return fold, pred, inner


def _init(state):
    _S.update(state)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p))
    q[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return q


def summarise(fold, pred, files):
    rows = []
    for name, h in pred.groupby('model', sort=False):
        f = fold[fold.model == name]
        rows.append(dict(model=name, n=len(h), n_participants=f.participant.nunique(),
                         pooled_accuracy=accuracy_score(h.true, h.pred),
                         pooled_macro_f1=f1_score(h.true, h.pred, labels=LABELS, average='macro', zero_division=0),
                         mean_participant_macro_f1=f.macro_f1.mean(), sd_participant_macro_f1=f.macro_f1.std(ddof=1),
                         min_participant_macro_f1=f.macro_f1.min(), max_participant_macro_f1=f.macro_f1.max()))
    return pd.DataFrame(rows)


def components(f2, f4):
    """Connected components of the bipartite graph linking second- and fourth-field values."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in zip(f2, f4):
        ra, rb = find(('f2', a)), find(('f4', b))
        if ra != rb:
            parent[rb] = ra
    roots = {}
    lab = np.array([roots.setdefault(find(('f2', a)), len(roots) + 1) for a in f2])
    return lab


def _macro_f1_cm(cm):
    """Macro-F1 over all labels from confusion matrices (..., L, L); absent labels score 0."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.).mean(-1)


def cluster_bootstrap(pred, ref, models, B=10000, seed=20261219):
    """Held-out-unit bootstrap of the pooled macro-F1 difference, Holm across models."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(pred.participant.unique()))
    counts = np.stack([np.bincount(r, minlength=len(units)) for r in rng.integers(0, len(units), (B, len(units)))])

    def unit_cm(m):
        h = pred[pred.model == m]
        return np.stack([confusion_matrix(h[h.participant == u].true, h[h.participant == u].pred, labels=LABELS)
                         for u in units]).astype(float)
    ca = unit_cm(ref); fa = _macro_f1_cm(np.tensordot(counts, ca, 1))
    out = []
    for m in models:
        cb = unit_cm(m)
        obs = _macro_f1_cm(cb.sum(0)) - _macro_f1_cm(ca.sum(0))
        d = _macro_f1_cm(np.tensordot(counts, cb, 1)) - fa
        p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
        out.append(dict(reference=ref, model=m, delta_pooled_macro_f1=obs, ci_low=np.quantile(d, .025),
                        ci_high=np.quantile(d, .975), bootstrap_p=p, resamples=B))
    t = pd.DataFrame(out); t['bootstrap_p_holm'] = holm(t.bootstrap_p)
    return t


def paired(fold, pred, ref, models, design):
    """Participant-level Wilcoxon and pooled exact McNemar of each model against ref."""
    out = []
    a = fold[fold.model == ref].set_index('participant').macro_f1
    pa = pred[pred.model == ref].set_index('idx')
    for m in models:
        b = fold[fold.model == m].set_index('participant').macro_f1.loc[a.index]
        dlt = b - a
        w = wilcoxon(b, a, method='exact') if np.any(dlt != 0) else None
        pb = pred[pred.model == m].set_index('idx').loc[pa.index]
        ca = pa.pred == pa.true; cb = pb.pred == pb.true
        n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum())
        mc = binomtest(n10, n01 + n10, .5).pvalue if n01 + n10 else 1.0
        out.append(dict(design=design, reference=ref, model=m, mean_delta_macro_f1=dlt.mean(),
                        median_delta_macro_f1=dlt.median(), participants_improved=int((dlt > 0).sum()),
                        participants_worse=int((dlt < 0).sum()), wilcoxon_p=(w.pvalue if w else 1.0),
                        mcnemar_ref_only_correct=n01, mcnemar_model_only_correct=n10, mcnemar_p=mc,
                        predictions_differing=int((pa.pred != pb.pred).sum())))
    t = pd.DataFrame(out)
    t['wilcoxon_p_holm'] = holm(t.wilcoxon_p); t['mcnemar_p_holm'] = holm(t.mcnemar_p)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--out', type=Path, default=Path('data'))
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--manifest', type=Path, default=Path('data/R_eeg_manifest.csv'))
    ap.add_argument('--units', choices=['field4', 'components', 'field2'], default='field4')
    a = ap.parse_args()
    tag = {'field4': 'f4', 'components': 'comp', 'field2': 'f2'}[a.units]
    a.out.mkdir(parents=True, exist_ok=True)
    d, feats, check = load(a.folder, a.jobs, a.manifest)
    valid, n_conflict = valid_mask(d)
    d['valid'] = valid
    if a.units == 'field4':
        d.to_csv(a.out / f'R_eeg_{tag}_manifest.csv', index=False)
    v = np.flatnonzero(valid)
    st = {k: np.stack([feats[i][k] for i in v]) for k in feats[0]}
    c3, c5 = st['c'][:, ORDER3], st['c'][:, ORDER5]
    A = np.c_[st['amp'], st['bp']]
    fixed = {'Band power': st['bp'], 'Lagged node covariance': st['q'], 'Order 1': st['f1'],
             'Orders 1+2': np.c_[st['f1'], st['f2']], 'Orders 1+2+cycles': np.c_[st['f1'], st['f2'], st['f3']]}
    nested = {'Amplitude+band power': A,
              'Baseline+order 1': np.c_[A, st['f1']],
              'Baseline+order 2': np.c_[A, st['p']],
              'Baseline+orders 1,2': np.c_[A, st['f1'], st['p']],
              'Baseline+order-3 cycles': np.c_[A, c3],
              'Baseline+order-5 cycles': np.c_[A, c5],
              'Baseline+orders 1,2,3': np.c_[A, st['f1'], st['p'], c3],
              'Baseline+orders 1,2,cycles': np.c_[A, st['f1'], st['p'], st['c']]}
    y = d.cls.to_numpy()[v]
    g = {'field4': lambda: d.field4.to_numpy()[v], 'field2': lambda: d.field2.to_numpy()[v],
         'components': lambda: components(d.field2.to_numpy()[v], d.field4.to_numpy()[v])}[a.units]()
    files = d.file.to_numpy()[v]
    P = sorted(set(g))
    for s in P:
        assert not set(d.sha256.to_numpy()[v][g == s]) & set(d.sha256.to_numpy()[v][g != s])
    state = dict(y=y, g=g, fixed=fixed, nested=nested)
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=_init, initargs=(state,)) as pool:
        fx = list(pool.map(fixed_fold, P))
        print('fixed LOSO done', flush=True)
        nx = list(pool.map(nested_fold, P))
        print('nested LOSO done', flush=True)
    ff = pd.DataFrame([r for f, _ in fx for r in f]); fp = pd.DataFrame([r for _, p in fx for r in p])
    nf = pd.DataFrame([r for f, _, _ in nx for r in f]); npd = pd.DataFrame([r for _, p, _ in nx for r in p])
    ni = pd.DataFrame([r for _, _, i in nx for r in i])
    for t in (fp, npd):
        t.insert(2, 'file', files[t.idx.to_numpy()])
    ff.to_csv(a.out / f'R_eeg_{tag}_loso_folds.csv', index=False)
    fp.drop(columns='idx').to_csv(a.out / f'R_eeg_{tag}_loso_predictions.csv', index=False)
    nf.to_csv(a.out / f'R_eeg_{tag}_nested_folds.csv', index=False)
    npd.drop(columns='idx').to_csv(a.out / f'R_eeg_{tag}_nested_predictions.csv', index=False)
    ni.to_csv(a.out / f'R_eeg_{tag}_nested_inner.csv', index=False)
    sf = summarise(ff, fp, files); sn = summarise(nf, npd, files)
    sf.to_csv(a.out / f'summary_eeg_{tag}_loso.csv', index=False)
    sn.to_csv(a.out / f'summary_eeg_{tag}_nested.csv', index=False)
    for name, h in fp.groupby('model', sort=False):
        name_tag = name.lower().replace(' ', '_').replace('+', 'plus')
        pd.DataFrame(confusion_matrix(h.true, h.pred, labels=LABELS), index=LABELS, columns=LABELS) \
            .to_csv(a.out / f'R_eeg_{tag}_loso_confusion_{name_tag}.csv')
    base = 'Amplitude+band power'
    pr = pd.concat([
        paired(nf, npd, base, [m for m in nested if m != base], 'nested'),
        paired(nf, npd, 'Baseline+orders 1,2', ['Baseline+orders 1,2,3', 'Baseline+orders 1,2,cycles'], 'nested-cycles'),
        paired(ff, fp, 'Orders 1+2', ['Orders 1+2+cycles'], 'fixed-cycles'),
        paired(ff, fp, 'Band power', ['Orders 1+2+cycles'], 'fixed')], ignore_index=True)
    pr.to_csv(a.out / f'summary_eeg_{tag}_paired.csv', index=False)
    meta = dict(n_files=len(d), n_artifact=int((d.cls > 0).sum()), n_valid=int(valid.sum()),
                n_conflicting_hashes=n_conflict, n_participants=len(P),
                segments_per_participant={int(k): int(n) for k, n in zip(*np.unique(g, return_counts=True))},
                manifest_check=check, grid=list(GRID),
                versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              sklearn=sklearn.__version__))
    bs = cluster_bootstrap(npd, base, [m for m in nested if m != base])
    bs.to_csv(a.out / f'summary_eeg_{tag}_bootstrap.csv', index=False)
    meta['units'] = a.units
    (a.out / f'summary_eeg_{tag}.json').write_text(json.dumps(meta, indent=1))
    print(sf.to_string(index=False)); print(sn.to_string(index=False))
    print(bs.to_string(index=False))
    print(pr[['design', 'model', 'mean_delta_macro_f1', 'participants_improved', 'wilcoxon_p_holm', 'mcnemar_p_holm']]
          .to_string(index=False))


if __name__ == '__main__':
    main()

# MotifDepth

MotifDepth computes the minimum edge-moment order at which two stationary multichannel processes differ when only
their edge time series (instantaneous products of channel signals) are observed. The package contains the exact
theory (relation lattice, parity-expanded breadth-first search, integer programming, Isserlis–Wick moments), a
three-way estimation procedure for finite recordings, competing edge-only baselines, symbolic certificates with an
independent verifier, and the experiment scripts.

Repository: https://github.com/mhmtbygn/MotifDepth

## Installation and quick start

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests                 # unit tests (seconds)
python run_all.py --quick                 # tests, exact checks and one pair per stochastic condition (minutes)
python run_all.py                         # full synthetic run (several hours on four CPU cores)
```

Python 3.13 was used for the synthetic experiments (versions pinned in `requirements.txt`); the EEG scripts were run
with the environment in `requirements_eeg_reanalysis.txt`.

## Core modules

- `code/motifdepth_core.py` — relation lattice, parity-expanded BFS, integer programme (HiGHS), brute-force
  enumeration, gauge test, exact Isserlis–Wick moments by hafnians, odd girth.
- `code/motifdepth_estimation.py` — exact Gaussian simulation by circulant embedding on `T + 2P + 1` samples, cropped
  to `T` (no wraparound covariance), edge time series, gauge lift, motif series.
- `code/motifdepth_procedure.py` — the estimation procedure: order-1 family; order-2 families (`order2="extended"`,
  default: lags 0–12, compressed; `"complete"`: archived compressed family with lags 1–12, the name is historical;
  `"partial"`: diagonal and mean off-diagonal autocovariances); lattice family with up to eight distinct orderings per
  vector combined by generalized least squares; ordering budget `max(1, 64 // len(W))` orderings per vector, so at
  most `max(64, len(W))` motif series; pooled (default) or cross-fitted selection of the lattice family; Welch or
  block-permutation tests; weighted Bonferroni (0.1, 0.1, 0.8) or Holm across families; three-way output; decision
  certificate. When a support and sign pattern are supplied and the pattern is zero or a gauge pattern, the pair is
  declared gauge-equivalent before any test is run.
- Pooled selection is label-blind and swap-invariant: every lag product, block mean and covariance is computed within
  one recording and the two recordings are combined by an order-free sum (`detect_support_lift`,
  `detect_support_offdiag`, `estimate_lag_up_to_sign` and the matched-support baseline accept a list of recordings).
- `code/motifdepth_baselines.py` — edge-only baselines and node-access references.
- `code/motifdepth_guarded.py` — guarded randomization test with externally fixed support and separated blocks.
- `code/certificate.py`, `code/verify_certificate.py` — certificate generator and independent verifier (the verifier
  imports no MotifDepth module).

## Experiments

| Script | Output |
|---|---|
| `code/exact_experiments.py`, `code/topology_experiments.py`, `code/verify_matrix_theorem.py`, `code/verify_per_instant.py` | exact checks (`data/E*.csv`) |
| `code/run_experiments.py <exp>` with `main calib depth amp lagsets cov channels obs order2 infinite robust ablation cert` | `data/R_<exp>.csv` (set `EXP_OUT` to write elsewhere) |
| `code/run_nonlinear_surrogates.py` (`NL_SEEDS`, default 100) | `data/E16b_nonlinear_surrogates.csv` |
| `code/sample_complexity.py` | `data/sample_complexity_model.csv` |
| `code/run_guarded_validation.py` | `data/R_guarded_revision.csv` |
| `code/summarise_experiments.py`, `code/make_figures.py` | summaries and figures |

Every recording pair has its own seed derived by SHA-256 from (experiment, condition, kind, replicate), and
interrupted experiments resume from the saved rows. `EXP_QUICK=1` runs one pair per condition; `EXP_CONDS` and
`EXP_KINDS` restrict a run.

## EEG scripts

`code/eeg_validation_2026.py`, `code/eeg_overlap_audit.py`, `code/eeg_nested_ablation.py`,
`code/eeg_loso_field4.py` and `code/real_eeg_artifacts.py` read an external folder of 5-s segments (14 channels,
128 Hz) that is not distributed. Artefact file names have four numeric fields (`class_f2_f3_f4.mat`). The fourth
field takes 15 values with about 12 segments of every class each and is used as the participant identifier; the
second field is a recording group. `code/eeg_loso_field4.py` runs the participant-held-out design
(`--units field4`, 15 folds), the design with connected components of the second and fourth fields held out
(`--units components`, 5 folds) and the earlier recording-group folds (`--units field2`, 7 folds), each with fixed
panels and a nested D1/D2/D3/D5 ablation, and writes `data/*_eeg_{f4,comp,f2}_*`:

    OPENBLAS_NUM_THREADS=1 python code/eeg_loso_field4.py /path/to/segments --units field4

`code/subjectwise_eeg.py` runs a paired participant-level test on an independent cohort described by a manifest
(`data/subjectwise_eeg_manifest_template.csv`).

## Verifying a certificate

```bash
python code/verify_certificate.py certificates/cert_S2-3_b10_T50k.json.gz
```

States: `FULLY_VERIFIED` (exit 0), `PARTIALLY_VERIFIED` (2) and `VERIFICATION_FAILED` (1). SHA-256 digests of stored
evidence are listed in `certificates/MANIFEST.json`.

## License

MIT License (see `LICENSE`).

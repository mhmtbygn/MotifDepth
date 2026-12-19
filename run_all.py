"""Reproduce every result file, figure and certificate of MotifDepth.

Usage
  python run_all.py              # everything (several hours on two CPU cores)
  python run_all.py --quick      # unit tests, exact checks and one pair per stochastic condition (minutes)
  python run_all.py --only exact figures

Stages (in order): tests, exact, topology, matrix_theorem, estimation, nonlinear, complexity, eeg (only when
MOTIFDEPTH_EEG_DIR names the folder of the EEG segments), certificates, runtime,
summaries, figures. Every stage writes to data/, figures/ or certificates/ and is safe to repeat;
the stochastic experiments resume from existing rows.
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable

def run(cmd, env=None):
    print(">>", " ".join(cmd), flush=True); t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, **(env or {})})
    print(f"   exit {r.returncode} ({time.time() - t0:.0f} s)", flush=True)
    if r.returncode != 0: sys.exit(r.returncode)

STAGES = {
    "tests":        lambda q: run([PY, "-m", "pytest", "-q", "tests"]),
    "exact":        lambda q: run([PY, "code/exact_experiments.py"] + (["E1", "E11", "E7"] if q else [])),
    "topology":     lambda q: None if q else run([PY, "code/topology_experiments.py"]),
    "matrix_theorem":     lambda q: run([PY, "code/verify_matrix_theorem.py"]) or run([PY, "code/verify_per_instant.py"]),
    "estimation":   lambda q: run([PY, "code/run_experiments.py", "main", "calib", "depth", "amp", "lagsets", "cov", "channels", "obs",
                                    "order2", "infinite", "robust", "ablation"], env={"EXP_QUICK": "1", "EXP_OUT": "data/quick"} if q else None),
    "nonlinear":    lambda q: None if q else run([PY, "code/run_nonlinear_surrogates.py"]),
    "complexity":   lambda q: None if q else run([PY, "code/sample_complexity.py"]),
    "eeg":          lambda q: None if (q or not os.environ.get("MOTIFDEPTH_EEG_DIR")) else run([PY, "code/real_eeg_artifacts.py", os.environ["MOTIFDEPTH_EEG_DIR"]]),
    "eeg_reanalysis": lambda q: None if (q or not os.environ.get("MOTIFDEPTH_EEG_DIR")) else (run([PY, "code/eeg_validation_2026.py", os.environ["MOTIFDEPTH_EEG_DIR"]]) or run([PY, "code/eeg_overlap_audit.py", os.environ["MOTIFDEPTH_EEG_DIR"]]) or run([PY, "code/eeg_nested_ablation.py", os.environ["MOTIFDEPTH_EEG_DIR"]])),
    "certificates": lambda q: run([PY, "code/run_experiments.py", "cert"]) or run([PY, "code/verify_certificate.py"] + sorted(
                        os.path.join("certificates", f) for f in os.listdir(os.path.join(ROOT, "certificates"))
                        if f.startswith(("cert_", "decision_")))) or run([PY, "code/tamper_certificates.py"]),
    "revision_validation": lambda q: None if q else (run([PY, "code/run_guarded_validation.py", "100"]) or run([PY, "code/audit_eeg_multiple_comparisons.py"])),
    "runtime":      lambda q: None if q else run([PY, "code/runtime.py"]),
    "summaries":    lambda q: run([PY, "-c", "import sys; sys.path.insert(0,'code'); import summarise_experiments as s; s.summarise_experiments()"]),
    "figures":      lambda q: run([PY, "code/make_figures.py"]),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.quick: os.makedirs(os.path.join(ROOT, "data", "quick"), exist_ok=True)
    for name in (a.only or list(STAGES)):
        print(f"=== {name} ===", flush=True); STAGES[name](a.quick)

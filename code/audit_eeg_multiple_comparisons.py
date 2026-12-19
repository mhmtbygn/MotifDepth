"""Recalculate Holm adjustment of archived per-comparison p-values; no new EEG."""
from pathlib import Path
import numpy as np,pandas as pd
import motifdepth_procedure as mp
r=Path(__file__).resolve().parents[1]
d=pd.read_csv(r/"data/R_eeg.csv",keep_default_na=False)
d["p_holm_within_preprocessing_comparison_family"]=np.nan
for (prep,kind),g in d.groupby(["prep","kind"]):
    if kind=="null": continue  # repeated splits are diagnostic, not independent trials
    d.loc[g.index,"p_holm_within_preprocessing_comparison_family"]=mp.holm(np.asarray(g.p_global,float))
d.to_csv(r/"data/R_eeg_multiplicity_audit.csv",index=False)
print(d.groupby(["prep","kind"])["p_holm_within_preprocessing_comparison_family"].apply(lambda x: (x<.05).sum()))

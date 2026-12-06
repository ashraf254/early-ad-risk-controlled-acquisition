"""
Experiment 96d (revision V5): baseline characteristics of the landmark cohorts (aggregate Table 1 only).
Usage: python 96d_table1.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator
import amy_common as A

ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp96d_table1")
PROC = ROOT / "data/processed"
rows = []


def ms(s):
    s = s.dropna(); return f"{s.mean():.1f} ({s.std():.1f})" if len(s) else "-"


def pct(s):
    return f"{100 * s.mean():.1f}"


for name, f in [("ADNI", "v5_adni_landmark.csv"), ("NACC", "v5_nacc_landmark.csv")]:
    d = pd.read_csv(PROC / f)
    for grp, m in [("CN", d.BL_DX == 1), ("MCI", d.BL_DX == 2), ("All", np.ones(len(d), bool))]:
        x = d[m]; t, e = x.T_YEARS.to_numpy(), x.EVENT.astype(bool).to_numpy()
        tt, ss = kaplan_meier_estimator(e, t); i = np.searchsorted(tt, 3.0, side="right") - 1
        r = {"cohort": name, "group": grp, "n": len(x), "age": ms(x.age), "female_pct": pct(x.female == 1), "education_y": ms(x.educ),
             "apoe4_carrier_pct": pct(x.e4 >= 1) + f" (missing {100 * x.e4.isna().mean():.1f})", "mmse": ms(x.mmse), "moca": ms(x.moca),
             "moca_available_pct": pct(x.moca.notna()), "cdrsb": ms(x.cdrsb), "faq": ms(x.faq),
             "mri_pct": pct(x[[c for c in x.columns if c.startswith("mri_") and c != "mri_icv"]].notna().any(axis=1)),
             "amyloid_pet_pct": pct(x.centiloid.notna()), "csf_pct": pct(x.csf_ptau_ab42.notna()), "plasma_ptau217_pct": pct(x.plasma_ptau217.notna()),
             "landmark_lag_days_median": float(x.T0_LAG_DAYS.median()), "events": int(x.EVENT.sum()), "median_followup_y": round(float(np.median(t)), 2),
             "km_3y_conversion_pct": round(100 * (1 - (ss[i] if i >= 0 else 1.0)), 1)}
        if name == "NACC":
            r["ad_dementia_events"] = int(x.EVENT_AD.sum()); r["deaths_before_dementia"] = int(x.DEATH_BEFORE_DEM.sum())
        rows.append(r)
T = pd.DataFrame(rows); T.to_csv(OUT / "table1_landmark.csv", index=False)
A.log(T.T.to_string())
A.log(f"saved {OUT}")

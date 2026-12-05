"""
Experiment 94: aggregate tables for the manuscript (no patient-level output).
  1. Baseline characteristics by cohort (ADNI, NACC) and baseline diagnosis (CN, MCI): n, age, female, education,
     APOE e4 carriers, MMSE, MoCA, CDR-SB, FAQ, follow-up, dementia events, 3-year converters, modality availability.
  2. Calibration of the final SurvFormer 3-year risk by decile of predicted risk, against the Kaplan-Meier
     3-year conversion in each decile, for the CV, temporal and external designs and stages T1-T3.
Usage: python 94_table1_calibration.py [pred_file=exp90_stage_predictions_final.csv]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp94_table1_calibration")
PROC = ROOT / "data/processed"
PRED = sys.argv[1] if len(sys.argv) > 1 else "exp90_stage_predictions_final.csv"
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)

FA = pd.read_csv(PROC / "adni_features_exp89.csv"); FN = pd.read_csv(PROC / "nacc_features_exp89.csv")
MRI = [c for c in FA.columns if c.endswith(("_vol", "_thk")) or c.startswith(("hippo", "latvent"))]


def km_at(t, e, h=3.0):
    o = np.argsort(t); t, e = t[o], e[o]; s = 1.0; n = len(t)
    for i in range(n):
        if t[i] > h:
            break
        if e[i]:
            s *= 1 - 1 / (n - i)
    return 1 - s


def msd(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return f"{x.mean():.1f} ({x.std():.1f})" if len(x) else "--"


def pct(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return f"{100 * x.mean():.1f}" if len(x) else "--"


rows = []
for name, F, evcol in [("ADNI", FA, "EVENT"), ("NACC", FN, "EVENT")]:
    for grp, m in [("CN", F.BL_DX == 1), ("MCI", F.BL_DX == 2), ("All", F.BL_DX.isin([1, 2]))]:
        x = F[m]
        conv3 = ((x[evcol] == 1) & (x.T_YEARS <= 3)).sum(); ev3 = (((x[evcol] == 1) & (x.T_YEARS <= 3)) | (x.T_YEARS >= 3)).sum()
        r = dict(cohort=name, group=grp, n=len(x), age=msd(x.age), female_pct=pct(x.female), educ=msd(x.educ), e4_carrier_pct=pct(x.e4 > 0),
                 mmse=msd(x.mmse), moca=msd(x.moca), cdrsb=msd(x.cdrsb), faq=msd(x.faq), followup_median_y=f"{x.T_YEARS.median():.1f}",
                 dementia_events=int(x[evcol].sum()), conv3y=f"{conv3}/{ev3}",
                 km_3y_pct=f"{100 * km_at(x.T_YEARS.to_numpy(), x[evcol].to_numpy()):.1f}",
                 mri_pct=pct(x[MRI].notna().any(axis=1)))
        if name == "ADNI":
            r.update(amyloid_pet_pct=pct(x.centiloid.notna()), csf_pct=pct(x.csf_ptau_ab42.notna()), plasma_pct=pct(x.plasma_ptau217.notna()),
                     any_biomarker_pct=pct(x[["centiloid", "csf_ptau_ab42", "plasma_ptau217"]].notna().any(axis=1)))
        if name == "NACC":
            r.update(ad_dementia_events=int(x.EVENT_AD.sum()))
        rows.append(r)
t1 = pd.DataFrame(rows); t1.to_csv(OUT / "table1_baseline_characteristics.csv", index=False)
log("=== Table 1 ==="); log(t1.T.to_string())

P = pd.read_csv(PROC / PRED)
cal = []
for (design, test, pop, stage), d in P.groupby(["design", "test", "pop", "stage"]):
    if stage == "T0_demo_apoe":
        continue
    d = d.copy(); d["dec"] = pd.qcut(d.risk3y.rank(method="first"), 10, labels=False)
    for k, g in d.groupby("dec"):
        cal.append(dict(design=design, test=test, pop=pop, stage=stage, decile=int(k) + 1, n=len(g), pred_mean=g.risk3y.mean(),
                        obs_km=km_at(g.T_YEARS.to_numpy(), g.EVENT.to_numpy())))
cb = pd.DataFrame(cal); cb.to_csv(OUT / "calibration_deciles.csv", index=False)
summ = cb.groupby(["design", "test", "pop", "stage"]).apply(lambda g: pd.Series(dict(
    ece=np.average(np.abs(g.pred_mean - g.obs_km), weights=g.n), mean_pred=np.average(g.pred_mean, weights=g.n),
    mean_obs=np.average(g.obs_km, weights=g.n)))).reset_index()
summ.to_csv(OUT / "calibration_summary.csv", index=False)
log("\n=== Calibration (decile ECE, KM 3-year) ==="); log(summ.round(3).to_string(index=False))
log(f"\nEXPERIMENT 94 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

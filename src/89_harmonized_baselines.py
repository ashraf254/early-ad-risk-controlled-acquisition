"""
Experiment 89: harmonised ADNI-NACC feature matrix and classical baselines for early prediction of
dementia from cognitively normal (CN) or MCI baseline.

Features (one row per participant, baseline of Exp 88)
  T0 demographics + APOE e4 count
  T1 T0 + cognition and function (MMSE, MoCA, CDR-SB, FAQ, logical memory immediate/delayed, Trails B,
     animal fluency) + baseline MCI indicator
  T2 T1 + structural MRI (FreeSurfer volumes and thickness of AD-signature regions)
  T3 T2 + ADNI-only biomarkers (ADAS-Cog 13, amyloid PET Centiloid, CSF p-tau/Abeta42, plasma p-tau217); internal only
MRI harmonisation: within each cohort, volumes are residualised on intracranial volume and thicknesses
centred, both against that cohort's CN participants, and divided by the CN residual SD (CN-referenced W-scores).
This uses diagnosis at baseline (a predictor), never the outcome.

Outcomes: time to first dementia diagnosis (any cause; NACC also AD etiology) and 3-year conversion
(converted by 3 years vs followed at least 3 years without conversion).

Designs: (A) ADNI repeated 5-fold CV; (B) temporal ADNI1+GO/2 -> ADNI3; (C) external ADNI -> NACC (T0-T2).
Populations: ALL (CN+MCI) and MCI only (trained and tested within the population).
Models: Cox (ridge), random survival forest, gradient-boosted survival; for 3-year conversion LR and XGBoost.
Metrics: Harrell C, Uno C (tau 5 y), time-dependent AUC at 2/3/5 y, integrated Brier score; AUROC, AUPRC, Brier,
calibration intercept/slope; bootstrap 95% intervals for B and C.

Sensitivity tiers T1_noCDRFAQ and T2_noCDRFAQ drop CDR-SB and FAQ, which enter the clinical definition of
dementia (criterion contamination).
Usage: python 89_harmonized_baselines.py [quick]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp89_harmonized_baselines")
PROC, RAW = ROOT / "data/processed", ROOT / "data/raw"
RDA = RAW / "clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data"
NACC = ROOT / "data/external/nacc/raw"
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
SEED, WIN, BOOT = 89, 90, (100 if QUICK else 500)
TIMES = [2.0, 3.0, 5.0]
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
try:
    from sksurv.util import Surv
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score
    HAS_SKSURV = True
except Exception as e:
    log(f"scikit-survival not available ({e}); survival models skipped"); HAS_SKSURV = False
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def rda(name):
    f = RDA / f"{name}.rda"
    if not f.exists():
        log(f"  [missing] {name}"); return None
    import pyreadr
    t = next(iter(pyreadr.read_r(str(f)).values()))
    if "RID" in t:
        t["RID"] = pd.to_numeric(t.RID, errors="coerce")
    return t


def pick(t, cands, contains=None):
    if t is None:
        return None
    for c in cands:
        if c in t.columns:
            return c
    if contains:
        for c in t.columns:
            if all(k in c.upper() for k in contains):
                return c
    return None


def attach(base, t, date_cands, value_cols, win=WIN, key="RID", qc=True):
    """nearest row within +-win days of BL_DATE; returns DataFrame of value_cols aligned to base"""
    out = pd.DataFrame(index=base.index, columns=value_cols, dtype=float)
    if t is None:
        return out
    dc = pick(t, date_cands)
    if dc is None:
        log(f"    no date column among {date_cands}"); return out
    t = t.copy()
    if qc and "HAS_QC_ERROR" in t:
        t = t[~t.HAS_QC_ERROR.astype(str).str.strip().str.lower().isin(A.TRUE_SET)]
    t["D_"] = A.to_date(t[dc].astype("string"))
    vc = [c for c in value_cols if c in t]
    for c in vc:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t.dropna(subset=["D_"])
    m = base[[key, "BL_DATE"]].reset_index().merge(t[[key, "D_"] + vc], on=key)
    m["gap"] = (m.D_ - m.BL_DATE).dt.days.abs()
    m = m[m.gap <= win].dropna(subset=vc, how="all").sort_values(["index", "gap"]).groupby("index").head(1).set_index("index")
    for c in vc:
        out[c] = m[c].reindex(base.index)
    return out


# ============================================================ load baselines
ab = pd.read_csv(PROC / "adni_progression_baseline.csv", parse_dates=["BL_DATE", "MRI_DATE"])
nb = pd.read_csv(PROC / "nacc_progression_baseline.csv", parse_dates=["BL_DATE", "MRI_DATE"])
log(f"ADNI baseline {len(ab)}, NACC baseline {len(nb)}")

# ============================================================ ADNI features
log("\n=== ADNI features ===")
FA = pd.DataFrame(index=ab.index)
dm = rda("PTDEMOG")
if dm is not None:
    g = lambda c: dm[["RID", c]].dropna().groupby("RID")[c].first() if c in dm else pd.Series(dtype=object)
    yy = pd.to_numeric(g("PTDOBYY"), errors="coerce")
    FA["age"] = ab.BL_DATE.dt.year + (ab.BL_DATE.dt.month - 7) / 12 - ab.RID.map(yy)
    sx = g("PTGENDER").astype(str).str.lower()
    FA["female"] = ab.RID.map(sx).map(lambda v: 1.0 if str(v).startswith(("f", "2")) else (0.0 if str(v).startswith(("m", "1")) else np.nan))
    FA["educ"] = ab.RID.map(pd.to_numeric(g("PTEDUCAT"), errors="coerce"))
ap = rda("APOERES")
if ap is not None:
    gt = ap.dropna(subset=["GENOTYPE"]).groupby("RID").GENOTYPE.first().astype(str)
    FA["e4"] = ab.RID.map(gt.str.count("4")).astype(float)
for fn, col, new in [("MMSE.csv", "MMSCORE", "mmse"), ("CDR.csv", "CDRSB", "cdrsb"), ("ADAS.csv", "TOTAL13", "adas13")]:
    t = pd.read_csv(PROC / "clinical_exp27" / fn, low_memory=False); t["RID"] = pd.to_numeric(t.RID, errors="coerce")
    FA[new] = attach(ab, t, ["VISDATE", "EXAMDATE", "USERDATE"], [col])[col]
faq = rda("FAQ"); c = pick(faq, ["FAQTOTAL"], ["FAQ", "TOTAL"])
FA["faq"] = attach(ab, faq, ["VISDATE", "EXAMDATE"], [c])[c] if c else np.nan
moca = rda("MOCA"); c = pick(moca, ["MOCA", "MOCATOTAL", "MOCA_TOTAL"], ["MOCA", "TOT"])
FA["moca"] = attach(ab, moca, ["VISDATE", "EXAMDATE"], [c])[c] if c else np.nan
log(f"  FAQ column {pick(faq, ['FAQTOTAL'], ['FAQ', 'TOTAL'])}; MoCA column {c}")
nbat = rda("NEUROBAT")
nm = {"lm_imm": ["LIMMTOTAL"], "lm_del": ["LDELTOTAL"], "trailsb": ["TRABSCOR"], "animals": ["CATANIMSC"]}
for k, cands in nm.items():
    c = pick(nbat, cands)
    FA[k] = attach(ab, nbat, ["VISDATE", "EXAMDATE"], [c])[c] if c else np.nan
    log(f"  {k}: {c}")
FA.loc[(FA.trailsb < 0) | (FA.trailsb > 300), "trailsb"] = np.nan
FA["mci"] = (ab.BL_DX == 2).astype(float)

# MRI (ADSP-PHC FreeSurfer, non-ComBat values so that both cohorts use the same normalisation)
fs = rda("ADSP_PHC_T1_FS")
fs["D_"] = A.to_date(fs.PHC_SCANDATE.astype("string"))
REG = [("entorhinal", "ENT"), ("parahippocampal", "PARHIP"), ("fusiform", "FUS"), ("inferiortemporal", "INFTEMP"),
       ("middletemporal", "MIDTEMP"), ("superiortemporal", "SUPTEM"), ("precuneus", "PRECUN"), ("isthmuscingulate", "ISTHC"),
       ("posteriorcingulate", "POSCIN"), ("inferiorparietal", "INFPAR"), ("supramarginal", "SUPMAR"), ("superiorfrontal", "SUPFR")]
NACC_THK = {"ENT": "ENTM", "PARHIP": "PARHIPM", "FUS": "FUSM", "INFTEMP": "INFTEMM", "MIDTEMP": "MIDTEMM", "SUPTEM": "SUPTEMM",
            "PRECUN": "PRECUNM", "ISTHC": "ISTHCM", "POSCIN": "POSCINM", "INFPAR": "INFPARM", "SUPMAR": "SUPMARM", "SUPFR": "SUPFRM"}
MRIMAP = [("hippo_L", "Left_Hippocampus", "LHIPPO", "vol"), ("hippo_R", "Right_Hippocampus", "RHIPPO", "vol"),
          ("latvent_L", "Left_Lateral_Ventricle", "LLATVENT", "vol"), ("latvent_R", "Right_Lateral_Ventricle", "RLATVENT", "vol"),
          ("brain", "BrainSegVolNotVent", "NACCBRNV", "vol")]
for r, code in REG:
    for h, H in (("lh", "L"), ("rh", "R")):
        MRIMAP.append((f"{r}_{H}_vol", f"{h}_{r}_volume", f"{H}{code}", "vol"))
        MRIMAP.append((f"{r}_{H}_thk", f"{h}_{r}_thickness", f"{H}{NACC_THK[code]}", "thk"))
ICV_A, ICV_N = "EstimatedTotalIntraCranialVol", "NACCICV"
cols_a = [m[1] for m in MRIMAP if m[1] in fs] + [ICV_A, "PHC_Age_T1"]
log(f"  MRI map: {len(MRIMAP)} features, ADNI columns found {len(cols_a) - 1}; missing {[m[1] for m in MRIMAP if m[1] not in fs][:10]}")
m = ab[["RID", "MRI_DATE"]].reset_index().merge(fs[["RID", "D_"] + cols_a], on="RID")
m["gap"] = (m.D_ - m.MRI_DATE).dt.days.abs()
m = m[m.gap <= 30].sort_values(["index", "gap"]).groupby("index").head(1).set_index("index").reindex(ab.index)
MA = pd.DataFrame({k: pd.to_numeric(m[a], errors="coerce") if a in m else np.nan for k, a, _, _ in MRIMAP}, index=ab.index)
MA["icv"] = pd.to_numeric(m[ICV_A], errors="coerce")
age_mri = pd.to_numeric(m["PHC_Age_T1"], errors="coerce")
log(f"  age from PTDEMOG available for {FA['age'].notna().mean() if 'age' in FA else 0:.3f}; filled from PHC_Age_T1 (age at the baseline MRI)")
FA["age"] = FA["age"].where(FA["age"].between(40, 110)) if "age" in FA else np.nan
FA["age"] = FA["age"].fillna(age_mri)

# ADNI-only biomarkers
am = rda("ADSP_PHC_PET_Amyloid_Simple"); c = pick(am, ["PHC_CENTILOIDS", "CENTILOIDS"], ["CENTILOID"])
FA["centiloid"] = attach(ab, am, ["PHC_SCANDATE", "SCANDATE"], [c], win=180)[c] if c else np.nan
log(f"  amyloid column {c}")
csf = rda("UPENNBIOMK_ROCHE_ELECSYS")
if csf is not None:
    for v in ["PTAU", "ABETA42"]:
        csf[v] = pd.to_numeric(csf[v].astype(str).str.replace("<", "").str.replace(">", ""), errors="coerce")
    csf["ptau_ab42"] = csf.PTAU / csf.ABETA42
    FA["csf_ptau_ab42"] = attach(ab, csf, ["EXAMDATE", "DRAWDATE"], ["ptau_ab42"], win=180)["ptau_ab42"]
pl = rda("UPENN_PLASMA_FUJIREBIO_QUANTERIX"); c = pick(pl, ["pT217_F"])
FA["plasma_ptau217"] = attach(ab, pl, ["EXAMDATE"], [c], win=180)[c] if c else np.nan

# ============================================================ NACC features
log("\n=== NACC features ===")
uds_f = NACC / "investigator_ftldlbd_nacc75.csv"
hdr = pd.read_csv(uds_f, nrows=0).columns.tolist()
FAQI = ["BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE", "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL"]
need = ["NACCID", "VISITDATE", "NACCAGE", "NACCSEX", "EDUC", "NACCNE4S", "NACCMMSE", "NACCMOCA", "CDRSUM", "LOGIMEM", "MEMUNITS",
        "TRAILB", "ANIMALS"] + FAQI
uds = pd.concat(pd.read_csv(uds_f, usecols=[c for c in need if c in hdr], chunksize=200000, low_memory=False), ignore_index=True)
uds["BL_DATE"] = pd.to_datetime(uds.VISITDATE, errors="coerce")
u = nb[["NACCID", "BL_DATE"]].reset_index().merge(uds, on=["NACCID", "BL_DATE"], how="left").drop_duplicates("index").set_index("index").reindex(nb.index)


def clean(s, lo, hi):
    s = pd.to_numeric(s, errors="coerce"); return s.where((s >= lo) & (s <= hi))


FN = pd.DataFrame(index=nb.index)
FN["age"] = clean(u.NACCAGE, 18, 110); FN["female"] = clean(u.NACCSEX, 1, 2) - 1; FN["educ"] = clean(u.EDUC, 0, 36)
FN["e4"] = clean(u.NACCNE4S, 0, 2); FN["mmse"] = clean(u.NACCMMSE, 0, 30); FN["moca"] = clean(u.NACCMOCA, 0, 30)
FN["cdrsb"] = clean(u.CDRSUM, 0, 18); FN["lm_imm"] = clean(u.LOGIMEM, 0, 25); FN["lm_del"] = clean(u.MEMUNITS, 0, 25)
FN["trailsb"] = clean(u.TRAILB, 0, 300); FN["animals"] = clean(u.ANIMALS, 0, 77)
fq = pd.concat([clean(u[c], 0, 3) for c in FAQI if c in u], axis=1)
FN["faq"] = (fq.mean(axis=1) * 10).where(fq.notna().sum(axis=1) >= 7)
FN["mci"] = (nb.BL_DX == 2).astype(float)
for c in ["adas13", "centiloid", "csf_ptau_ab42", "plasma_ptau217"]:
    FN[c] = np.nan
mri = pd.read_csv(NACC / "investigator_mri_nacc75.csv", low_memory=False)
mri["MRI_DATE"] = pd.to_datetime(dict(year=mri.MRIYR, month=mri.MRIMO, day=mri.MRIDY), errors="coerce")
mm = nb[["NACCID", "MRI_DATE"]].reset_index().merge(mri, on=["NACCID", "MRI_DATE"], how="left").drop_duplicates("index").set_index("index").reindex(nb.index)


def nclean(s, big=False):
    s = pd.to_numeric(s, errors="coerce")
    bad = (s <= 0) | ((s - 88.8888).abs() < 0.01) | ((s - 8888.8888).abs() < 0.1) | ((s - 888.8888).abs() < 0.1)
    if not big:
        bad |= s >= 88.8
    return s.mask(bad)


MN = pd.DataFrame({k: nclean(mm[n]) if n in mm else np.nan for k, _, n, _ in MRIMAP}, index=nb.index)
MN["brain"] = nclean(mm.get("NACCBRNV"), big=True); MN["icv"] = nclean(mm.get(ICV_N), big=True)
log(f"  NACC MRI columns missing: {[m[2] for m in MRIMAP if m[2] not in mri]}")


# ============================================================ MRI harmonisation (CN-referenced W-scores within cohort)
def wscore(M, cn):
    Z = pd.DataFrame(index=M.index)
    for k, _, _, kind in MRIMAP:
        v = M[k]
        ok = cn & v.notna() & (M.icv.notna() if kind == "vol" else True)
        if ok.sum() < 30:
            Z[k] = np.nan; continue
        if kind == "vol":
            b = np.polyfit(M.icv[ok], v[ok], 1); res = v - np.polyval(b, M.icv)
            Z[k] = res / res[ok].std()
        else:
            Z[k] = (v - v[ok].mean()) / v[ok].std()
    return Z


ZA, ZN = wscore(MA, ab.BL_DX == 1), wscore(MN, nb.BL_DX == 1)
MRI_F = [k for k, _, _, _ in MRIMAP if ZA[k].notna().mean() > 0.5 and ZN[k].notna().mean() > 0.5]
log(f"  MRI features shared with >50% availability in both cohorts: {len(MRI_F)}")
XA = pd.concat([FA, ZA[MRI_F]], axis=1); XN = pd.concat([FN, ZN[MRI_F]], axis=1)
T0F = ["age", "female", "educ", "e4"]
T1F = T0F + ["mmse", "moca", "cdrsb", "faq", "lm_imm", "lm_del", "trailsb", "animals", "mci"]
NOCRIT = [c for c in T1F if c not in ("cdrsb", "faq")]   # without the CDR and functional items that define dementia
TIERS = {"T0_demo_apoe": T0F, "T1_cognition": T1F, "T1_noCDRFAQ": NOCRIT, "T2_mri": T1F + MRI_F, "T2_noCDRFAQ": NOCRIT + MRI_F,
         "T3_biomarkers": T1F + MRI_F + ["adas13", "centiloid", "csf_ptau_ab42", "plasma_ptau217"]}
avail = pd.DataFrame({"ADNI": XA.notna().mean(), "NACC": XN.notna().mean()}).round(3)
avail.to_csv(OUT / "feature_availability.csv"); log("\nFeature availability (share non-missing):"); log(avail.T.to_string())
XA.assign(RID=ab.RID, T_YEARS=ab.T_YEARS, EVENT=ab.EVENT, BL_DX=ab.BL_DX, PHASE=ab.COHORT_PHASE).to_csv(PROC / "adni_features_exp89.csv", index=False)
XN.assign(NACCID=nb.NACCID, T_YEARS=nb.T_YEARS, EVENT=nb.EVENT, EVENT_AD=nb.EVENT_AD, BL_DX=nb.BL_DX).to_csv(PROC / "nacc_features_exp89.csv", index=False)


# ============================================================ models and metrics
def prep():
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])


def surv_models():
    if not HAS_SKSURV:
        return {}
    return {"Cox": lambda: CoxPHSurvivalAnalysis(alpha=1.0, ties="efron"),
            "RSF": lambda: RandomSurvivalForest(n_estimators=150 if QUICK else 300, min_samples_leaf=15, max_features="sqrt",
                                                n_jobs=-1, random_state=SEED),
            "GBSurv": lambda: GradientBoostingSurvivalAnalysis(n_estimators=100 if QUICK else 200, learning_rate=0.05, max_depth=2,
                                                               subsample=0.8, random_state=SEED)}


def bin_models():
    m = {"LR": lambda: LogisticRegression(C=0.5, max_iter=5000)}
    if XClf := XGBClassifier:
        m["XGB"] = lambda: XClf(n_estimators=300, max_depth=2, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8,
                                eval_metric="logloss", random_state=SEED, n_jobs=4)
    return m


def label3(t, e):
    y = np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1)); return y


def surv_metrics(ytr, yte, risk, model=None, Xte=None):
    r = dict(harrell_c=concordance_index_censored(yte["e"], yte["t"], risk)[0])
    tau = min(5.0, yte["t"].max() - 1e-3, ytr["t"].max() - 1e-3)
    try:
        r["uno_c"] = concordance_index_ipcw(ytr, yte, risk, tau=tau)[0]
    except Exception:
        r["uno_c"] = np.nan
    for tt in TIMES:
        try:
            r[f"auc_{int(tt)}y"] = cumulative_dynamic_auc(ytr, yte, risk, [tt])[0][0] if tt < min(yte["t"].max(), ytr["t"].max()) else np.nan
        except Exception:
            r[f"auc_{int(tt)}y"] = np.nan
    if model is not None and hasattr(model, "predict_survival_function"):
        try:
            grid = np.linspace(0.5, min(5.0, yte["t"].max() - 0.01, ytr["t"].max() - 0.01), 20)
            sf = model.predict_survival_function(Xte)
            r["ibs"] = integrated_brier_score(ytr, yte, np.vstack([f(grid) for f in sf]), grid)
        except Exception:
            r["ibs"] = np.nan
    return r


def bin_metrics(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    cal = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y)
    return dict(auroc=roc_auc_score(y, p), auprc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                cal_slope=cal.coef_[0][0], cal_intercept=cal.intercept_[0], prevalence=y.mean())


def boot_ci(fun, n, rs, B=BOOT):
    v = []
    for _ in range(B):
        i = rs.integers(0, n, n)
        try:
            v.append(fun(i))
        except Exception:
            pass
    return (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if v else (np.nan, np.nan)


def fit_eval(Xtr, ttr, etr, Xte, tte, ete, feats, design, cohort_te, pop, tier, rows, ci=False):
    P = prep().fit(Xtr[feats]); A_ = P.transform(Xtr[feats]); B_ = P.transform(Xte[feats])
    if HAS_SKSURV:
        ytr = Surv.from_arrays(etr.astype(bool), ttr, "e", "t"); yte = Surv.from_arrays(ete.astype(bool), tte, "e", "t")
        for name, mk in surv_models().items():
            try:
                mdl = mk().fit(A_, ytr); risk = mdl.predict(B_)
            except Exception as ex:
                log(f"    {name} failed: {ex}"); continue
            r = dict(design=design, test=cohort_te, pop=pop, tier=tier, task="survival", model=name, n_train=len(A_), n_test=len(B_),
                     events_test=int(ete.sum()), **surv_metrics(ytr, yte, risk, mdl, B_))
            if ci:
                rs = np.random.default_rng(SEED)
                r["harrell_c_lo"], r["harrell_c_hi"] = boot_ci(lambda i: concordance_index_censored(yte["e"][i], yte["t"][i], risk[i])[0], len(risk), rs)
            rows.append(r)
    ltr, lte = label3(ttr, etr), label3(tte, ete)
    mtr, mte = ltr >= 0, lte >= 0
    if mte.sum() > 20 and len(np.unique(lte[mte])) == 2:
        for name, mk in bin_models().items():
            mdl = mk().fit(A_[mtr], ltr[mtr]); p = mdl.predict_proba(B_[mte])[:, 1]; yy = lte[mte]
            r = dict(design=design, test=cohort_te, pop=pop, tier=tier, task="conv3y", model=name, n_train=int(mtr.sum()), n_test=int(mte.sum()),
                     events_test=int(yy.sum()), **bin_metrics(yy, p))
            if ci:
                rs = np.random.default_rng(SEED)
                r["auroc_lo"], r["auroc_hi"] = boot_ci(lambda i: roc_auc_score(yy[i], p[i]), len(yy), rs)
            rows.append(r)


rows = []
POPS = {"ALL": lambda b: np.ones(len(b), bool), "MCI": lambda b: (b.BL_DX == 2).to_numpy()}
# (A) ADNI cross-validation
log("\n=== A. ADNI repeated 5-fold CV ===")
reps = 1 if QUICK else 3
for pop, f in POPS.items():
    msk = f(ab); X = XA[msk].reset_index(drop=True); t = ab.T_YEARS[msk].to_numpy(); e = ab.EVENT[msk].to_numpy()
    for tier, feats in TIERS.items():
        fr = []
        for k, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=SEED).split(X, e)):
            fit_eval(X.iloc[tr], t[tr], e[tr], X.iloc[te], t[te], e[te], feats, "A_cv", "ADNI", pop, tier, fr)
        d = pd.DataFrame(fr)
        agg = d.groupby(["design", "test", "pop", "tier", "task", "model"]).agg(["mean", "std"])
        agg.columns = [f"{a}_{b}" if b == "std" else a for a, b in agg.columns]
        rows += agg.reset_index().to_dict("records")
        log(f"  CV {pop} {tier} done ({time.time() - T0:.0f}s)")
# (B) temporal
log("\n=== B. Temporal ADNI1+GO/2 -> ADNI3 ===")
for pop, f in POPS.items():
    msk = f(ab); tr = msk & ab.COHORT_PHASE.isin(["ADNI1", "ADNIGO2"]).to_numpy(); te = msk & (ab.COHORT_PHASE == "ADNI3").to_numpy()
    for tier, feats in TIERS.items():
        fit_eval(XA[tr], ab.T_YEARS[tr].to_numpy(), ab.EVENT[tr].to_numpy(), XA[te], ab.T_YEARS[te].to_numpy(), ab.EVENT[te].to_numpy(),
                 feats, "B_temporal", "ADNI3", pop, tier, rows, ci=True)
    log(f"  temporal {pop} done ({time.time() - T0:.0f}s)")
# (C) external
log("\n=== C. External ADNI -> NACC ===")
for pop, f in POPS.items():
    ma, mn = f(ab), f(nb)
    for tier in ["T0_demo_apoe", "T1_cognition", "T1_noCDRFAQ", "T2_mri", "T2_noCDRFAQ"]:
        for outcome in ["EVENT", "EVENT_AD"]:
            fit_eval(XA[ma], ab.T_YEARS[ma].to_numpy(), ab.EVENT[ma].to_numpy(), XN[mn], nb.T_YEARS[mn].to_numpy(), nb[outcome][mn].to_numpy(),
                     TIERS[tier], "C_external", "NACC" if outcome == "EVENT" else "NACC_ADdementia", pop, tier, rows, ci=True)
    log(f"  external {pop} done ({time.time() - T0:.0f}s)")

res = pd.DataFrame(rows); res.to_csv(OUT / "baseline_metrics.csv", index=False)
show = ["design", "test", "pop", "tier", "task", "model", "n_test", "events_test", "harrell_c", "harrell_c_lo", "harrell_c_hi", "uno_c",
        "auc_3y", "auc_5y", "ibs", "auroc", "auroc_lo", "auroc_hi", "auprc", "cal_slope"]
log("\n=== RESULTS ===")
for task in ["survival", "conv3y"]:
    d = res[res.task == task]
    log(d[[c for c in show if c in d and d[c].notna().any()]].round(3).to_string(index=False))
log(f"\nEXPERIMENT 89 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

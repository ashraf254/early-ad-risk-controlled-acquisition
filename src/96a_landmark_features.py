"""
Experiment 96a (revision V5): landmark cohort and raw feature matrices without look-ahead.

Fixes the predictor-timing issue of Exp 88/89. In those experiments, cognitive tests, MRI and fluid or PET
biomarkers were matched to the baseline visit within +-window days, so a measurement could be taken after the
date from which time to dementia was counted. Here the time origin of each participant is the landmark
    T0 = latest date among all measurements used as predictors for that participant
(cognitive tests, the MRI scan and every available biomarker). Every predictor is therefore available at T0;
participants diagnosed with dementia on or before T0, or with no visit after T0, are excluded and counted.

Sensitivity: a maximum gap WIN (days) between the clinical baseline visit and any other measurement
(default None = the windows of Exp 88/89: ADNI MRI 90, ADNI cognition 90, ADNI biomarkers 180, NACC MRI 365).
Run with WIN = 30, 90, 180 for the timing sensitivity analysis.

MRI is written RAW (volumes, thicknesses, intracranial volume); CN-referenced W-scores are fitted later on the
training split only (Exp 96b), so no test participant contributes to the harmonisation model.
ADAS-Cog 13 is no longer treated as a biomarker and is not used (it is a cognitive scale absent from NACC).
For NACC, death (NACCDIED with year and month of death) is kept for the competing-risk sensitivity analysis.

Writes data/processed/v5_adni_landmark[_winXX].csv and v5_nacc_landmark[_winXX].csv (participant-level, stay on
this computer) and an aggregate audit to results/exp96a_landmark/run_*/.

Fixed-landmark variant (argument fixlm180): time zero is the baseline visit + 180 days for every participant; only
measurements dated on or before that common landmark are used, matching a decision made at a pre-specified time.

Usage: python 96a_landmark_features.py [WIN | fixlm180]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import amy_common as A

warnings.filterwarnings("ignore")
T0_ = time.time()
ROOT = Path(__file__).resolve().parents[1]
ARG = sys.argv[1] if len(sys.argv) > 1 else ""
FIXLM = int(ARG[5:]) if ARG.startswith("fixlm") else None   # fixed landmark: time zero = baseline + FIXLM days for everyone
WIN = int(ARG) if ARG.isdigit() else None
TAG = f"_win{WIN}" if WIN else (f"_fixlm{FIXLM}" if FIXLM else "")
OUT = A.run_dir(ROOT, "exp96a_landmark" + TAG)
PROC, RAW = ROOT / "data/processed", ROOT / "data/raw"
RDA = RAW / "clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data"
NACC = ROOT / "data/external/nacc/raw"
W_COG, W_MRI, W_BIO, W_NMRI = (WIN, WIN, WIN, WIN) if WIN else (90, 90, 180, 365)
log = A.log
log(f"windows (days): ADNI cognition {W_COG}, ADNI MRI {W_MRI}, ADNI biomarkers {W_BIO}, NACC MRI {W_NMRI}")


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


def attach(base, t, date_cands, col, win, key="RID"):
    """value and date of the row nearest to BL_DATE within +-win days (rows with the value missing are skipped)"""
    val = pd.Series(np.nan, index=base.index); dt = pd.Series(pd.NaT, index=base.index)
    if t is None or col is None or col not in t:
        return val, dt
    dc = pick(t, date_cands)
    if dc is None:
        return val, dt
    t = t.copy()
    if "HAS_QC_ERROR" in t:
        t = t[~t.HAS_QC_ERROR.astype(str).str.strip().str.lower().isin(A.TRUE_SET)]
    t["D_"] = A.to_date(t[dc].astype("string")); t[col] = pd.to_numeric(t[col], errors="coerce")
    t = t.dropna(subset=["D_", col])
    m = base[[key, "BL_DATE"]].reset_index().merge(t[[key, "D_", col]], on=key)
    m["gap"] = (m.D_ - m.BL_DATE).dt.days.abs()
    m = m[m.gap <= win].sort_values(["index", "gap"]).groupby("index").head(1).set_index("index")
    return m[col].reindex(base.index), m["D_"].reindex(base.index)


def landmark(b, dates, dem_col="DEM_DATE", extra_event=None):
    """T0 = latest predictor date; drop participants converted by T0 or without follow-up after T0"""
    D = pd.concat(dates, axis=1)
    b = b.copy(); b["T0_DATE"] = D.max(axis=1)
    if FIXLM:
        b["T0_DATE"] = b.BL_DATE + pd.Timedelta(days=FIXLM)
    b["T0_LAG_DAYS"] = (b.T0_DATE - b.BL_DATE).dt.days
    b["PRED_AFTER_BL_DAYS_MAX"] = b.T0_LAG_DAYS
    conv_before = (b[dem_col].notna()) & (b[dem_col] <= b.T0_DATE)
    no_fu = b.LAST_DATE <= b.T0_DATE
    audit = dict(n_start=len(b), excluded_converted_by_T0=int(conv_before.sum()), excluded_no_followup_after_T0=int((no_fu & ~conv_before).sum()),
                 lag_days_median=float(b.T0_LAG_DAYS.median()), lag_days_p90=float(b.T0_LAG_DAYS.quantile(0.9)),
                 share_any_predictor_after_BL=float((b.T0_LAG_DAYS > 0).mean()))
    b = b[~conv_before & ~no_fu].copy()
    b["EVENT"] = (b[dem_col].notna() & (b[dem_col] > b.T0_DATE)).astype(int)
    end = np.where(b.EVENT == 1, b[dem_col], b.LAST_DATE)
    b["T_YEARS"] = (pd.to_datetime(end) - b.T0_DATE).dt.days / 365.25
    if extra_event:
        ev, col = extra_event
        b[ev] = (b[col].notna() & (b[col] > b.T0_DATE)).astype(int)
    audit["n_final"] = len(b); audit["events"] = int(b.EVENT.sum())
    return b.reset_index(drop=True), audit


# ====================================================================== ADNI
ab = pd.read_csv(PROC / "adni_progression_baseline.csv", parse_dates=["BL_DATE", "MRI_DATE", "DEM_DATE", "LAST_DATE"])
ab = ab[(ab.MRI_DATE - ab.BL_DATE).dt.days.abs() <= W_MRI].reset_index(drop=True)
log(f"ADNI baseline rows {len(ab)} (one per participant: {ab.RID.is_unique})")
F = pd.DataFrame(index=ab.index); DATES = {"bl": ab.BL_DATE, "mri": ab.MRI_DATE}
dm = rda("PTDEMOG")
g = lambda c: dm[["RID", c]].dropna().groupby("RID")[c].first() if (dm is not None and c in dm) else pd.Series(dtype=object)
yy = pd.to_numeric(g("PTDOBYY"), errors="coerce")
F["age"] = ab.BL_DATE.dt.year + (ab.BL_DATE.dt.month - 7) / 12 - ab.RID.map(yy)
sx = g("PTGENDER").astype(str).str.lower()
F["female"] = ab.RID.map(sx).map(lambda v: 1.0 if str(v).startswith(("f", "2")) else (0.0 if str(v).startswith(("m", "1")) else np.nan))
F["educ"] = ab.RID.map(pd.to_numeric(g("PTEDUCAT"), errors="coerce"))
ap = rda("APOERES")
gt = ap.dropna(subset=["GENOTYPE"]).groupby("RID").GENOTYPE.first().astype(str)
F["e4"] = ab.RID.map(gt.str.count("4")).astype(float)
for fn, col, new in [("MMSE.csv", "MMSCORE", "mmse"), ("CDR.csv", "CDRSB", "cdrsb")]:
    t = pd.read_csv(PROC / "clinical_exp27" / fn, low_memory=False); t["RID"] = pd.to_numeric(t.RID, errors="coerce")
    F[new], DATES[new] = attach(ab, t, ["VISDATE", "EXAMDATE", "USERDATE"], col, W_COG)
faq = rda("FAQ"); F["faq"], DATES["faq"] = attach(ab, faq, ["VISDATE", "EXAMDATE"], pick(faq, ["FAQTOTAL"], ["FAQ", "TOTAL"]), W_COG)
moca = rda("MOCA"); F["moca"], DATES["moca"] = attach(ab, moca, ["VISDATE", "EXAMDATE"], pick(moca, ["MOCA", "MOCATOTAL", "MOCA_TOTAL"], ["MOCA", "TOT"]), W_COG)
nbat = rda("NEUROBAT")
for k, cands in {"lm_imm": ["LIMMTOTAL"], "lm_del": ["LDELTOTAL"], "trailsb": ["TRABSCOR"], "animals": ["CATANIMSC"]}.items():
    F[k], DATES[k] = attach(ab, nbat, ["VISDATE", "EXAMDATE"], pick(nbat, cands), W_COG)
F.loc[(F.trailsb < 0) | (F.trailsb > 300), "trailsb"] = np.nan
F["mci"] = (ab.BL_DX == 2).astype(float)

fs = rda("ADSP_PHC_T1_FS"); fs["D_"] = A.to_date(fs.PHC_SCANDATE.astype("string"))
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
cols_a = [m[1] for m in MRIMAP if m[1] in fs] + ["EstimatedTotalIntraCranialVol", "PHC_Age_T1"]
m = ab[["RID", "MRI_DATE"]].reset_index().merge(fs[["RID", "D_"] + cols_a], on="RID")
m["gap"] = (m.D_ - m.MRI_DATE).dt.days.abs()
m = m[m.gap <= 30].sort_values(["index", "gap"]).groupby("index").head(1).set_index("index").reindex(ab.index)
# V10 (code audit): the MRI measures are available only from the date of the FreeSurfer-processed scan actually used,
# which may differ from MRI_DATE by up to 30 days. The MRI predictor date is therefore the later of the two.
fs_date = m["D_"]
shift = (fs_date - ab.MRI_DATE).dt.days
DATES["mri"] = pd.concat([ab.MRI_DATE, fs_date], axis=1).max(axis=1)
MRI_SHIFT = dict(cohort="ADNI", measure="mri_freesurfer_minus_mri_date", n=int(shift.notna().sum()),
                 share_after_bl=float((shift > 0).mean()), median_days=float(shift[shift > 0].median()) if (shift > 0).any() else 0.0,
                 max_days=float(shift.max()) if shift.notna().any() else 0.0)
log(f"FreeSurfer scan later than MRI_DATE for {int((shift > 0).sum())} of {int(shift.notna().sum())} matched participants "
    f"(max {MRI_SHIFT['max_days']:.0f} days); MRI predictor date set to the later date")
for k, a, _, _ in MRIMAP:
    F["mri_" + k] = pd.to_numeric(m[a], errors="coerce") if a in m else np.nan
F["mri_icv"] = pd.to_numeric(m["EstimatedTotalIntraCranialVol"], errors="coerce")
F["age"] = F["age"].where(F["age"].between(40, 110)).fillna(pd.to_numeric(m["PHC_Age_T1"], errors="coerce"))

am = rda("ADSP_PHC_PET_Amyloid_Simple"); c = pick(am, ["PHC_CENTILOIDS", "CENTILOIDS"], ["CENTILOID"])
F["centiloid"], DATES["centiloid"] = attach(ab, am, ["PHC_SCANDATE", "SCANDATE"], c, W_BIO)
csf = rda("UPENNBIOMK_ROCHE_ELECSYS")
if csf is not None:
    for v in ["PTAU", "ABETA42"]:
        csf[v] = pd.to_numeric(csf[v].astype(str).str.replace("<", "").str.replace(">", ""), errors="coerce")
    csf["ptau_ab42"] = csf.PTAU / csf.ABETA42
F["csf_ptau_ab42"], DATES["csf"] = attach(ab, csf, ["EXAMDATE", "DRAWDATE"], "ptau_ab42", W_BIO)
pl = rda("UPENN_PLASMA_FUJIREBIO_QUANTERIX")
F["plasma_ptau217"], DATES["plasma"] = attach(ab, pl, ["EXAMDATE"], pick(pl, ["pT217_F"]), W_BIO)

aud = [MRI_SHIFT]
for name, ok in [("all", np.ones(len(ab), bool))]:
    lag = pd.concat(DATES, axis=1).sub(ab.BL_DATE, axis=0).apply(lambda s: s.dt.days)
    for k in lag:
        aud.append(dict(cohort="ADNI", measure=k, n=int(lag[k].notna().sum()), share_after_bl=float((lag[k] > 0).mean()),
                        median_days=float(lag[k].median()), max_days=float(lag[k].max())))
if FIXLM:                                                   # drop measurements after the common landmark
    lim = ab.BL_DATE + pd.Timedelta(days=FIXLM)
    FMAP = {"mmse": ["mmse"], "cdrsb": ["cdrsb"], "faq": ["faq"], "moca": ["moca"], "lm_imm": ["lm_imm"], "lm_del": ["lm_del"], "trailsb": ["trailsb"],
            "animals": ["animals"], "centiloid": ["centiloid"], "csf": ["csf_ptau_ab42"], "plasma": ["plasma_ptau217"]}
    for k, cols in FMAP.items():
        late = DATES[k].notna() & (DATES[k] > lim)
        for c in cols:
            F.loc[late, c] = np.nan
        DATES[k] = DATES[k].where(~late)
    keepm = DATES["mri"] <= lim                         # V10: actual date of the MRI measures used
    ab, F = ab[keepm].reset_index(drop=True), F[keepm].reset_index(drop=True)
    DATES = {k: v[keepm].reset_index(drop=True) for k, v in DATES.items()}
ab2, au = landmark(ab.join(F), list(DATES.values()))
au.update(cohort="ADNI"); log(f"ADNI landmark: {au}")
ab2["PHASE"] = ab2.COHORT_PHASE
keep = ["RID", "BL_DATE", "T0_DATE", "T0_LAG_DAYS", "BL_DX", "PHASE", "T_YEARS", "EVENT"] + list(F.columns)
ab2[keep].to_csv(PROC / f"v5_adni_landmark{TAG}.csv", index=False)

# ====================================================================== NACC
nb = pd.read_csv(PROC / "nacc_progression_baseline.csv", parse_dates=["BL_DATE", "MRI_DATE", "DEM_DATE", "ADDEM_DATE", "LAST_DATE"])
nb = nb[(nb.MRI_DATE - nb.BL_DATE).dt.days.abs() <= W_NMRI].reset_index(drop=True)
log(f"NACC baseline rows {len(nb)} (one per participant: {nb.NACCID.is_unique})")
uds_f = NACC / "investigator_ftldlbd_nacc75.csv"
hdr = pd.read_csv(uds_f, nrows=0).columns.tolist()
FAQI = ["BILLS", "TAXES", "SHOPPING", "GAMES", "STOVE", "MEALPREP", "EVENTS", "PAYATTN", "REMDATES", "TRAVEL"]
need = ["NACCID", "VISITDATE", "NACCAGE", "NACCSEX", "EDUC", "NACCNE4S", "NACCMMSE", "NACCMOCA", "CDRSUM", "LOGIMEM", "MEMUNITS",
        "TRAILB", "ANIMALS", "NACCDIED", "NACCYOD", "NACCMOD"] + FAQI
uds = pd.concat(pd.read_csv(uds_f, usecols=[c for c in need if c in hdr], chunksize=200000, low_memory=False), ignore_index=True)
log(f"  death columns present: {[c for c in ('NACCDIED', 'NACCYOD', 'NACCMOD') if c in hdr]}")
uds["BL_DATE"] = pd.to_datetime(uds.VISITDATE, errors="coerce")
u = nb[["NACCID", "BL_DATE"]].reset_index().merge(uds, on=["NACCID", "BL_DATE"], how="left").drop_duplicates("index").set_index("index").reindex(nb.index)


def clean(s, lo, hi):
    s = pd.to_numeric(s, errors="coerce"); return s.where((s >= lo) & (s <= hi))


G = pd.DataFrame(index=nb.index)
G["age"] = clean(u.NACCAGE, 18, 110); G["female"] = clean(u.NACCSEX, 1, 2) - 1; G["educ"] = clean(u.EDUC, 0, 36)
G["e4"] = clean(u.NACCNE4S, 0, 2); G["mmse"] = clean(u.NACCMMSE, 0, 30); G["moca"] = clean(u.NACCMOCA, 0, 30)
G["cdrsb"] = clean(u.CDRSUM, 0, 18); G["faq"] = np.nan
fq = pd.concat([clean(u[c], 0, 3) for c in FAQI if c in u], axis=1)
G["faq"] = (fq.mean(axis=1) * 10).where(fq.notna().sum(axis=1) >= 7)
G["lm_imm"] = clean(u.LOGIMEM, 0, 25); G["lm_del"] = clean(u.MEMUNITS, 0, 25)
G["trailsb"] = clean(u.TRAILB, 0, 300); G["animals"] = clean(u.ANIMALS, 0, 77); G["mci"] = (nb.BL_DX == 2).astype(float)
G = G[[c for c in F.columns if c in G.columns]]
mri = pd.read_csv(NACC / "investigator_mri_nacc75.csv", low_memory=False)
mri["MRI_DATE"] = pd.to_datetime(dict(year=mri.MRIYR, month=mri.MRIMO, day=mri.MRIDY), errors="coerce")
mm = nb[["NACCID", "MRI_DATE"]].reset_index().merge(mri, on=["NACCID", "MRI_DATE"], how="left").drop_duplicates("index").set_index("index").reindex(nb.index)


def nclean(s, big=False):
    s = pd.to_numeric(s, errors="coerce")
    bad = (s <= 0) | ((s - 88.8888).abs() < 0.01) | ((s - 8888.8888).abs() < 0.1) | ((s - 888.8888).abs() < 0.1)
    if not big:
        bad |= s >= 88.8
    return s.mask(bad)


for k, _, n, _ in MRIMAP:
    G["mri_" + k] = nclean(mm[n], big=(k == "brain")) if n in mm else np.nan
G["mri_icv"] = nclean(mm.get("NACCICV"), big=True)
for c in ["centiloid", "csf_ptau_ab42", "plasma_ptau217"]:
    G[c] = np.nan
if "NACCDIED" in u and "NACCYOD" in uds:
    dd = uds[uds.NACCDIED == 1].groupby("NACCID")[["NACCYOD", "NACCMOD"]].max()
    dd = dd[(dd.NACCYOD > 1900) & (dd.NACCYOD < 2100)]
    death = pd.to_datetime(dict(year=dd.NACCYOD, month=dd.NACCMOD.where(dd.NACCMOD.between(1, 12), 7), day=15), errors="coerce")
    nb["DEATH_DATE"] = nb.NACCID.map(death)
else:
    nb["DEATH_DATE"] = pd.NaT
lagn = (nb.MRI_DATE - nb.BL_DATE).dt.days
aud.append(dict(cohort="NACC", measure="mri", n=len(nb), share_after_bl=float((lagn > 0).mean()), median_days=float(lagn.median()), max_days=float(lagn.max())))
if FIXLM:
    keepn = nb.MRI_DATE <= nb.BL_DATE + pd.Timedelta(days=FIXLM)
    nb, G = nb[keepn].reset_index(drop=True), G[keepn].reset_index(drop=True)
nb2, au2 = landmark(nb.join(G), [nb.BL_DATE, nb.MRI_DATE], extra_event=("EVENT_AD", "ADDEM_DATE"))
au2.update(cohort="NACC"); log(f"NACC landmark: {au2}")
nb2["DEATH_BEFORE_DEM"] = (nb2.DEATH_DATE.notna() & (nb2.EVENT == 0) & (nb2.DEATH_DATE > nb2.T0_DATE)).astype(int)
nb2["T_DEATH_YEARS"] = (nb2.DEATH_DATE - nb2.T0_DATE).dt.days / 365.25
keep = ["NACCID", "BL_DATE", "T0_DATE", "T0_LAG_DAYS", "BL_DX", "T_YEARS", "EVENT", "EVENT_AD", "DEATH_BEFORE_DEM", "T_DEATH_YEARS"] + list(G.columns)
nb2[keep].to_csv(PROC / f"v5_nacc_landmark{TAG}.csv", index=False)

pd.DataFrame(aud).to_csv(OUT / "predictor_timing_audit.csv", index=False)
pd.DataFrame([au, au2]).to_csv(OUT / "landmark_audit.csv", index=False)
cnt = []
for name, d in [("ADNI", ab2), ("NACC", nb2)]:
    for grp, mk in [("all", np.ones(len(d), bool)), ("CN", d.BL_DX.eq(1)), ("MCI", d.BL_DX.eq(2))]:
        x = d[mk]; e3 = ((x.EVENT == 1) & (x.T_YEARS <= 3)); k3 = e3 | (x.T_YEARS >= 3)
        cnt.append(dict(cohort=name, group=grp, n=len(x), events=int(x.EVENT.sum()), median_fu=float(x.T_YEARS.median()),
                        n_eval_3y=int(k3.sum()), conv_3y=int(e3.sum())))
pd.DataFrame(cnt).to_csv(OUT / "cohort_counts.csv", index=False)
log("\n=== PREDICTOR TIMING (days after the clinical baseline) ===")
log(pd.DataFrame(aud).round(3).to_string(index=False))
log("\n=== LANDMARK COHORTS ===")
log(pd.DataFrame([au, au2]).round(3).to_string(index=False))
log(pd.DataFrame(cnt).round(3).to_string(index=False))
log(f"\nEXPERIMENT 96a COMPLETED in {time.time() - T0_:.0f} s; saved {OUT}")

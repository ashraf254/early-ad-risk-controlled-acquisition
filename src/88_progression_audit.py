"""
Experiment 88: data audit and cohort construction for the early-prediction study
(progression from cognitively normal or MCI to dementia, developed in ADNI, validated in NACC).

Builds, for each cohort, one baseline row per participant: the first CN or MCI visit with a FreeSurfer MRI
within the window, conversion to dementia (and, for NACC, to dementia with AD as primary etiology) with
time to event or censoring, and the availability of every modality at baseline. Prints counts of
converters at 2, 3 and 5 years among participants with enough follow-up, and writes the baseline tables
to data/processed (patient-level files stay on this computer).

Usage: python 88_progression_audit.py
"""
import time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp88_progression_audit")
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
RDA = RAW / "clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data"
NACC = ROOT / "data/external/nacc/raw"
MRI_WIN, BIO_WIN = 90, 180
HORIZ = [2, 3, 5]
log = A.log
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)


def rda(name):
    f = RDA / f"{name}.rda"
    if not f.exists():
        log(f"  [missing] {name}.rda"); return None
    try:
        import pyreadr
        return next(iter(pyreadr.read_r(str(f)).values()))
    except Exception as e:
        log(f"  [unreadable] {name}.rda: {type(e).__name__} {e}"); return None


def nearest(base, other, date_col, win, cols, key="RID", bdate="BL_DATE"):
    """for each baseline row, the other-table row of the same participant nearest in time within +-win days"""
    if other is None or not len(other):
        return pd.DataFrame(index=base.index)
    o = other[[key, date_col] + [c for c in cols if c in other]].dropna(subset=[date_col]).copy()
    m = base[[key, bdate]].reset_index().merge(o, on=key)
    m["gap"] = (m[date_col] - m[bdate]).dt.days.abs()
    m = m[m.gap <= win].sort_values(["index", "gap"]).groupby("index").head(1).set_index("index")
    return m.reindex(base.index)


def event_table(dx, key, date_col, base_col="DXN"):
    """first CN/MCI date per participant is chosen by the caller; here: first dementia date and last visit"""
    dem = dx[dx[base_col] == 3].groupby(key)[date_col].min().rename("DEM_DATE")
    last = dx.groupby(key)[date_col].max().rename("LAST_DATE")
    return pd.concat([dem, last], axis=1)


def summarize(b, name):
    rows = []
    for grp, m in [("all", np.ones(len(b), bool)), ("CN", b.BL_DX.eq(1)), ("MCI", b.BL_DX.eq(2))]:
        x = b[m]
        r = dict(cohort=name, group=grp, n=len(x), median_fu_years=float(np.nanmedian(x.T_YEARS)),
                 converters_any=int(x.EVENT.sum()))
        for h in HORIZ:
            ev = (x.EVENT == 1) & (x.T_YEARS <= h)
            known = ev | (x.T_YEARS >= h)          # converted by h, or followed at least h years without event
            r[f"n_eval_{h}y"] = int(known.sum()); r[f"conv_{h}y"] = int(ev.sum())
        for c in [c for c in b.columns if c.startswith("HAS_")]:
            r[c] = int(x[c].sum())
        rows.append(r)
    return rows


summary = []
# ====================================================================== ADNI
log("=== ADNI ===")
dxf = PROC / "clinical_exp27/DXSUM.csv"
dx = pd.read_csv(dxf, dtype=str, keep_default_na=False)
log(f"DXSUM columns: {list(dx.columns)[:25]}")
q = dx.get("HAS_QC_ERROR", pd.Series("", index=dx.index)).str.strip().str.lower()
dx = dx[~q.isin(A.TRUE_SET)].copy()
dx["RID"] = pd.to_numeric(dx.RID, errors="coerce"); dx["DATE"] = A.to_date(dx.EXAMDATE.replace("", np.nan))
dx["DXN"] = dx.DIAGNOSIS.str.strip().str.lower().map({"cn": 1, "1": 1, "mci": 2, "2": 2, "dementia": 3, "3": 3})
dx = dx.dropna(subset=["RID", "DATE", "DXN"])
log(f"ADNI diagnoses: {len(dx)} visits, {dx.RID.nunique()} participants; {dx.DXN.value_counts().to_dict()}")

fs = rda("ADSP_PHC_T1_FS")
fs["RID"] = pd.to_numeric(fs.RID, errors="coerce")
fs["DATE"] = A.to_date(fs.PHC_SCANDATE.astype("string"))
qc = [c for c in fs.columns if "QC" in c.upper() or "PASS" in c.upper()]
log(f"ADSP_PHC_T1_FS: {fs.shape}; QC-like columns: {qc[:10]}; phases {fs.ORIGPROT.astype(str).value_counts().to_dict()}")
for c in qc[:3]:
    log(f"  {c}: {fs[c].astype(str).value_counts().head(6).to_dict()}")
fs_feat = [c for c in fs.columns if pd.api.types.is_numeric_dtype(fs[c]) and c not in ("RID", "PHC_Visit", "PHC_Age_T1", "FieldSgth")]
log(f"  numeric MRI features: {len(fs_feat)}; e.g. {fs_feat[:12]}")
fs = fs.dropna(subset=["RID", "DATE"])
log(f"  scans {len(fs)}, participants {fs.RID.nunique()}")
pd.Series(list(fs.columns), name="col").to_csv(OUT / "adni_phc_fs_columns.csv", index=False)

# baseline = first CN/MCI visit with an FS7 MRI within MRI_WIN days
cand = dx[dx.DXN.isin([1, 2])][["RID", "DATE", "DXN"]].rename(columns={"DATE": "BL_DATE", "DXN": "BL_DX"})
m = cand.merge(fs[["RID", "DATE"]].rename(columns={"DATE": "MRI_DATE"}), on="RID")
m["gap"] = (m.MRI_DATE - m.BL_DATE).dt.days.abs()
m = m[m.gap <= MRI_WIN].sort_values(["RID", "BL_DATE", "gap"]).groupby("RID").head(1)
ev = event_table(dx, "RID", "DATE")
b = m.merge(ev, left_on="RID", right_index=True, how="left").reset_index(drop=True)
b["EVENT"] = (b.DEM_DATE > b.BL_DATE).astype(int)
end = np.where(b.EVENT == 1, b.DEM_DATE, b.LAST_DATE)
b["T_YEARS"] = (pd.to_datetime(end) - b.BL_DATE).dt.days / 365.25
b = b[b.T_YEARS > 0].reset_index(drop=True)            # need at least one follow-up visit
b["HAS_MRI"] = 1

amy = pd.read_csv(RAW / "pet/UCBERKELEY_AMY_6MM_26Oct2026.csv", low_memory=False)
amy["DATE"] = A.to_date(amy.SCANDATE.astype("string")) if "SCANDATE" in amy else pd.NaT
a = nearest(b, amy, "DATE", BIO_WIN, ["AMYLOID_STATUS", "CENTILOIDS", "TRACER"])
b["HAS_AMYPET"] = a.get("AMYLOID_STATUS", pd.Series(np.nan, index=b.index)).notna().astype(int)

c2n = pd.read_csv(RAW / "blood/C2N_PRECIVITYAD2_PLASMA_26Oct2026.csv", low_memory=False)
dcol = next((c for c in c2n.columns if "DATE" in c.upper() and "UPDATE" not in c.upper()), None)
if dcol:
    c2n["DATE"] = A.to_date(c2n[dcol].astype("string"))
    p = nearest(b, c2n, "DATE", BIO_WIN, ["pT217_npT217_C2N"])
    b["HAS_PLASMA_C2N"] = p.get("pT217_npT217_C2N", pd.Series(np.nan, index=b.index)).notna().astype(int)

for nm, dc, val in [("UPENN_PLASMA_FUJIREBIO_QUANTERIX", None, None), ("UPENNBIOMK_ROCHE_ELECSYS", None, None),
                    ("APOERES", None, None), ("FAQ", None, None), ("MOCA", None, None), ("ADSP_PHC_COGN", None, None),
                    ("ADSP_PHC_T1_FS", None, None), ("ADSP_PHC_PET_Amyloid_Simple", None, None), ("UCBERKELEY_TAU_6MM", None, None)]:
    t = rda(nm)
    if t is None or "RID" not in t:
        continue
    t["RID"] = pd.to_numeric(t.RID, errors="coerce")
    log(f"  {nm}: {t.shape}; columns {list(t.columns)[:14]}")
    if nm in ("APOERES",):
        b["HAS_APOE"] = b.RID.isin(t.RID).astype(int); continue
    dcol = next((c for c in ["EXAMDATE", "SCANDATE", "DRAWDATE", "VISDATE", "USERDATE", "DATE"] if c in t), None)
    if dcol is None:
        b[f"HAS_{nm}"] = b.RID.isin(t.RID).astype(int); continue
    t["D_"] = A.to_date(t[dcol].astype("string"))
    hit = nearest(b, t.assign(ANY_=1), "D_", BIO_WIN, ["ANY_"])
    b[f"HAS_{nm}"] = hit.get("ANY_", pd.Series(np.nan, index=b.index)).notna().astype(int)

b["COHORT_PHASE"] = pd.cut(b.BL_DATE, [pd.Timestamp("2000-01-01"), pd.Timestamp("2010-09-01"), pd.Timestamp("2016-09-01"),
                                       pd.Timestamp("2022-09-01"), pd.Timestamp("2035-01-01")],
                           labels=["ADNI1", "ADNIGO2", "ADNI3", "ADNI4"]).astype(str)
log(f"ADNI baseline cohort: {len(b)} participants; by phase {b.COHORT_PHASE.value_counts().to_dict()}")
summary += summarize(b, "ADNI")
for ph in ["ADNI1", "ADNIGO2", "ADNI3", "ADNI4"]:
    summary += summarize(b[b.COHORT_PHASE == ph], f"ADNI_{ph}")
b.to_csv(PROC / "adni_progression_baseline.csv", index=False)

# ====================================================================== NACC
log("\n=== NACC ===")
uds_f = NACC / "investigator_ftldlbd_nacc75.csv"
hdr = pd.read_csv(uds_f, nrows=0).columns.tolist()
log(f"UDS columns: {len(hdr)}")
want = ["NACCID", "NACCADC", "VISITYR", "VISITMO", "VISITDAY", "NACCVNUM", "NACCAVST", "NACCUDSD", "NACCALZD", "NACCALZP",
        "NACCETPR", "CDRSUM", "CDRGLOB", "NACCMMSE", "NACCMOCA", "NACCMOCB", "EDUC", "SEX", "NACCAGE", "NACCAPOE", "NACCNE4S",
        "RACE", "HISPANIC", "NACCFAQ", "NACCGDS", "NACCAMD", "AMYLPET", "AMYLCSF", "NACCLMI", "NACCLMD", "MEMUNITS", "LOGIMEM",
        "CRAFTDRE", "CRAFTVRS", "TRAILA", "TRAILB", "ANIMALS", "VEG", "DIGIB", "DIGIF", "BOSTON", "MINTTOTS", "UDSVERFU"]
use = [c for c in want if c in hdr]
log(f"  using {len(use)} columns; missing: {[c for c in want if c not in hdr]}")
pd.Series(hdr, name="col").to_csv(OUT / "nacc_uds_columns.csv", index=False)
pat = [c for c in hdr if any(k in c.upper() for k in ("YR", "DATE", "DAY", "DY", "MO", "SEX", "GEND", "FDYS"))]
log(f"  date/sex-like UDS columns: {pat[:80]}")
date_sets = [("VISITYR", "VISITMO", "VISITDAY"), ("NACCVISYR", "NACCVISMO", "NACCVISDY"), ("VISYR", "VISMO", "VISDAY")]
dset = next((ds for ds in date_sets if all(c in hdr for c in ds)), None)
extra = list(dset) if dset else [c for c in ("VISITDATE", "NACCFDYS", "NACCDAYS") if c in hdr]
extra += [c for c in ("NACCSEX", "SEX") if c in hdr]
use = list(dict.fromkeys(use + extra))
log(f"  date columns used: {extra}")
uds = pd.concat(pd.read_csv(uds_f, usecols=use, chunksize=200000, low_memory=False), ignore_index=True)
if dset:
    uds["DATE"] = pd.to_datetime(dict(year=uds[dset[0]], month=uds[dset[1]], day=uds[dset[2]]), errors="coerce")
elif "VISITDATE" in uds:
    uds["DATE"] = pd.to_datetime(uds.VISITDATE, errors="coerce")
else:
    raise SystemExit("No absolute visit date in the UDS file; see nacc_uds_columns.csv and the log above")
uds["DXN"] = uds.NACCUDSD.map({1: 1, 3: 2, 4: 3, 2: np.nan})
log(f"NACC UDS: {len(uds)} visits, {uds.NACCID.nunique()} participants; NACCUDSD {uds.NACCUDSD.value_counts().to_dict()}")

mri = pd.read_csv(NACC / "investigator_mri_nacc75.csv", low_memory=False)
mri["MRI_DATE"] = pd.to_datetime(dict(year=mri.MRIYR, month=mri.MRIMO, day=mri.MRIDY), errors="coerce")
vol_cols = [c for c in mri.columns if c not in ("NACCADC", "NACCID", "MRIMO", "MRIDY", "MRIYR") and pd.api.types.is_numeric_dtype(mri[c])]
mri_ok = mri[(mri.HIPPOVOL > 0) & (mri.HIPPOVOL < 20)] if "HIPPOVOL" in mri else mri
log(f"NACC MRI: {len(mri)} scans, {mri.NACCID.nunique()} participants; with plausible hippocampal volume {mri_ok.NACCID.nunique()}")
log(f"  HIPPOVOL summary: {mri.HIPPOVOL.describe().round(2).to_dict() if 'HIPPOVOL' in mri else 'n/a'}")
NWIN = 365
cand = uds[uds.DXN.isin([1, 2])][["NACCID", "DATE", "DXN"]].rename(columns={"DATE": "BL_DATE", "DXN": "BL_DX"})
m = cand.merge(mri_ok[["NACCID", "MRI_DATE"]], on="NACCID")
m["gap"] = (m.MRI_DATE - m.BL_DATE).dt.days.abs()
m = m[m.gap <= NWIN].sort_values(["NACCID", "BL_DATE", "gap"]).groupby("NACCID").head(1)
ev = event_table(uds.dropna(subset=["DATE"]), "NACCID", "DATE")
ad = uds[(uds.DXN == 3) & ((uds.get("NACCALZD", 0) == 1) | (uds.get("NACCETPR", 0) == 1))].groupby("NACCID").DATE.min().rename("ADDEM_DATE")
nb = m.merge(ev, left_on="NACCID", right_index=True, how="left").merge(ad, left_on="NACCID", right_index=True, how="left").reset_index(drop=True)
nb["EVENT"] = (nb.DEM_DATE > nb.BL_DATE).astype(int)
nb["EVENT_AD"] = (nb.ADDEM_DATE > nb.BL_DATE).astype(int)
end = np.where(nb.EVENT == 1, nb.DEM_DATE, nb.LAST_DATE)
nb["T_YEARS"] = (pd.to_datetime(end) - nb.BL_DATE).dt.days / 365.25
nb = nb[nb.T_YEARS > 0].reset_index(drop=True)
nb["HAS_MRI"] = 1
for c, nm in [("NACCAPOE", "HAS_APOE"), ("NACCMMSE", "HAS_MMSE"), ("NACCMOCA", "HAS_MOCA"), ("CDRSUM", "HAS_CDRSB"), ("AMYLPET", "HAS_AMYPET_FLAG")]:
    if c in uds:
        v = uds[["NACCID", "DATE", c]].copy(); v = v[(v[c] >= 0) & (v[c] < 88)]
        bl = nb[["NACCID", "BL_DATE"]].merge(v, left_on=["NACCID", "BL_DATE"], right_on=["NACCID", "DATE"], how="left")
        nb[nm] = bl[c].notna().astype(int).to_numpy()
log(f"NACC baseline cohort: {len(nb)} participants; AD-dementia converters {int(nb.EVENT_AD.sum())}")
summary += summarize(nb, "NACC")
nb.to_csv(PROC / "nacc_progression_baseline.csv", index=False)

# shared MRI vocabulary (names only; mapping is done in the modelling experiment)
pd.Series(fs_feat, name="adni_fs7_feature").to_csv(OUT / "adni_fs7_features.csv", index=False)
pd.Series(vol_cols, name="nacc_mri_feature").to_csv(OUT / "nacc_mri_features.csv", index=False)

s = pd.DataFrame(summary); s.to_csv(OUT / "cohort_audit.csv", index=False)
log("\n=== COHORT AUDIT (counts only) ===")
log(s.to_string(index=False))
log(f"\nEXPERIMENT 88 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

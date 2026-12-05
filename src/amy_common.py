"""
AMY-TRUST shared utilities for Experiments 81-84 (manuscript v7 revision).

Cohort loading is identical to Experiments 74C-v2 / 79 / 80 (n = 551 on the real data):
blood draw <= PET <= +90 days, first eligible blood draw per participant, complete
C2N amyloid and tau markers and APS2. Participants are returned in chronological
order of blood draw.

Nothing here writes patient-level data. Scripts that import this module write
aggregate tables only.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

TARGET = "AMYLOID_STATUS"
AMY = ["AB42_C2N", "AB40_C2N", "AB42_AB40_C2N"]
TAU = ["pT217_C2N", "npT217_C2N", "pT217_npT217_C2N"]
TRUE_SET = {"true", "t", "1", "1.0", "yes", "y", "has qc error"}
FALSE_SET = {"false", "f", "0", "0.0", "no", "n",
             "does not have qc error or qc error has been approved"}
SPLIT_QUANTILE = 0.65                      # temporal split fixed in Exp 74G (2025-02-10 on the real data)
APS2_MFR_CUT = 47.5                        # Meyer et al. 2024, optimal (Youden) APS2 cut point
APS2_MFR_ZONE = (35.5, 57.5)               # Meyer et al. 2024 sensitivity analysis: intermediate 35.5 < APS2 < 57.5
TRIAGE = (0.90, 0.75)
CONFIRM = (0.90, 0.90)


def log(*a):
    print(*a, flush=True)


def to_date(x):
    return pd.to_datetime(x, errors="coerce", format="mixed")


def site_from_ptid(s):
    s = pd.Series(s).astype("string")
    return s.str.extract(r"^\s*(\d{3})_S_", expand=False)


# ------------------------------------------------------------------------ cohort
def load_cohort(root):
    root = Path(root)
    data = root / "data/processed/adni_bloodpet_cohort_90d_nomri.csv"
    d = pd.read_csv(data, low_memory=False)
    flow = [("blood records with amyloid PET 0-90 days after (cohort file)", len(d), d.RID.nunique())]
    for c in AMY + TAU + ["RID", TARGET, "APS2_C2N", "CENTILOIDS"]:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in AMY + TAU:
        d[c] = d[c].where(np.isfinite(d[c]) & d[c].gt(0))
    d["APS2_C2N"] = d["APS2_C2N"].where(d["APS2_C2N"].between(0, 100))
    for c in ["BLOOD_DATE", "PET_DATE"]:
        d[c] = to_date(d[c])
    d["gap"] = (d.PET_DATE - d.BLOOD_DATE).dt.days
    d = d[d.RID.notna() & d.RID.gt(0) & d[TARGET].isin([0, 1]) & d.gap.between(0, 90)
          & d[AMY].notna().all(axis=1)].copy()
    flow.append(("valid RID, PET status, 0-90 d interval, amyloid markers", len(d), d.RID.nunique()))
    d = d[~d.groupby(["RID", "PET_DATE"])[TARGET].transform("nunique").gt(1)]
    d = d.sort_values(["RID", "BLOOD_DATE", "PET_DATE"])
    first = d.groupby("RID").head(1)
    flow.append(("first eligible blood draw per participant", len(first), first.RID.nunique()))
    same = d.merge(first[["RID", "BLOOD_DATE", "PET_DATE"]], on=["RID", "BLOOD_DATE", "PET_DATE"])
    amb = same.groupby("RID")[AMY + TAU + ["APS2_C2N"]].nunique(dropna=False)
    d = first[~first.RID.isin(amb.index[amb.gt(1).any(axis=1)])]
    flow.append(("no conflicting duplicate measurements", len(d), d.RID.nunique()))
    d = d[d[TAU].notna().all(axis=1) & d.APS2_C2N.notna()]
    flow.append(("complete tau markers and APS2 (analysis cohort)", len(d), d.RID.nunique()))
    d = d.sort_values(["BLOOD_DATE", "RID"]).reset_index(drop=True)
    d["RID"] = d.RID.astype(int)
    d.attrs["flow"] = flow
    split_date = d.BLOOD_DATE.quantile(SPLIT_QUANTILE)
    d["later"] = d.BLOOD_DATE.gt(split_date).astype(int)
    d.attrs["split_date"] = split_date
    _add_stage(root, d)
    _add_demographics(root, d)
    return d


def _stage_map(root, d, policy):
    f = root / "data/processed/clinical_exp27/DXSUM.csv"
    if not f.exists():
        return pd.Series("unknown", index=d.index)
    c = pd.read_csv(f, dtype=str, keep_default_na=False)
    if "PTID" in c and "PTID" not in d:
        pass
    q = c.get("HAS_QC_ERROR", pd.Series("", index=c.index)).str.strip().str.lower()
    ok = q.isin(FALSE_SET) if policy == "strict" else ~q.isin(TRUE_SET)
    c = c[ok].copy()
    c["RID"] = pd.to_numeric(c.RID, errors="coerce")
    c["DT"] = to_date(c.EXAMDATE.replace("", np.nan))
    c["V"] = c.DIAGNOSIS.str.strip().str.lower()
    c = c[c.V.isin(["cn", "mci", "dementia"]) & c.DT.notna()]
    c = c.merge(d[["RID", "BLOOD_DATE", "PET_DATE"]], on="RID")
    c["rel"] = (c.DT - c.BLOOD_DATE).dt.days
    c = c[c.rel.between(-180, 30) & (c.DT <= c.PET_DATE)].copy()
    c["a"] = c.rel.abs()
    c = c.sort_values(["RID", "a", "rel"])
    best = c.groupby("RID").head(1)
    s = c.merge(best[["RID", "DT"]], on=["RID", "DT"]).groupby("RID").V.nunique()
    best = best[~best.RID.isin(s.index[s.gt(1)])]
    return d.RID.map(best.set_index("RID").V).fillna("unknown")


def _add_stage(root, d):
    """strict-QC stage (as in the manuscript); relaxed-QC stage kept for sensitivity analysis"""
    d["stage"] = _stage_map(root, d, "strict").to_numpy()
    d["stage_relaxed"] = _stage_map(root, d, "no_explicit_fail").to_numpy()
    d["CI"] = d.stage.isin(["mci", "dementia"]).astype(int)
    d["CI_relaxed"] = d.stage_relaxed.isin(["mci", "dementia"]).astype(int)
    # site from PTID in DXSUM if the cohort lacks it
    if "PTID" in d:
        d["site"] = site_from_ptid(d.PTID)
    else:
        d["site"] = pd.NA
        f = root / "data/processed/clinical_exp27/DXSUM.csv"
        if f.exists():
            hdr = pd.read_csv(f, nrows=0).columns
            if "PTID" in hdr:
                c = pd.read_csv(f, usecols=["RID", "PTID"], dtype=str).dropna()
                c["RID"] = pd.to_numeric(c.RID, errors="coerce")
                c["site"] = site_from_ptid(c.PTID)
                m = c.dropna().drop_duplicates("RID").set_index("RID").site
                d["site"] = d.RID.map(m)
            elif "SITEID" in hdr:
                c = pd.read_csv(f, usecols=["RID", "SITEID"], dtype=str).dropna()
                c["RID"] = pd.to_numeric(c.RID, errors="coerce")
                d["site"] = d.RID.map(c.drop_duplicates("RID").set_index("RID").SITEID)


def _add_demographics(root, d):
    d["age"] = np.nan
    d["female"] = np.nan
    apo = d.get("APOE_C2N", pd.Series(pd.NA, index=d.index)).astype("string")
    d["apoe4"] = np.where(apo.isna() | apo.str.strip().eq(""), np.nan,
                          apo.str.count("4").fillna(0).gt(0).astype(float))
    demo = root / "data/raw/clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data/PTDEMOG.rda"
    if not demo.exists():
        return
    try:
        import pyreadr
        dm = next(iter(pyreadr.read_r(str(demo)).values()))
    except Exception as e:                      # pragma: no cover
        log("PTDEMOG not read:", type(e).__name__)
        return
    dm["RID"] = pd.to_numeric(dm["RID"], errors="coerce")
    dm = dm[dm.RID.isin(d.RID)]

    def first(col):
        if col not in dm:
            return pd.Series(dtype=object)
        s = dm[["RID", col]].dropna()
        s = s[s[col].astype("string").str.strip().ne("")]
        return s.groupby("RID")[col].first()

    dob = to_date(first("PTDOB").astype("string")) if "PTDOB" in dm else pd.Series(dtype="datetime64[ns]")
    yy = pd.to_numeric(first("PTDOBYY"), errors="coerce")
    dob_rid = d.RID.map(dob) if len(dob) else pd.Series(pd.NaT, index=d.index)
    yy_rid = d.RID.map(yy) if len(yy) else pd.Series(np.nan, index=d.index)
    dob_rid = dob_rid.fillna(to_date(yy_rid.dropna().astype(int).astype(str) + "-07-01").reindex(d.index))
    d["age"] = (d.BLOOD_DATE - dob_rid).dt.days / 365.25
    sex = first("PTGENDER").astype("string").str.lower()
    d["female"] = d.RID.map(sex).map(lambda v: 1.0 if str(v).startswith(("f", "2")) else
                                     (0.0 if str(v).startswith(("m", "1")) else np.nan))
    if d.site.isna().all():
        for col in ["PTID", "SITEID", "SITE"]:
            if col in dm:
                v = first(col).astype("string")
                d["site"] = d.RID.map(site_from_ptid(v) if col == "PTID" else v)
                break


# ------------------------------------------------------------------------ decision rules
def cp_lower(k, n, a=0.05):
    return float(beta_dist.ppf(a, k, n - k + 1)) if n and k else 0.0


def pair_table(s, yv, w=None, G=60):
    """counts below each candidate lo and at/above each candidate hi (weighted if w)"""
    s = np.asarray(s, float); yv = np.asarray(yv, int)
    w = np.ones(len(s)) if w is None else np.asarray(w, float)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, G)))
    cand = np.concatenate([[-np.inf], qs, [np.inf]])
    out = {}
    for lab in (0, 1):
        m = yv == lab
        o = np.argsort(s[m]); ss, ww = s[m][o], w[m][o]
        cw = np.concatenate([[0], np.cumsum(ww)])
        below = cw[np.searchsorted(ss, cand, "left")]
        out[lab] = (below, cw[-1] - below, cw[-1])
    return cand, out


def select_pair(s, yv, se_t, sp_t, rule="bounded", w=None, conf=0.95, G=60):
    """largest-coverage (lo, hi) whose retained sens/spec meet targets.
    rule: 'bounded' (one-sided Clopper-Pearson lower bound; weighted counts scaled to
    the effective sample size when w is given) or 'point'. Returns (lo, hi, feasible)."""
    cand, t = pair_table(s, yv, w, G)
    FN = t[1][0][:, None]; TP = t[1][1][None, :]
    TN = t[0][0][:, None]; FP = t[0][1][None, :]
    npos, nneg = TP + FN, TN + FP
    with np.errstate(all="ignore"):
        se = np.where(npos > 0, TP / npos, 0.0)
        sp = np.where(nneg > 0, TN / nneg, 0.0)
        if rule == "bounded":
            if w is None:
                ke, ne, kn, nn = TP, npos, TN, nneg
            else:
                w = np.asarray(w, float)
                ess = lambda m: (w[m].sum() ** 2 / (w[m] ** 2).sum()) if m.any() else 0.0
                f1 = ess(np.asarray(yv) == 1) / max(t[1][2], 1e-12)
                f0 = ess(np.asarray(yv) == 0) / max(t[0][2], 1e-12)
                ke, ne, kn, nn = TP * f1, npos * f1, TN * f0, nneg * f0
            a = 1 - conf
            lse = np.where((ke > 0) & (ne > 0), beta_dist.ppf(a, ke, np.maximum(ne - ke, 0) + 1), 0.0)
            lsp = np.where((kn > 0) & (nn > 0), beta_dist.ppf(a, kn, np.maximum(nn - kn, 0) + 1), 0.0)
        else:
            lse, lsp = se, sp
    valid = np.triu(np.ones((len(cand), len(cand)), bool)) & (npos > 0) & (nneg > 0)
    ok = valid & (lse >= se_t) & (lsp >= sp_t)
    if not ok.any():
        return -np.inf, np.inf, False
    tot = t[1][2] + t[0][2]
    cov = np.where(ok, (npos + nneg) / tot, -1.0)
    i, j = np.unravel_index(np.argmax(cov), cov.shape)
    return float(cand[i]), float(cand[j]), True


def single_cut(s, yv, mode):
    """single-threshold rules learned on training scores. Returns a cut c (positive if s >= c).
    youden; sens90 (highest cut with sens >= .90); spec90 (lowest cut with spec >= .90);
    guideline (cut with sens >= .90 and spec >= .75 maximizing Youden; falls back to sens90)."""
    s = np.asarray(s, float); yv = np.asarray(yv, int)
    cand = np.unique(s)
    pos, neg = np.sort(s[yv == 1]), np.sort(s[yv == 0])
    se = 1 - np.searchsorted(pos, cand, "left") / len(pos)
    sp = np.searchsorted(neg, cand, "left") / len(neg)
    if mode == "youden":
        return float(cand[np.argmax(se + sp)]), True
    if mode == "sens90":
        ok = se >= 0.90
        return float(cand[ok].max()), True
    if mode == "spec90":
        ok = sp >= 0.90
        return float(cand[ok].min()), True
    if mode == "guideline":
        ok = (se >= 0.90) & (sp >= 0.75)
        if ok.any():
            k = np.where(ok)[0][np.argmax((se + sp)[ok])]
            return float(cand[k]), True
        return float(cand[se >= 0.90].max()), False
    raise ValueError(mode)


def two_cutoff(s, yv, sens=0.95, spec=0.95):
    s = np.asarray(s, float); yv = np.asarray(yv, int)
    lo = np.quantile(s[yv == 1], 1 - sens)
    hi = np.quantile(s[yv == 0], spec)
    return float(min(lo, hi)), float(max(lo, hi))


def fmm_zone(s_train, transform=None, seed=0):
    """label-free two-component Gaussian mixture (as Exp 79): indeterminate where the posterior
    of the high component lies in [0.10, 0.90). Thresholds returned on the original scale."""
    from sklearn.mixture import GaussianMixture
    tf = transform or (lambda v: v)
    z = np.asarray(s_train, float)
    g = GaussianMixture(2, random_state=seed).fit(tf(z).reshape(-1, 1))
    hi_comp = int(np.argmax(g.means_.ravel()))
    grid = np.linspace(z.min(), z.max(), 4000)
    post = g.predict_proba(tf(grid).reshape(-1, 1))[:, hi_comp]
    lo = grid[np.argmax(post >= 0.10)]
    hi = grid[np.argmax(post >= 0.90)] if (post >= 0.90).any() else z.max() + 1
    return float(min(lo, hi)), float(max(lo, hi))


def decide(s, lo, hi):
    s = np.asarray(s, float)
    return np.where(s < lo, 0, np.where(s >= hi, 1, -1))


def six_cell(dec, yv):
    dec = np.asarray(dec); yv = np.asarray(yv, int)
    return dict(TP=int(((dec == 1) & (yv == 1)).sum()), FN=int(((dec == 0) & (yv == 1)).sum()),
                DP=int(((dec == -1) & (yv == 1)).sum()), TN=int(((dec == 0) & (yv == 0)).sum()),
                FP=int(((dec == 1) & (yv == 0)).sum()), DN=int(((dec == -1) & (yv == 0)).sum()))


def metrics(c, se_t=0.90, sp_t=0.75):
    npos = c["TP"] + c["FN"] + c["DP"]; nneg = c["TN"] + c["FP"] + c["DN"]; n = npos + nneg
    dp, dn = c["TP"] + c["FN"], c["TN"] + c["FP"]
    r = dict(n=n, npos=npos, coverage=(dp + dn) / n if n else np.nan,
             cov_pos=dp / npos if npos else np.nan, cov_neg=dn / nneg if nneg else np.nan,
             sens_ret=c["TP"] / dp if dp else np.nan, spec_ret=c["TN"] / dn if dn else np.nan,
             sens_path=1 - c["FN"] / npos if npos else np.nan, spec_path=1 - c["FP"] / nneg if nneg else np.nan,
             sens_blood=c["TP"] / npos if npos else np.nan, spec_blood=c["TN"] / nneg if nneg else np.nan,
             pet_per100=100 * (c["DP"] + c["DN"]) / n if n else np.nan,
             fn_per100=100 * c["FN"] / n if n else np.nan, fp_per100=100 * c["FP"] / n if n else np.nan)
    r["meets_ret"] = bool(dp and dn and r["sens_ret"] >= se_t and r["spec_ret"] >= sp_t)
    return r


def auroc(yv, s):
    from sklearn.metrics import roc_auc_score
    yv = np.asarray(yv); s = np.asarray(s, float)
    return float(roc_auc_score(yv, s)) if len(np.unique(yv)) == 2 else np.nan


def run_dir(root, name, tag=None):
    from datetime import datetime
    out = Path(root) / "results" / name / (datetime.now().strftime("run_%Y%m%d_%H%M%S") + (f"_{tag}" if tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    return out

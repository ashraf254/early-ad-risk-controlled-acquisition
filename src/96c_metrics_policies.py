"""
Experiment 96c (revision V5): model metrics and risk-controlled acquisition on frozen models (Exp 96b).

PART 1 - prediction (aggregate output only)
  Harrell C, Uno C, time-dependent AUC (2/3/5 y), integrated Brier score and IPCW Brier score at 3 y;
  3-year calibration: observed (Kaplan-Meier) vs expected, O/E ratio, calibration intercept and slope (logistic
  recalibration in participants evaluable at 3 y); paired bootstrap difference SurvFormer - stage-specific Cox;
  decision-curve analysis (net benefit at 3 y, Kaplan-Meier within predicted positives); NACC competing-risk
  sensitivity (Aalen-Johansen cumulative incidence of dementia with death as competing event).
PART 2 - acquisition policies (threshold tau on 3-year risk; decision D_k = 1[risk_k >= tau])
  Two-stage (cognition -> MRI): one margin; fixed-sequence Learn-then-Test from the most conservative margin is
  valid directly (data-independent order), with an exact binomial p-value.
  Three-stage (-> biomarker): JOINT calibration of the margin pair over the whole policy (loss = 1[final decision
  != full-information decision]) by Pareto testing (Laufer-Goldshtein et al., ICLR 2023): the calibration split
  is halved; the first half orders the Pareto-optimal (risk, cost) policies, the second half tests them in that
  order (fixed sequence, FWER <= delta). Also reported: a joint data-independent path (lambda1 = lambda2), the
  stage-wise split-sample procedure, and the V4 stage-wise procedure on shared data (reference only).
  Asymmetric control: additionally, the under-triage rate among full-information positives
  P(D_stop = 0 | D_full = 1) <= alpha_u (p-value = max of the two exact binomial p-values).
  Biomarker scenarios: any available (full-available-information reference), plasma p-tau217 only, amyloid PET
  only, CSF only, each among participants with that biomarker; per-test relative costs: cognition 0.1, MRI 1,
  plasma 0.3, CSF 1.5, amyloid PET 5 (assumed; ratios varied in sensitivity).
  Designs: F (calibrate on the calibration split, evaluate on the held-out test split of the same repeat; plus 200
  re-splits of the pooled held-out participants, which are exchangeable because the model is frozen);
  T (calibrate on ADNI1/GO2 calibration split, apply unchanged to ADNI3); E (NACC): transferred, feature-weighted
  (effective-sample-size approximation), local label-free calibration on 5-30% of NACC, and local risk
  recalibration (intercept, needs outcomes) + local calibration; exact binomial test of exceedance.
  Comparators: random acquisition at matched rates, fixed band 0.10, value-of-information (VoI) at 20% saving,
  at matched rate and wrapped in Learn-then-Test (VoI model fitted on one half of the calibration split only),
  full information, cognition only; risk-cost frontiers for margins and VoI.

V6 additions: train-ordered Pareto testing (candidate order from TRAINING-split predictions, all calibration data used
for testing), one-sided 95% Clopper-Pearson upper bounds for target-cohort disagreement, local intercept recalibration
on a sample independent of the margin calibration, AD-specific dementia in NACC, decision curves of the policy itself,
and 3-year calibration by risk quintile with Kaplan-Meier 95% intervals.

Usage: python 96c_metrics_policies.py [reps=200] [WIN tag or 0] [harm: strict | subset]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom, beta
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sksurv.util import Surv
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc, integrated_brier_score, brier_score
from sksurv.nonparametric import kaplan_meier_estimator
import amy_common as A

warnings.filterwarnings("ignore")
T0_ = time.time()
ROOT = Path(__file__).resolve().parents[1]
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
WIN = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] not in ("", "0") else ""
HARM = sys.argv[3] if len(sys.argv) > 3 else ""          # strict | subset: NACC harmonisation variants from Exp 96b
LTAG = (f"_win{WIN}" if WIN.isdigit() else f"_{WIN}") if WIN else ""
TAG = LTAG + ("_nostrat" if HARM == "nostrat" else (f"_harm_{HARM}" if HARM else ""))
OUT = A.run_dir(ROOT, "exp96c_metrics_policies" + TAG)
PROC = ROOT / "data/processed"
SEED, DELTA = 961, 0.10
TAUS, ALPHAS, AUS, TAU0 = [0.2, 0.3, 0.5], [0.02, 0.05, 0.10], [0.02, 0.05, 0.10], 0.3
G = np.round(np.arange(0, 0.601, 0.02), 3); NG = len(G)
COST = {"T1": 0.1, "T2": 1.0, "plasma": 0.3, "csf": 1.5, "pet": 5.0}
BIOSCEN = {"T3_any": None, "T3_plasma": "has_plasma", "T3_pet": "has_pet", "T3_csf": "has_csf"}
SG = np.round(np.arange(0.5, 5.01, 0.5), 2)
log = A.log
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
P = pd.read_csv(PROC / f"v5_predictions{TAG}.csv", low_memory=False)
P["id"] = P["id"].astype(str).str.replace(r"\.0$", "", regex=True)
log(f"predictions: {len(P)} rows; models {sorted(P.model.unique())}; reps {sorted(P.rep.unique())}; roles {sorted(P.role.unique())}")
if not WIN and not HARM:                                   # V10: the main analysis must not silently drop the ordering analyses
    miss = [r_ for r_ in ("train", "train_cf") if not ((P.design == "F") & (P.role == r_)).any()]
    if miss:
        raise SystemExit(f"ERROR: predictions lack design-F roles {miss}; run 96b in the main mode (R 1) first (scripts/run_v10.ps1)")


def W(design, rep, role, model, pop):
    d = P[(P.design == design) & (P.rep == rep) & (P.role == role) & (P.model == model)]
    if pop == "MCI":
        d = d[d.BL_DX == 2]
    w = d.pivot_table(index="id", columns="stage", values="risk3y")
    w.columns = [f"r_{c}" for c in w.columns]
    S = d[d.stage == "T2"].set_index("id")[[f"S_{g:g}" for g in SG]] if (d.stage == "T2").any() else None
    meta = d.drop_duplicates("id").set_index("id")[[c for c in ["T_YEARS", "EVENT", "EVENT_AD", "BL_DX", "has_plasma", "has_pet", "has_csf",
                                                                  "DEATH_BEFORE_DEM", "T_DEATH_YEARS"] if c in d]]
    for c in ["has_plasma", "has_pet", "has_csf"]:
        if c in meta:
            meta[c] = meta[c].astype(str).isin(["True", "1", "1.0"])
    return w.join(meta).reset_index(), S


def lab3(t, e):
    return np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1))


def km_at(t, e, h=3.0):
    if len(t) == 0:
        return np.nan
    x, s = kaplan_meier_estimator(e.astype(bool), t)
    i = np.searchsorted(x, h, side="right") - 1
    return 1.0 if i < 0 else float(s[i])


def aj_cif(t, e, td, h=3.0):
    """Aalen-Johansen cumulative incidence of dementia by h with death (td, observed when finite and before t_end) competing"""
    td = np.where(np.isfinite(td), td, np.inf)
    time_ = np.minimum(t, td); cause = np.where(e == 1, 1, np.where(td <= t, 2, 0))
    o = np.argsort(time_); time_, cause = time_[o], cause[o]
    S, cif, n = 1.0, 0.0, len(time_)
    for u in np.unique(time_[time_ <= h]):
        at = (time_ >= u).sum(); d1 = ((time_ == u) & (cause == 1)).sum(); d2 = ((time_ == u) & (cause == 2)).sum()
        cif += S * d1 / at; S *= 1 - (d1 + d2) / at
    return cif


# ================================================================ PART 1: prediction metrics
def pred_metrics(Wt, Wref, stage, S=None):
    yr = Surv.from_arrays(Wref.EVENT.astype(bool), Wref.T_YEARS); yt = Surv.from_arrays(Wt.EVENT.astype(bool), Wt.T_YEARS)
    r = Wt[f"r_{stage}"].to_numpy(); out = dict(harrell_c=concordance_index_censored(yt["event"], yt["time"], r)[0])
    hmax = min(5.0, Wt.T_YEARS.max() - 1e-3, Wref.T_YEARS.max() - 1e-3)
    try:
        out["uno_c"] = concordance_index_ipcw(yr, yt, r, tau=hmax)[0]
    except Exception:
        out["uno_c"] = np.nan
    for h in (2.0, 3.0, 5.0):
        try:
            out[f"auc_{int(h)}y"] = cumulative_dynamic_auc(yr, yt, r, [h])[0][0] if h < hmax else np.nan
        except Exception:
            out[f"auc_{int(h)}y"] = np.nan
    if S is not None:
        St = S.reindex(Wt.id).to_numpy(); g = SG[SG < hmax]
        try:
            out["ibs"] = integrated_brier_score(yr, yt, St[:, :len(g)], g)
            out["brier_3y_ipcw"] = brier_score(yr, yt, St[:, list(SG).index(3.0)][:, None], [3.0])[1][0]
        except Exception:
            out["ibs"] = out["brier_3y_ipcw"] = np.nan
    obs = 1 - km_at(Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy()); exp_ = float(r.mean())
    out.update(observed_3y_km=obs, expected_3y=exp_, oe_ratio=obs / exp_ if exp_ > 0 else np.nan)
    y = lab3(Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy()); m = y >= 0
    if m.sum() > 20 and len(np.unique(y[m])) == 2:
        lp = np.log(np.clip(r[m], 1e-6, 1 - 1e-6) / np.clip(1 - r[m], 1e-6, 1))
        sl = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y[m])
        off = sm_intercept(y[m], lp)
        out.update(auroc_3y=roc_auc_score(y[m], r[m]), cal_slope=sl.coef_[0][0], cal_intercept_large=off)
        # V10: IPCW version (participants censored before 3 y are represented through the weights, Kaplan-Meier of censoring)
        t_, e_ = Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy()
        x, sc = kaplan_meier_estimator(~e_.astype(bool), t_)
        Gc = lambda u: np.maximum(np.interp(u, x, sc, left=1.0), 1e-3)
        wt = np.where(y == 1, 1 / Gc(np.maximum(t_ - 1e-9, 0)), 1 / Gc(3.0))[m]
        slw = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y[m], sample_weight=wt)
        fw = lambda a_: np.average(1 / (1 + np.exp(-(a_ + lp))), weights=wt) - np.average(y[m], weights=wt)
        out.update(cal_slope_ipcw=slw.coef_[0][0], cal_intercept_large_ipcw=brentq(fw, -10, 10) if fw(-10) < 0 < fw(10) else np.nan)
    return out


def sm_intercept(y, lp):
    """calibration-in-the-large: intercept a with slope fixed at 1 (Newton on the logistic offset model)"""
    f = lambda a_: (1 / (1 + np.exp(-(a_ + lp)))).mean() - y.mean()
    return brentq(f, -10, 10) if f(-10) < 0 < f(10) else np.nan


def boot_ci(fun, n, B=300, seed=SEED):
    rs = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = rs.integers(0, n, n)
        try:
            v.append(fun(i))
        except Exception:
            pass
    return (np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)) if len(v) > 10 else (np.nan, np.nan)


def net_benefit(Wt, stage, pts, h=3.0):
    t, e = Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy(); n = len(t); r = Wt[f"r_{stage}"].to_numpy(); rows = []
    for pt in pts:
        pos = r >= pt; npos = pos.sum()
        if npos == 0:
            nb = 0.0
        else:
            ev = 1 - km_at(t[pos], e[pos], h); nb = (ev * npos - (1 - ev) * npos * pt / (1 - pt)) / n
        ev_all = 1 - km_at(t, e, h); nba = ev_all - (1 - ev_all) * pt / (1 - pt)
        rows.append(dict(threshold=pt, net_benefit=nb, treat_all=nba))
    return rows


MR = sorted(P[P.design == "F"].rep.unique())
models = sorted(P.model.unique())
rows, cmp_rows, dca_rows, cr_rows = [], [], [], []
log("\n=== PART 1: prediction metrics ===")
for pop in ["MCI", "ALL"]:
    for rep in MR:
        for model in models:
            Wc, _ = W("F", rep, "cal", model, pop); Wt, S = W("F", rep, "test", model, pop)
            for st in [c[2:] for c in Wt.columns if c.startswith("r_")]:
                sub = Wt[Wt[f"r_{st}"].notna()]
                if st.startswith("T3_") and BIOSCEN.get(st):
                    sub = sub[sub[BIOSCEN[st]].astype(bool)]
                rows.append(dict(design="F", role="test", pop=pop, rep=rep, model=model, stage=st, n=len(sub), events=int(sub.EVENT.sum()),
                                 **pred_metrics(sub, Wc, st, S if st == "T2" else None)))
            We, Se = W("E", rep, "nacc", model, pop)
            for st in [c[2:] for c in We.columns if c.startswith("r_")]:
                rows.append(dict(design="E", role="nacc", pop=pop, rep=rep, model=model, stage=st, n=len(We), events=int(We.EVENT.sum()),
                                 **pred_metrics(We, Wc, st, Se if st == "T2" else None)))
                if "EVENT_AD" in We:                     # AD-specific dementia (non-AD dementia censored)
                    Wad = We.assign(EVENT=We.EVENT_AD.astype(int))
                    rows.append(dict(design="E_AD", role="nacc", pop=pop, rep=rep, model=model, stage=st, n=len(Wad), events=int(Wad.EVENT.sum()),
                                     **pred_metrics(Wad, Wc, st, Se if st == "T2" else None)))
        # paired bootstrap SurvFormer - stage-specific Cox
        for role, design in [("test", "F"), ("nacc", "E")]:
            Wa, _ = W(design, rep, role, "survformer", pop); Wb, _ = W(design, rep, role, "cox_stage", pop)
            Wb = Wb.set_index("id").reindex(Wa.id).reset_index()
            for st in ["T1", "T2", "T1_noCDRFAQ", "T2_noCDRFAQ", "T1_cogonly", "T2_cogonly"]:
                if f"r_{st}" not in Wa:
                    continue
                t, e = Wa.T_YEARS.to_numpy(), Wa.EVENT.astype(bool).to_numpy(); ra, rb = Wa[f"r_{st}"].to_numpy(), Wb[f"r_{st}"].to_numpy()
                c = lambda i, r: concordance_index_censored(e[i], t[i], r[i])[0]
                d0 = c(np.arange(len(t)), ra) - c(np.arange(len(t)), rb)
                lo, hi = boot_ci(lambda i: c(i, ra) - c(i, rb), len(t), B=500)
                cmp_rows.append(dict(design=design, pop=pop, rep=rep, stage=st, c_survformer=c(np.arange(len(t)), ra), c_cox=c(np.arange(len(t)), rb),
                                     diff=d0, diff_lo=lo, diff_hi=hi))
    # decision curves (repeat 0) and competing risks
    for design, role in [("F", "test"), ("E", "nacc")]:
        for model in ["survformer", "cox_stage"]:
            Wt, _ = W(design, MR[0], role, model, pop)
            for st in ["T1", "T2"]:
                for r_ in net_benefit(Wt, st, np.round(np.arange(0.05, 0.61, 0.05), 2)):
                    dca_rows.append(dict(design=design, pop=pop, model=model, stage=st, **r_))
    We, _ = W("E", MR[0], "nacc", "survformer", pop)
    if "T_DEATH_YEARS" in We:
        td = We.T_DEATH_YEARS.to_numpy(float); td = np.where(We.DEATH_BEFORE_DEM.to_numpy() == 1, td, np.inf)
        for st in ["T1", "T2"]:
            cif = aj_cif(We.T_YEARS.to_numpy(), We.EVENT.to_numpy(), td); km = 1 - km_at(We.T_YEARS.to_numpy(), We.EVENT.to_numpy())
            cr_rows.append(dict(pop=pop, stage=st, deaths_before_dementia=int(We.DEATH_BEFORE_DEM.sum()), cif_3y_aalen_johansen=cif, one_minus_km_3y=km,
                                expected_3y=float(We[f"r_{st}"].mean()), oe_cif=cif / We[f"r_{st}"].mean()))
# temporal
for pop in ["MCI", "ALL"]:
    for model in [m for m in models if m in P[P.design == "T"].model.unique()]:
        Wc, _ = W("T", 0, "cal", model, pop); Wt, S = W("T", 0, "adni3", model, pop)
        for st in [c[2:] for c in Wt.columns if c.startswith("r_")]:
            sub = Wt[Wt[f"r_{st}"].notna()]
            if st.startswith("T3_") and BIOSCEN.get(st):
                sub = sub[sub[BIOSCEN[st]].astype(bool)]
            if len(sub) > 30 and sub.EVENT.sum() > 5:
                rows.append(dict(design="T", role="adni3", pop=pop, rep=0, model=model, stage=st, n=len(sub), events=int(sub.EVENT.sum()),
                                 **pred_metrics(sub, Wc, st, S if st == "T2" else None)))
M1 = pd.DataFrame(rows); M1.to_csv(OUT / "prediction_metrics_by_repeat.csv", index=False)
agg = M1.groupby(["design", "role", "pop", "model", "stage"]).agg(["mean", "std"]).drop(columns=["rep"], level=0)
agg.columns = [f"{a}" if b == "mean" else f"{a}_sd" for a, b in agg.columns]; agg = agg.reset_index()
agg.to_csv(OUT / "prediction_metrics.csv", index=False)
pd.DataFrame(cmp_rows).to_csv(OUT / "paired_survformer_vs_cox.csv", index=False)
pd.DataFrame(dca_rows).to_csv(OUT / "decision_curves.csv", index=False)
pd.DataFrame(cr_rows).to_csv(OUT / "competing_risk_nacc.csv", index=False)
show = ["design", "pop", "model", "stage", "n", "harrell_c", "harrell_c_sd", "uno_c", "auc_3y", "ibs", "brier_3y_ipcw", "observed_3y_km", "expected_3y",
        "oe_ratio", "cal_intercept_large", "cal_slope"]
log(agg[(agg.stage.isin(["T1", "T2", "T3_any", "T1_noCDRFAQ"]))][[c for c in show if c in agg]].round(3).to_string(index=False))
log("\nPaired difference SurvFormer - stage-specific Cox (Harrell C):")
log(pd.DataFrame(cmp_rows).groupby(["design", "pop", "stage"])[["diff", "diff_lo", "diff_hi"]].mean().round(3).to_string())
log(f"PART 1 done ({time.time() - T0_:.0f}s)")


# ================================================================ PART 2: policies
def kidx(a):
    return np.searchsorted(G, a, side="left") - 1          # margin G[j] stops iff a > G[j]  <=>  j <= k


STAGEC = None


class Pol:
    """loss/cost tables over the margin grid for a 2- or 3-stage policy on a sample"""
    def __init__(self, Wd, stages, tau, cost_last):
        self.n = len(Wd); self.K = len(stages); r = [Wd[f"r_{s}"].to_numpy() for s in stages]
        D = [x >= tau for x in r]; Df = D[-1]; self.r, self.D, self.Df = r, D, Df
        self.npos = int(Df.sum()); self.k = [kidx(np.abs(x - tau)) for x in r[:-1]]
        c1, c2 = (STAGEC[0], STAGEC[1]) if STAGEC else (COST["T1"], COST["T2"])     # STAGEC: costs of an alternative pathway (V11)
        self.c = [np.full(self.n, c1), np.full(self.n, c2)] + ([cost_last] if self.K == 3 else [])
        self.full_cost = float(np.mean(sum(self.c)))
        y = lab3(Wd.T_YEARS.to_numpy(), Wd.EVENT.to_numpy()); self.y = y

    def stop(self, j):
        """stage index at which each patient stops for margin indices j (tuple)"""
        s = np.full(self.n, self.K - 1); act = np.ones(self.n, bool)
        for k in range(self.K - 1):
            st = act & (j[k] <= self.k[k]); s[st] = k; act &= ~st
        return s

    def losses(self, j):
        s = self.stop(j); Dst = np.choose(s, self.D)
        dis = Dst != self.Df; under = (~Dst) & self.Df
        cost = sum(self.c[k] * (s >= k) for k in range(self.K))
        return s, dis, under, cost

    def grid(self):
        js = [(a,) for a in range(NG)] if self.K == 2 else [(a, b) for a in range(NG) for b in range(NG)]
        T = []
        for j in js:
            _, dis, under, cost = self.losses(j); T.append((dis.sum(), under.sum(), cost.mean()))
        T = np.array(T)
        return js, T[:, 0], T[:, 1], T[:, 2]


def pval(k, n, a):
    return binom.cdf(k, n, a) if n > 0 else 1.0


def fixed_seq(order_js, Ptest, alpha, au=None, w=None):
    """fixed-sequence testing on Ptest along order_js; returns last certified j (None if the first fails)"""
    chosen = None
    for j in order_js:
        _, dis, under, _ = Ptest.losses(j)
        if w is None:
            p = pval(dis.sum(), Ptest.n, alpha)
            if au is not None:
                p = max(p, pval(under.sum(), Ptest.npos, au))
        else:
            neff = w.sum() ** 2 / (w ** 2).sum(); p = pval(np.floor((w * dis).sum() / w.sum() * neff), int(np.floor(neff)), alpha)
        if p <= DELTA:
            chosen = j
        else:
            break
    return chosen


def conservative(K):
    return (NG - 1,) * (K - 1)


def train_front(Wtr, stages, tau, ctr, alpha, au=None):
    """candidate order from (training or cross-fitted training) predictions: estimate risk and cost of every margin vector,
    sort by (risk, cost) with lexsort (deterministic: ties keep grid order), keep only candidates with strictly lower cost
    than every candidate before them (Pareto frontier ordered from safest to cheapest)"""
    Po = Pol(Wtr, stages, tau, ctr); js, dis, under, cost = Po.grid(); risk = dis / Po.n
    if au is not None:
        risk = np.maximum(risk / alpha, (under / max(Po.npos, 1)) / au)
    o = np.lexsort((cost, risk)); best, front = np.inf, []
    for i in o:
        if cost[i] < best - 1e-12:
            front.append(js[i]); best = cost[i]
    return front


def calibrate(method, Wc, stages, tau, alpha, cost_last, rs, au=None, w=None, Wtr=None, ctr=None):
    K = len(stages)
    if method == "random_ordered_front":                # ablation: SAME candidates as train_ordered, fixed random order
        front = train_front(Wtr, stages, tau, ctr, alpha, au)
        perm = np.random.default_rng(12345).permutation(len(front))
        return fixed_seq([front[i] for i in perm], Pol(Wc, stages, tau, cost_last), alpha, au)
    if method == "random_ordered":                      # ablation: fixed random order of the whole grid (seed independent of data)
        K = len(stages); js = [(a,) for a in range(NG)] if K == 2 else [(a, b) for a in range(NG) for b in range(NG)]
        perm = np.random.default_rng(12345).permutation(len(js))
        return fixed_seq([js[i] for i in perm], Pol(Wc, stages, tau, cost_last), alpha, au)
    if method == "train_ordered_halftest":              # ablation: training-split order, but test on one half only
        idx = rs.permutation(len(Wc)); h = len(Wc) // 2
        Po = Pol(Wtr, stages, tau, ctr); js, dis, under, cost = Po.grid(); risk = dis / Po.n
        o = np.lexsort((cost, risk)); best, front = np.inf, []
        for i in o:
            if cost[i] < best - 1e-12:
                front.append(js[i]); best = cost[i]
        return fixed_seq(front, Pol(Wc.iloc[idx[h:]], stages, tau, cost_last[idx[h:]]), alpha, au)
    if method == "train_ordered":                       # order from training-split predictions; test on ALL calibration data
        return fixed_seq(train_front(Wtr, stages, tau, ctr, alpha, au), Pol(Wc, stages, tau, cost_last), alpha, au)
    if K == 2 or method == "joint_diagonal":
        order = [(j,) * (K - 1) for j in range(NG - 1, -1, -1)]
        if method == "old_sequential" or method == "split_sequential":
            order = [(j,) for j in range(NG - 1, -1, -1)]
        j = fixed_seq(order, Pol(Wc, stages, tau, cost_last), alpha, au, w)
        return j if j is not None else None
    if method in ("old_sequential", "split_sequential"):
        idx = rs.permutation(len(Wc)); h = len(Wc) // 2
        A_, B_ = (Wc, Wc) if method == "old_sequential" else (Wc.iloc[idx[:h]], Wc.iloc[idx[h:]])
        PA, PB = Pol(A_, stages, tau, cost_last if method == "old_sequential" else cost_last[idx[:h]]), \
            Pol(B_, stages, tau, cost_last if method == "old_sequential" else cost_last[idx[h:]])
        j1 = NG - 1
        for j in range(NG - 1, -1, -1):
            s = PA.stop((j, NG - 1)); L1 = (s == 0) & (PA.D[0] != PA.Df)
            if pval(L1.sum(), PA.n, alpha / 2) <= DELTA / 2:
                j1 = j
            else:
                break
        j2 = NG - 1
        for j in range(NG - 1, -1, -1):
            s = PB.stop((j1, j)); L2 = (s == 1) & (PB.D[1] != PB.Df)
            if pval(L2.sum(), PB.n, alpha / 2) <= DELTA / 2:
                j2 = j
            else:
                break
        return (j1, j2)
    # Pareto testing
    idx = rs.permutation(len(Wc)); h = len(Wc) // 2
    Po = Pol(Wc.iloc[idx[:h]], stages, tau, cost_last[idx[:h]]); Pt = Pol(Wc.iloc[idx[h:]], stages, tau, cost_last[idx[h:]])
    js, dis, under, cost = Po.grid(); risk = dis / Po.n
    if au is not None:
        risk = np.maximum(risk / alpha, (under / max(Po.npos, 1)) / au)
    o = np.lexsort((cost, risk)); best, front = np.inf, []
    for i in o:
        if cost[i] < best - 1e-12:
            front.append(js[i]); best = cost[i]
    return fixed_seq(front, Pt, alpha, au, w=None)


def evaluate(Wd, stages, tau, j, cost_last):
    Pp = Pol(Wd, stages, tau, cost_last)
    if j is None:                                       # nothing certified: acquire everything
        s = np.full(Pp.n, Pp.K - 1); dis = np.zeros(Pp.n, bool); under = dis; cost = sum(Pp.c)
    else:
        s, dis, under, cost = Pp.losses(j)
    r = np.choose(s, Pp.r); Dst = r >= tau; y = Pp.y; m = y >= 0
    k = int(dis.sum())
    out = dict(n=Pp.n, k_dis=k, ucb95=float(beta.ppf(0.95, k + 1, Pp.n - k)) if k < Pp.n else 1.0, npos=Pp.npos,
               disagree=dis.mean(), under_cond=under.sum() / max(Pp.npos, 1), rel_cost=cost.mean() / Pp.full_cost,
               **{f"acq_stage{k + 1}": float((s >= k).mean()) for k in range(1, Pp.K)},
               sens=(Dst[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~Dst[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
               auroc=roc_auc_score(y[m], r[m]) if len(np.unique(y[m])) == 2 else np.nan,
               auroc_full=roc_auc_score(y[m], Pp.r[-1][m]) if len(np.unique(y[m])) == 2 else np.nan,
               missed_per100=100 * (~Dst[m] & (y[m] == 1)).sum() / max(m.sum(), 1), margins=str(j))
    return out


def eval_acquire(Wd, stages, tau, acq):
    """two-stage policy given an explicit acquisition vector"""
    r1, r2 = Wd[f"r_{stages[0]}"].to_numpy(), Wd[f"r_{stages[1]}"].to_numpy(); r = np.where(acq, r2, r1)
    D, Df = r >= tau, r2 >= tau; y = lab3(Wd.T_YEARS.to_numpy(), Wd.EVENT.to_numpy()); m = y >= 0
    return dict(n=len(r), disagree=float((D != Df).mean()), under_cond=float(((~D) & Df).sum() / max(Df.sum(), 1)),
                rel_cost=(COST["T1"] + COST["T2"] * acq.mean()) / (COST["T1"] + COST["T2"]), acq_stage2=float(acq.mean()),
                sens=(D[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~D[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
                auroc=roc_auc_score(y[m], r[m]) if len(np.unique(y[m])) == 2 else np.nan, missed_per100=100 * (~D[m] & (y[m] == 1)).sum() / max(m.sum(), 1))


def cost_last_of(Wd, st):
    if st == "T3_any":
        return (COST["plasma"] * Wd.has_plasma.astype(float) + COST["pet"] * Wd.has_pet.astype(float) + COST["csf"] * Wd.has_csf.astype(float)).to_numpy()
    return np.full(len(Wd), COST[{"T3_plasma": "plasma", "T3_pet": "pet", "T3_csf": "csf"}[st]])


def subset_bio(Wd, st):
    if st == "T3_any":
        return Wd[Wd[["has_plasma", "has_pet", "has_csf"]].astype(bool).any(axis=1)].reset_index(drop=True)
    return Wd[Wd[BIOSCEN[st]].astype(bool)].reset_index(drop=True)


def voi_fit(Wd, tau):
    def f(X):
        r = np.clip(X.r_T1.to_numpy(), 1e-4, 1 - 1e-4); return np.c_[np.log(r / (1 - r)), np.abs(r - tau)]
    y = ((Wd.r_T1 >= tau) != (Wd.r_T2 >= tau)).astype(int).to_numpy()
    if y.sum() < 3:
        return lambda X: -np.abs(X.r_T1.to_numpy() - tau)
    m = LogisticRegression(max_iter=2000).fit(f(Wd), y); return lambda X: m.predict_proba(f(X))[:, 1]


pol_rows, frontier = [], []
log("\n=== PART 2: policies ===")
for pop in ["MCI", "ALL"]:
    for rep in MR:
        Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W("F", rep, "test", "survformer", pop)
        Wtr = W("F", rep, "train", "survformer", pop)[0] if ((P.design == "F") & (P.role == "train")).any() else None
        Wcf = W("F", rep, "train_cf", "survformer", pop)[0] if ((P.design == "F") & (P.role == "train_cf")).any() else None
        rs = np.random.default_rng(SEED + rep)
        for tau in TAUS:
            for alpha in ALPHAS:
                # -------- two-stage
                st2 = ["T1", "T2"]; cl = None
                for meth, au in [("LTT", None)] + [(f"LTT_asym_au{a:g}", a) for a in AUS]:
                    j = calibrate("joint_diagonal", Wc, st2, tau, alpha, cl, rs, au)
                    pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method=meth, **evaluate(Wt, st2, tau, j, cl)))
                jm = calibrate("joint_diagonal", Wc, st2, tau, alpha, cl, rs)
                acq_m = ~(np.abs(Wt.r_T1.to_numpy() - tau) > (G[jm[0]] if jm else -1))
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="random_matched",
                                     **eval_acquire(Wt, st2, tau, rs.random(len(Wt)) < acq_m.mean())))
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="band_0.10",
                                     **eval_acquire(Wt, st2, tau, np.abs(Wt.r_T1.to_numpy() - tau) <= 0.10)))
                h = len(Wc) // 2; idx = rs.permutation(len(Wc)); g = voi_fit(Wc.iloc[idx[:h]], tau); Wh = Wc.iloc[idx[h:]]
                sh, st_, sfit = g(Wh), g(Wt), g(Wc.iloc[idx[:h]])
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="VoI_20pct",
                                     **eval_acquire(Wt, st2, tau, st_ >= np.quantile(sh, 0.20))))
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="VoI_matched",
                                     **eval_acquire(Wt, st2, tau, st_ >= np.quantile(sh, 1 - acq_m.mean()) if acq_m.mean() > 0 else np.zeros(len(Wt), bool))))
                qchosen = 1.0                                       # LTT-VoI: thresholds fixed from the FITTING half; fixed sequence tested on the held half
                Df = (Wh.r_T2 >= tau).to_numpy(); D1 = (Wh.r_T1 >= tau).to_numpy()
                for q in np.round(np.arange(1.0, -0.001, -0.02), 2):
                    acq = sh >= (np.quantile(sfit, 1 - q) if q > 0 else np.inf)
                    if pval(((~acq) & (D1 != Df)).sum(), len(Wh), alpha) <= DELTA:
                        qchosen = q
                    else:
                        break
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="LTT_VoI",
                                     **eval_acquire(Wt, st2, tau, st_ >= (np.quantile(sfit, 1 - qchosen) if qchosen > 0 else np.inf))))
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="full_information",
                                     **eval_acquire(Wt, st2, tau, np.ones(len(Wt), bool))))
                pol_rows.append(dict(design="F", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="cognition_only",
                                     **eval_acquire(Wt, st2, tau, np.zeros(len(Wt), bool))))
                # -------- three-stage, per biomarker scenario
                for bst in BIOSCEN:
                    Wc3, Wt3 = subset_bio(Wc, bst), subset_bio(Wt, bst)
                    if len(Wc3) < 60 or len(Wt3) < 30:
                        continue
                    st3 = ["T1", "T2", bst]; c3c, c3t = cost_last_of(Wc3, bst), cost_last_of(Wt3, bst)
                    for meth, au in [("pareto", None), ("joint_diagonal", None), ("split_sequential", None), ("old_sequential", None)] + \
                                    [(f"pareto_asym_au{a:g}", a) for a in AUS]:
                        j = calibrate("pareto" if meth.startswith("pareto") else meth, Wc3, st3, tau, alpha, c3c, rs, au)
                        pol_rows.append(dict(design="F", pop=pop, rep=rep, stages=f"T1-T2-{bst}", tau=tau, alpha=alpha, method=meth, **evaluate(Wt3, st3, tau, j, c3t)))
                    if Wtr is not None:
                        Wr3 = subset_bio(Wtr, bst)
                        for meth, au in [("train_ordered", None), ("train_ordered_halftest", None), ("random_ordered", None)] + [(f"train_ordered_asym_au{a:g}", a) for a in AUS]:
                            j = calibrate("train_ordered" if meth.startswith("train_ordered_asym") else meth, Wc3, st3, tau, alpha, c3c, rs, au, Wtr=Wr3, ctr=cost_last_of(Wr3, bst))
                            pol_rows.append(dict(design="F", pop=pop, rep=rep, stages=f"T1-T2-{bst}", tau=tau, alpha=alpha, method=meth, **evaluate(Wt3, st3, tau, j, c3t)))
                        j = calibrate("random_ordered_front", Wc3, st3, tau, alpha, c3c, rs, Wtr=Wr3, ctr=cost_last_of(Wr3, bst))
                        pol_rows.append(dict(design="F", pop=pop, rep=rep, stages=f"T1-T2-{bst}", tau=tau, alpha=alpha, method="random_ordered_front", **evaluate(Wt3, st3, tau, j, c3t)))
                    if Wcf is not None:
                        Wf3 = subset_bio(Wcf, bst)
                        j = calibrate("train_ordered", Wc3, st3, tau, alpha, c3c, rs, Wtr=Wf3, ctr=cost_last_of(Wf3, bst))
                        pol_rows.append(dict(design="F", pop=pop, rep=rep, stages=f"T1-T2-{bst}", tau=tau, alpha=alpha, method="crossfit_ordered", **evaluate(Wt3, st3, tau, j, c3t)))
        # risk-cost frontiers (tau 0.3, uncalibrated sweeps on the test split)
        for jj in range(NG):
            frontier.append(dict(pop=pop, rep=rep, method="margin", param=G[jj], **eval_acquire(Wt, ["T1", "T2"], TAU0, ~(np.abs(Wt.r_T1.to_numpy() - TAU0) > G[jj]))))
        g = voi_fit(Wc, TAU0); sc, scc = g(Wt), g(Wc)
        for q in np.round(np.arange(0, 1.001, 0.025), 3):
            frontier.append(dict(pop=pop, rep=rep, method="VoI", param=q, **eval_acquire(Wt, ["T1", "T2"], TAU0, sc >= (np.quantile(scc, 1 - q) if q > 0 else np.inf))))
        log(f"  F {pop} repeat {rep} done ({time.time() - T0_:.0f}s)")

# -------- validity over re-splits of the pooled held-out participants (frozen model => exchangeable)
val_rows = []
for pop in ["MCI", "ALL"]:
    Wp = pd.concat([W("F", 0, "cal", "survformer", pop)[0], W("F", 0, "test", "survformer", pop)[0]]).reset_index(drop=True)
    for tau in TAUS:
        for alpha in ALPHAS:
            Wtr0 = W("F", 0, "train", "survformer", pop)[0] if ((P.design == "F") & (P.role == "train")).any() else None
            Wcf0 = W("F", 0, "train_cf", "survformer", pop)[0] if ((P.design == "F") & (P.role == "train_cf")).any() else None
            for stg, bst, meth in [("T1-T2", None, "joint_diagonal"), ("T1-T2-T3_any", "T3_any", "pareto")] + \
                                  ([("T1-T2-T3_any", "T3_any", "train_ordered")] if Wtr0 is not None else []) + \
                                  ([("T1-T2-T3_any", "T3_any", "crossfit_ordered")] if Wcf0 is not None else []):
                Wq = subset_bio(Wp, bst) if bst else Wp; stages = ["T1", "T2"] + ([bst] if bst else [])
                cq = cost_last_of(Wq, bst) if bst else None
                Wsrc = Wcf0 if meth == "crossfit_ordered" else Wtr0
                Wr = subset_bio(Wsrc, bst) if (bst and Wsrc is not None) else None
                meth_c = "train_ordered" if meth == "crossfit_ordered" else meth
                rs = np.random.default_rng(SEED); v = []
                for b in range(REPS):
                    idx = rs.permutation(len(Wq)); h = len(Wq) // 2
                    j = calibrate(meth_c, Wq.iloc[idx[:h]].reset_index(drop=True), stages, tau, alpha,
                                  cq[idx[:h]] if bst else None, rs, Wtr=Wr, ctr=cost_last_of(Wr, bst) if Wr is not None else None)
                    v.append(evaluate(Wq.iloc[idx[h:]].reset_index(drop=True), stages, tau, j, cq[idx[h:]] if bst else None)["disagree"])
                v = np.array(v); k = int((v > alpha).sum())
                val_rows.append(dict(pop=pop, stages=stg, method=meth, tau=tau, alpha=alpha, n_pool=len(Wq), splits=REPS, mean_test_disagree=v.mean(),
                                     test_half_exceed=k / REPS, cp_lo=beta.ppf(0.025, k, REPS - k + 1) if k else 0.0,
                                     cp_hi=beta.ppf(0.975, k + 1, REPS - k) if k < REPS else 1.0))
    log(f"  validity {pop} done ({time.time() - T0_:.0f}s)")

# -------- temporal: calibrate on ADNI1/GO2 calibration split, apply unchanged to ADNI3
for pop in (["MCI", "ALL"] if (P.design == "T").any() else []):
    Wc, _ = W("T", 0, "cal", "survformer", pop); Wt, _ = W("T", 0, "adni3", "survformer", pop); rs = np.random.default_rng(SEED)
    for tau in TAUS:
        for alpha in ALPHAS:
            j = calibrate("joint_diagonal", Wc, ["T1", "T2"], tau, alpha, None, rs)
            e = evaluate(Wt, ["T1", "T2"], tau, j, None); k = int(round(e["disagree"] * e["n"]))
            pol_rows.append(dict(design="T", pop=pop, rep=0, stages="T1-T2", tau=tau, alpha=alpha, method="LTT_transferred", exceed_p=1 - binom.cdf(k - 1, e["n"], alpha), **e))
            Wc3, Wt3 = subset_bio(Wc, "T3_any"), subset_bio(Wt, "T3_any")
            if len(Wc3) >= 60 and len(Wt3) >= 30:
                j = calibrate("pareto", Wc3, ["T1", "T2", "T3_any"], tau, alpha, cost_last_of(Wc3, "T3_any"), rs)
                pol_rows.append(dict(design="T", pop=pop, rep=0, stages="T1-T2-T3_any", tau=tau, alpha=alpha, method="pareto_transferred",
                                     **evaluate(Wt3, ["T1", "T2", "T3_any"], tau, j, cost_last_of(Wt3, "T3_any"))))

# -------- external NACC (two-stage)
FA = pd.read_csv(PROC / f"v5_adni_landmark{LTAG}.csv"); FN = pd.read_csv(PROC / f"v5_nacc_landmark{LTAG}.csv")
FA["id"] = pd.to_numeric(FA.RID, errors="coerce").astype("Int64").astype(str); FN["id"] = FN.NACCID.astype(str)
S1F = ["age", "female", "educ", "e4", "mmse", "moca", "cdrsb", "faq", "lm_imm", "lm_del", "trailsb", "animals", "mci"]


def s1(F_, ids):
    X = F_.drop_duplicates("id").set_index("id").reindex(pd.Index(ids).astype(str))[S1F]
    if X.isna().all(axis=1).mean() > 0.5:
        log(f"  WARNING: {X.isna().all(axis=1).mean():.0%} of ids not matched to stage-1 features")
    return np.c_[X.fillna(X.median()).fillna(0.0).to_numpy(), X.isna().to_numpy().astype(float)]


for pop in ["MCI", "ALL"]:
    for rep in MR:
        Wc, _ = W("F", rep, "cal", "survformer", pop); Wn, _ = W("E", rep, "nacc", "survformer", pop); rs = np.random.default_rng(SEED + rep)
        Z = np.r_[s1(FA, Wc.id), s1(FN, Wn.id)]; s = np.r_[np.zeros(len(Wc)), np.ones(len(Wn))]
        p = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5), Z, s, cv=5, method="predict_proba")[:, 1][:len(Wc)]
        w = np.clip(p / (1 - p) * len(Wc) / len(Wn), 0, None); w = np.minimum(w, np.quantile(w, 0.99))
        for tau in TAUS:
            for alpha in ALPHAS:
                for meth, ww in [("LTT_transferred", None), ("LTT_weighted", w)]:
                    j = calibrate("joint_diagonal", Wc, ["T1", "T2"], tau, alpha, None, rs, w=ww)
                    e = evaluate(Wn, ["T1", "T2"], tau, j, None); k = int(round(e["disagree"] * e["n"]))
                    pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method=meth,
                                         exceed_p=1 - binom.cdf(k - 1, e["n"], alpha), **e))
                    if meth == "LTT_transferred" and "EVENT_AD" in Wn:
                        Wad = Wn.assign(EVENT=Wn.EVENT_AD.astype(int))
                        pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="LTT_transferred_ADoutcome",
                                             **evaluate(Wad, ["T1", "T2"], tau, j, None)))
                        pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="full_information_ADoutcome",
                                             **eval_acquire(Wad, ["T1", "T2"], tau, np.ones(len(Wad), bool))))
                for frac in [0.05, 0.10, 0.20, 0.30]:
                    acc = []
                    for b in range(REPS // 4 if rep else REPS):
                        idx = rs.permutation(len(Wn)); kk = max(int(frac * len(Wn)), 10)
                        j = calibrate("joint_diagonal", Wn.iloc[idx[:kk]].reset_index(drop=True), ["T1", "T2"], tau, alpha, None, rs)
                        acc.append(evaluate(Wn.iloc[idx[kk:]].reset_index(drop=True), ["T1", "T2"], tau, j, None))
                    d = pd.DataFrame(acc)
                    pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method=f"local_{int(frac * 100)}pct",
                                         violation_rate=float((d.disagree > alpha).mean()), **d.mean(numeric_only=True).to_dict()))
                if rep == MR[0]:                      # local risk recalibration (intercept; needs outcomes) + local margins, 20% local sample
                    acc = []
                    for b in range(REPS):
                        idx = rs.permutation(len(Wn)); kk = int(0.2 * len(Wn)); h2 = kk // 2
                        Lr, L, T_ = Wn.iloc[idx[:h2]].copy(), Wn.iloc[idx[h2:kk]].copy(), Wn.iloc[idx[kk:]].copy()   # Lr: intercept (outcomes); L: margins (no labels)
                        obs = 1 - km_at(Lr.T_YEARS.to_numpy(), Lr.EVENT.to_numpy())
                        lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))
                        fa = lambda a_: (1 / (1 + np.exp(-(lg(Lr.r_T2.to_numpy()) + a_)))).mean() - obs
                        if not (np.isfinite(obs) and fa(-8) < 0 < fa(8)):
                            continue                                    # degenerate local sample: no intercept solution
                        a = brentq(fa, -8, 8)
                        for X_ in (L, T_):
                            for c in ["r_T1", "r_T2"]:
                                X_[c] = 1 / (1 + np.exp(-(lg(X_[c]) + a)))
                        j = calibrate("joint_diagonal", L.reset_index(drop=True), ["T1", "T2"], tau, alpha, None, rs)
                        acc.append(evaluate(T_.reset_index(drop=True), ["T1", "T2"], tau, j, None))
                    d = pd.DataFrame(acc)
                    if len(d):
                        pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="local_recalibrated_risk_20pct",
                                             violation_rate=float((d.disagree > alpha).mean()), local_splits_used=len(d), **d.mean(numeric_only=True).to_dict()))
                pol_rows.append(dict(design="E", pop=pop, rep=rep, stages="T1-T2", tau=tau, alpha=alpha, method="full_information",
                                     **eval_acquire(Wn, ["T1", "T2"], tau, np.ones(len(Wn), bool))))
        log(f"  E {pop} repeat {rep} done ({time.time() - T0_:.0f}s)")

# -------- ablation and classical + LTT: two- and three-stage cost at tau 0.3, alpha 0.05 (design F)
abl = []
for pop in ["MCI", "ALL"]:
    for model in models:
        for rep in MR:
            Wc, _ = W("F", rep, "cal", model, pop); Wt, _ = W("F", rep, "test", model, pop); rs = np.random.default_rng(SEED + rep)
            if "r_T2" not in Wc:
                continue
            j = calibrate("joint_diagonal", Wc, ["T1", "T2"], TAU0, 0.05, None, rs)
            abl.append(dict(pop=pop, model=model, rep=rep, stages="T1-T2", **evaluate(Wt, ["T1", "T2"], TAU0, j, None)))
            Wc3, Wt3 = subset_bio(Wc, "T3_any"), subset_bio(Wt, "T3_any")
            if "r_T3_any" in Wc3 and len(Wc3) >= 60:
                j = calibrate("pareto", Wc3, ["T1", "T2", "T3_any"], TAU0, 0.05, cost_last_of(Wc3, "T3_any"), rs)
                abl.append(dict(pop=pop, model=model, rep=rep, stages="T1-T2-T3_any", **evaluate(Wt3, ["T1", "T2", "T3_any"], TAU0, j, cost_last_of(Wt3, "T3_any"))))

# -------- decision curves of the policy itself, and calibration by risk quintile
def nb_ipcw(D, t, e, pt, h=3.0):
    """net benefit at h with inverse-probability-of-censoring weights (Kaplan-Meier of censoring)"""
    x, sc = kaplan_meier_estimator(~e.astype(bool), t)
    G = lambda u: np.maximum(np.interp(u, x, sc, left=1.0), 1e-3)
    case = (e == 1) & (t <= h); ctrl = t > h; n = len(t)
    tp = (D & case) / G(np.maximum(t - 1e-9, 0)); fp = (D & ctrl) / G(h)
    return (tp.sum() - fp.sum() * pt / (1 - pt)) / n


def cens_weights_cond(Wt, h=3.0):
    """conditional censoring survival G(u | x) from a Cox model of censoring on the stage-1/stage-2 risk logits
    (+ diagnosis in CN+MCI); returns G(t_i-) and G(h) per participant"""
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / np.clip(1 - v, 1e-6, 1))
    X = np.c_[lg(Wt.r_T1.to_numpy()), lg(Wt.r_T2.to_numpy())]
    if Wt.BL_DX.nunique() > 1:
        X = np.c_[X, (Wt.BL_DX == 2).to_numpy(float)]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    t, e = Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy()
    cm = CoxPHSurvivalAnalysis(alpha=1e-4).fit(X, Surv.from_arrays(e == 0, t))
    sf = cm.predict_survival_function(X)
    Gt = np.array([f(min(max(ti - 1e-9, f.x[0]), f.x[-1])) if ti - 1e-9 >= f.x[0] else 1.0 for f, ti in zip(sf, t)])
    Gh = np.array([f(min(h, f.x[-1])) for f in sf])
    return np.maximum(Gt, 1e-3), np.maximum(Gh, 1e-3)


def nb_ipcw_cond(D, t, e, pt, Gt, Gh, h=3.0):
    case = (e == 1) & (t <= h); ctrl = t > h
    return (((D & case) / Gt).sum() - ((D & ctrl) / Gh).sum() * pt / (1 - pt)) / len(t)


def nb_of(D, t, e, pt, n):
    npos = D.sum()
    if npos == 0:
        return 0.0
    ev = 1 - km_at(t[D], e[D]); return (ev * npos - (1 - ev) * npos * pt / (1 - pt)) / n


pdca, calq = [], []
for pop in ["MCI", "ALL"]:
    for design, role, reps in [("F", "test", MR), ("E", "nacc", MR)]:
        for rep in reps:
            Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W(design, rep, role, "survformer", pop); rs = np.random.default_rng(SEED + rep)
            t, e = Wt.T_YEARS.to_numpy(), Wt.EVENT.to_numpy(); n = len(Wt)
            try:
                Gt_c, Gh_c = cens_weights_cond(Wt)
            except Exception as ex:
                log(f"  conditional IPCW failed ({ex}); column left empty"); Gt_c = Gh_c = None
            for pt in np.round(np.arange(0.10, 0.51, 0.05), 2):
                j = calibrate("joint_diagonal", Wc, ["T1", "T2"], pt, 0.05, None, rs)
                Pp = Pol(Wt, ["T1", "T2"], pt, None)
                s_ = np.full(n, 1) if j is None else Pp.stop(j); Dp = np.choose(s_, Pp.D)
                for name, D in [("policy_alpha0.05", Dp), ("cognition_only", Pp.D[0]), ("full_information", Pp.D[1]), ("treat_all", np.ones(n, bool))]:
                    neg = ~D
                    fn100 = 100 * (neg.sum() * (1 - km_at(t[neg], e[neg])) / n) if neg.any() else 0.0
                    pdca.append(dict(design=design, pop=pop, rep=rep, threshold=pt, strategy=name, net_benefit=nb_of(D, t, e, pt, n), net_benefit_ipcw=nb_ipcw(D, t, e, pt),
                                     net_benefit_ipcw_cond=nb_ipcw_cond(D, t, e, pt, Gt_c, Gh_c) if Gt_c is not None else np.nan,
                                     mri_rate=float((s_ >= 1).mean()) if name.startswith("policy") else (1.0 if name == "full_information" else 0.0),
                                     expected_missed_converters_per100=fn100))
    for design, role, reps in [("F", "test", MR), ("T", "adni3", [0]), ("E", "nacc", [MR[0]])]:
        if not (P.design == design).any():
            continue
        Wt = pd.concat([W(design, r, role, "survformer", pop)[0] for r in reps])
        q = pd.qcut(Wt.r_T2.rank(method="first"), 5, labels=False)
        for g_ in range(5):
            x = Wt[q == g_]; tt, ss, ci = kaplan_meier_estimator(x.EVENT.astype(bool).to_numpy(), x.T_YEARS.to_numpy(), conf_type="log-log")
            i = np.searchsorted(tt, 3.0, side="right") - 1
            calq.append(dict(design=design, pop=pop, quintile=g_ + 1, n=len(x), predicted=float(x.r_T2.mean()),
                             observed=1 - (ss[i] if i >= 0 else 1.0), obs_lo=1 - (ci[1][i] if i >= 0 else 1.0), obs_hi=1 - (ci[0][i] if i >= 0 else 1.0)))
pd.DataFrame(pdca).groupby(["design", "pop", "threshold", "strategy"]).mean(numeric_only=True).drop(columns="rep").reset_index().to_csv(OUT / "policy_decision_curves.csv", index=False)
pd.DataFrame(calq).to_csv(OUT / "calibration_quintiles.csv", index=False)
log(f"  policy decision curves and calibration quintiles done ({time.time() - T0_:.0f}s)")


# ================================================================ V11 analyses (fourth review); each block uses its own random generator
HAS_TRAIN = ((P.design == "F") & (P.role == "train")).any()
if HAS_TRAIN:                                                # main analysis only (needs training-split predictions)
    v11 = {}
    # ---- (a) three-stage cost sensitivity: other price ratios reshape the candidate frontier
    CSCEN = {"base": {}, "PET 2.0": {"pet": 2.0}, "plasma 0.1": {"plasma": 0.1}, "MRI 2.0": {"T2": 2.0}, "CSF 0.5, PET 2.0": {"csf": 0.5, "pet": 2.0}}
    COST0 = dict(COST); rows_ = []
    for cname, upd in CSCEN.items():
        COST.clear(); COST.update(COST0); COST.update(upd)
        for pop in ["MCI", "ALL"]:
            for rep in MR:
                Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W("F", rep, "test", "survformer", pop)
                Wtr = W("F", rep, "train", "survformer", pop)[0]; Wcf = W("F", rep, "train_cf", "survformer", pop)[0] if ((P.design == "F") & (P.role == "train_cf")).any() else None
                rs = np.random.default_rng(SEED + 500 + rep)
                for bst in BIOSCEN:
                    Wc3, Wt3, Wr3 = subset_bio(Wc, bst), subset_bio(Wt, bst), subset_bio(Wtr, bst)
                    if len(Wc3) < 60 or len(Wt3) < 30:
                        continue
                    st3 = ["T1", "T2", bst]
                    for meth, Wo in [("train_ordered", Wr3), ("crossfit_ordered", subset_bio(Wcf, bst) if Wcf is not None else None), ("pareto", None), ("joint_diagonal", None)]:
                        if meth == "crossfit_ordered" and Wo is None:
                            continue
                        j = calibrate("train_ordered" if Wo is not None else meth, Wc3, st3, TAU0, 0.05, cost_last_of(Wc3, bst), rs, Wtr=Wo, ctr=cost_last_of(Wo, bst) if Wo is not None else None)
                        rows_.append(dict(cost_scenario=cname, pop=pop, rep=rep, stages=f"T1-T2-{bst}", method=meth, **evaluate(Wt3, st3, TAU0, j, cost_last_of(Wt3, bst))))
    COST.clear(); COST.update(COST0)
    v11["cost_sensitivity_3stage"] = pd.DataFrame(rows_)
    log(f"  V11 (a) three-stage cost sensitivity done ({time.time() - T0_:.0f}s)")

    # ---- (b) alternative pathway: cognition -> plasma p-tau217 -> MRI (participants with plasma)
    rows_ = []
    if (P.stage == "T2p").any():
        for pop in ["MCI", "ALL"]:
            for rep in MR:
                Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W("F", rep, "test", "survformer", pop); Wtr = W("F", rep, "train", "survformer", pop)[0]
                if "r_T2p" not in Wc or "r_T2p" not in Wtr:
                    continue
                rs = np.random.default_rng(SEED + 600 + rep)
                Wc3, Wt3, Wr3 = subset_bio(Wc, "T3_plasma"), subset_bio(Wt, "T3_plasma"), subset_bio(Wtr, "T3_plasma")
                if len(Wc3) < 60 or len(Wt3) < 30:
                    continue
                for path, st3, sc in [("cognition-MRI-plasma", ["T1", "T2", "T3_plasma"], None), ("cognition-plasma-MRI", ["T1", "T2p", "T3_plasma"], (COST["T1"], COST["plasma"], COST["T2"]))]:
                    STAGEC = sc
                    cl = lambda d: np.full(len(d), COST["T2"] if sc else COST["plasma"])
                    for meth in ["train_ordered", "pareto", "joint_diagonal"]:
                        j = calibrate(meth, Wc3, st3, TAU0, 0.05, cl(Wc3), rs, Wtr=Wr3, ctr=cl(Wr3))
                        e_ = evaluate(Wt3, st3, TAU0, j, cl(Wt3))
                        e_["abs_cost"] = e_["rel_cost"] * (COST["T1"] + COST["T2"] + COST["plasma"])
                        rows_.append(dict(pathway=path, pop=pop, rep=rep, method=meth, **e_))
                    STAGEC = None
    v11["plasma_first_pathway"] = pd.DataFrame(rows_)
    log(f"  V11 (b) plasma-first pathway done ({time.time() - T0_:.0f}s)")

    # ---- (c) train-ordered Pareto testing with other stage-wise risk models
    rows_ = []
    for model in ["survformer", "mlp", "cox_stage"]:
        if not ((P.design == "F") & (P.role == "train") & (P.model == model)).any():
            continue
        for pop in ["MCI", "ALL"]:
            for rep in MR:
                Wc, _ = W("F", rep, "cal", model, pop); Wt, _ = W("F", rep, "test", model, pop); Wtr = W("F", rep, "train", model, pop)[0]
                rs = np.random.default_rng(SEED + 700 + rep)
                for bst in BIOSCEN:
                    if f"r_{bst}" not in Wc or f"r_{bst}" not in Wtr:
                        continue
                    Wc3, Wt3, Wr3 = subset_bio(Wc, bst), subset_bio(Wt, bst), subset_bio(Wtr, bst)
                    if len(Wc3) < 60 or len(Wt3) < 30:
                        continue
                    st3 = ["T1", "T2", bst]
                    for meth in ["train_ordered", "random_ordered_front", "pareto", "joint_diagonal"]:
                        j = calibrate(meth, Wc3, st3, TAU0, 0.05, cost_last_of(Wc3, bst), rs, Wtr=Wr3, ctr=cost_last_of(Wr3, bst))
                        rows_.append(dict(model=model, pop=pop, rep=rep, stages=f"T1-T2-{bst}", method=meth, **evaluate(Wt3, st3, TAU0, j, cost_last_of(Wt3, bst))))
    v11["topt_by_model"] = pd.DataFrame(rows_)
    log(f"  V11 (c) train-ordered testing by model done ({time.time() - T0_:.0f}s)")

    # ---- (d) net-benefit differences with a participant-cluster bootstrap (participants recur across repeats)
    rows_ = []; B_ = 1000
    for design, role in [("F", "test"), ("E", "nacc")]:
        for pop in ["MCI", "ALL"]:
            for pt in [0.2, 0.3, 0.4]:
                per = []
                for rep in MR:
                    Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W(design, rep, role, "survformer", pop)
                    j = calibrate("joint_diagonal", Wc, ["T1", "T2"], pt, 0.05, None, np.random.default_rng(SEED + rep))
                    Pp = Pol(Wt, ["T1", "T2"], pt, None); s_ = np.full(Pp.n, 1) if j is None else Pp.stop(j)
                    per.append(dict(ids=Wt.id.astype(str).to_numpy(), t=Wt.T_YEARS.to_numpy(), e=Wt.EVENT.to_numpy(), Dp=np.choose(s_, Pp.D), Dc=Pp.D[0], Df=Pp.D[1]))
                uid = np.unique(np.concatenate([q["ids"] for q in per]))
                for q in per:
                    q["pos"] = pd.Series(np.arange(len(q["ids"])), index=q["ids"])     # each participant appears at most once per repeat

                def diffs(sample_ids):
                    out = []
                    for q in per:
                        idx_ = q["pos"].reindex(sample_ids).dropna().to_numpy().astype(int)
                        if len(idx_) == 0:
                            continue
                        nb = lambda D: nb_of(D[idx_], q["t"][idx_], q["e"][idx_], pt, len(idx_))
                        out.append((nb(q["Dp"]) - nb(q["Df"]), nb(q["Dp"]) - nb(q["Dc"]), nb(q["Dp"])))
                    return np.mean(out, axis=0)
                est = diffs(uid); rsb = np.random.default_rng(SEED + 800); bs = np.array([diffs(rsb.choice(uid, len(uid))) for _ in range(B_)])
                lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                rows_.append(dict(design=design, pop=pop, threshold=pt, nb_policy=est[2], diff_vs_full=est[0], lo_vs_full=lo[0], hi_vs_full=hi[0],
                                  diff_vs_cognition=est[1], lo_vs_cognition=lo[1], hi_vs_cognition=hi[1], n_participants=len(uid), boot=B_))
    v11["net_benefit_bootstrap"] = pd.DataFrame(rows_)
    # calibration by quintile with one row per participant (predictions averaged over the repeats in which the participant was tested)
    cq_ = []
    for pop in ["MCI", "ALL"]:
        Wt = pd.concat([W("F", r, "test", "survformer", pop)[0] for r in MR]).groupby("id").agg(r_T2=("r_T2", "mean"), T_YEARS=("T_YEARS", "first"), EVENT=("EVENT", "first")).reset_index()
        q = pd.qcut(Wt.r_T2.rank(method="first"), 5, labels=False)
        for g_ in range(5):
            x = Wt[q == g_]; tt, ss, ci = kaplan_meier_estimator(x.EVENT.astype(bool).to_numpy(), x.T_YEARS.to_numpy(), conf_type="log-log")
            i = np.searchsorted(tt, 3.0, side="right") - 1
            cq_.append(dict(design="F_unique", pop=pop, quintile=g_ + 1, n=len(x), predicted=float(x.r_T2.mean()),
                            observed=1 - (ss[i] if i >= 0 else 1.0), obs_lo=1 - (ci[1][i] if i >= 0 else 1.0), obs_hi=1 - (ci[0][i] if i >= 0 else 1.0)))
    v11["calibration_quintiles_unique"] = pd.DataFrame(cq_)
    log(f"  V11 (d) net-benefit bootstrap and unique-participant calibration done ({time.time() - T0_:.0f}s)")

    # ---- (e) NACC: effect of local risk recalibration on calibration, accuracy, utility and acquisition (tau 0.3, alpha 0.05)
    rows_ = []
    lg_ = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / np.clip(1 - x, 1e-6, 1))


    def cal_summary(d, tau):
        t, e = d.T_YEARS.to_numpy(), d.EVENT.to_numpy(); r = d.r_T2.to_numpy(); y = lab3(t, e); m = y >= 0
        x, sc = kaplan_meier_estimator(~e.astype(bool), t); Gc = lambda u: np.maximum(np.interp(u, x, sc, left=1.0), 1e-3)
        w = np.where(y == 1, 1 / Gc(np.maximum(t - 1e-9, 0)), np.where(y == 0, 1 / Gc(3.0), 0.0))
        lp = lg_(r[m]); sl = LogisticRegression(C=1e6, max_iter=2000).fit(lp[:, None], y[m], sample_weight=w[m])
        f_ = lambda a_: np.average(1 / (1 + np.exp(-(a_ + lp))), weights=w[m]) - np.average(y[m], weights=w[m])
        brier = float(np.sum(w * (np.where(y == 1, 1.0, 0.0) - r) ** 2 * (y >= 0)) / len(r))
        obs = 1 - km_at(t, e)
        return dict(cal_slope_ipcw=sl.coef_[0][0], cal_int_ipcw=brentq(f_, -10, 10) if f_(-10) < 0 < f_(10) else np.nan, brier3_ipcw=brier,
                    expected=float(r.mean()), observed=obs)


    for pop in ["MCI", "ALL"]:
        rep0 = MR[0]; Wc, _ = W("F", rep0, "cal", "survformer", pop); Wn, _ = W("E", rep0, "nacc", "survformer", pop)
        rs = np.random.default_rng(SEED + 900); acc = []
        for b in range(REPS):
            idx = rs.permutation(len(Wn)); kk = int(0.2 * len(Wn)); h2 = kk // 2
            Lr, L, T_ = Wn.iloc[idx[:h2]].copy(), Wn.iloc[idx[h2:kk]].copy(), Wn.iloc[idx[kk:]].copy()
            obs = 1 - km_at(Lr.T_YEARS.to_numpy(), Lr.EVENT.to_numpy())
            fa = lambda a_: (1 / (1 + np.exp(-(lg_(Lr.r_T2.to_numpy()) + a_)))).mean() - obs
            if not (np.isfinite(obs) and fa(-8) < 0 < fa(8)):
                continue
            a = brentq(fa, -8, 8); Tr, Lrc = T_.copy(), L.copy()
            for X_ in (Lrc, Tr):
                for c in ["r_T1", "r_T2"]:
                    X_[c] = 1 / (1 + np.exp(-(lg_(X_[c]) + a)))
            t, e = T_.T_YEARS.to_numpy(), T_.EVENT.to_numpy()
            for name, Lx, Tx, jj in [("transferred, original risk", None, T_, calibrate("joint_diagonal", Wc, ["T1", "T2"], TAU0, 0.05, None, rs)),
                                     ("local margins, original risk", L, T_, None), ("local margins, recalibrated risk", Lrc, Tr, None)]:
                if jj is None:
                    jj = calibrate("joint_diagonal", Lx.reset_index(drop=True), ["T1", "T2"], TAU0, 0.05, None, rs)
                Tx = Tx.reset_index(drop=True); ev = evaluate(Tx, ["T1", "T2"], TAU0, jj, None)
                Pp = Pol(Tx, ["T1", "T2"], TAU0, None); s_ = np.full(Pp.n, 1) if jj is None else Pp.stop(jj); D = np.choose(s_, Pp.D)
                acc.append(dict(variant=name, b=b, nb=nb_of(D, t, e, TAU0, len(t)), nb_full=nb_of(Pp.D[1], t, e, TAU0, len(t)), **cal_summary(Tx, TAU0),
                                **{k: ev[k] for k in ["disagree", "acq_stage2", "rel_cost", "sens", "spec", "auroc"]}))
        d = pd.DataFrame(acc)
        if len(d):
            g = d.groupby("variant").mean(numeric_only=True).drop(columns="b").reset_index(); g["pop"] = pop; g["samples"] = d.groupby("variant").size().to_numpy(); rows_.append(g)
    v11["nacc_local_recalibration_effect"] = pd.concat(rows_) if rows_ else pd.DataFrame()
    log(f"  V11 (e) local recalibration effect done ({time.time() - T0_:.0f}s)")

    # ---- (f) certification confidence: delta 0.05 versus 0.10 at the primary settings
    rows_ = []; D0 = DELTA
    for dl in [0.10, 0.05]:
        DELTA = dl
        for pop in ["MCI", "ALL"]:
            for rep in MR:
                Wc, _ = W("F", rep, "cal", "survformer", pop); Wt, _ = W("F", rep, "test", "survformer", pop); Wtr = W("F", rep, "train", "survformer", pop)[0]
                rs = np.random.default_rng(SEED + 1000 + rep)
                for a in [0.02, 0.05, 0.10]:
                    j = calibrate("joint_diagonal", Wc, ["T1", "T2"], TAU0, a, None, rs)
                    rows_.append(dict(delta=dl, pop=pop, rep=rep, alpha=a, stages="T1-T2", method="LTT", **evaluate(Wt, ["T1", "T2"], TAU0, j, None)))
                    Wc3, Wt3, Wr3 = subset_bio(Wc, "T3_any"), subset_bio(Wt, "T3_any"), subset_bio(Wtr, "T3_any")
                    j = calibrate("train_ordered", Wc3, ["T1", "T2", "T3_any"], TAU0, a, cost_last_of(Wc3, "T3_any"), rs, Wtr=Wr3, ctr=cost_last_of(Wr3, "T3_any"))
                    rows_.append(dict(delta=dl, pop=pop, rep=rep, alpha=a, stages="T1-T2-T3_any", method="train_ordered",
                                      **evaluate(Wt3, ["T1", "T2", "T3_any"], TAU0, j, cost_last_of(Wt3, "T3_any"))))
    DELTA = D0
    v11["delta_sensitivity"] = pd.DataFrame(rows_)
    for k, d in v11.items():
        d.to_csv(OUT / f"v11_{k}.csv", index=False)
    log(f"  V11 (f) delta sensitivity done; V11 outputs written ({time.time() - T0_:.0f}s)")
    for k in ["cost_sensitivity_3stage", "plasma_first_pathway", "topt_by_model", "delta_sensitivity"]:
        d = v11[k]
        if len(d):
            gcols = [c for c in ["cost_scenario", "pathway", "model", "delta", "pop", "alpha", "stages", "method"] if c in d]
            log(f"\n=== V11 {k} ===\n" + d.groupby(gcols)[["disagree", "rel_cost"]].mean().round(3).to_string())
    log("\n=== V11 net_benefit_bootstrap ===\n" + v11["net_benefit_bootstrap"].round(3).to_string(index=False))
    if len(v11["nacc_local_recalibration_effect"]):
        log("\n=== V11 nacc_local_recalibration_effect ===\n" + v11["nacc_local_recalibration_effect"].round(3).to_string(index=False))

R2 = pd.DataFrame(pol_rows); R2.to_csv(OUT / "policies_by_repeat.csv", index=False)
keys = ["design", "pop", "stages", "tau", "alpha", "method"]
num = [c for c in R2.columns if c not in keys + ["rep", "margins"] and pd.api.types.is_numeric_dtype(R2[c])]
g = R2.groupby(keys)[num]; S2 = g.mean().join(g.min().add_suffix("_min")).join(g.max().add_suffix("_max")).reset_index()
S2.to_csv(OUT / "policies.csv", index=False)
pd.DataFrame(val_rows).to_csv(OUT / "validity_resplits.csv", index=False)
pd.DataFrame(frontier).to_csv(OUT / "risk_cost_frontier.csv", index=False)
AB = pd.DataFrame(abl); AB.to_csv(OUT / "ablation_policy_by_repeat.csv", index=False)
AB.groupby(["pop", "stages", "model"])[["disagree", "rel_cost", "acq_stage2", "auroc", "auroc_full"]].agg(["mean", "std"]).to_csv(OUT / "ablation_policy.csv")
cols = ["design", "pop", "stages", "alpha", "method", "n", "disagree", "disagree_max", "under_cond", "acq_stage2", "acq_stage3", "rel_cost", "sens", "spec",
        "auroc", "auroc_full", "missed_per100", "violation_rate", "exceed_p"]
log("\n=== PRIMARY (tau 0.3) ===")
log(S2[S2.tau == TAU0][[c for c in cols if c in S2]].round(3).to_string(index=False))
log("\n=== VALIDITY OVER RE-SPLITS ===")
log(pd.DataFrame(val_rows).round(3).to_string(index=False))
log("\n=== ABLATION / CLASSICAL + LTT (tau 0.3, alpha 0.05) ===")
log(AB.groupby(["pop", "stages", "model"])[["disagree", "rel_cost", "auroc", "auroc_full"]].mean().round(3).to_string())
import hashlib, platform
pd.DataFrame([dict(script="96c", argv=" ".join(sys.argv[1:]), seed=SEED, delta=DELTA, reps=REPS, random_order_seed=12345,
                   predictions_sha256=hashlib.sha256((PROC / f"v5_predictions{TAG}.csv").read_bytes()).hexdigest(),
                   python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__)]).to_csv(OUT / "run_manifest.csv", index=False)
log(f"\nEXPERIMENT 96c COMPLETED in {time.time() - T0_:.0f} s; saved {OUT}")

"""
Experiment 93: head-to-head with value-of-information (VoI) acquisition (two-stage ML triage in the style of
the ML4H 2025 framework), and the same VoI score wrapped by Learn-then-Test.

Stage 1 = cognition (T1); stage 2 adds MRI (T2) (and, internally, T3 biomarkers after T2).
VoI score: a classifier trained on the calibration split predicts, from stage-1 information
(logit risk, ensemble spread, distance to TAU), whether acquiring the next test would change the decision
(D_next != D_current). Policies compared on identical splits:
  VoI_20pct      acquire for the highest VoI scores so that 20% of acquisitions are saved (ML4H-style operating point)
  VoI_matched    acquire at the same rate as our LTT margin policy
  LTT_margin     our policy (|risk - TAU| > lambda), alpha = 0.05, delta = 0.1
  LTT_VoI        Learn-then-Test applied to the VoI score threshold (the framework certifies any acquisition score)
Reported: disagreement with the full panel, violation frequency over repeated splits, acquisition rate, cost,
3-year sensitivity, specificity, AUROC and missed converters per 100. ADNI (repeated 50/50 splits) and NACC
(calibrated on ADNI out-of-fold predictions, applied to NACC).

Usage: python 93_voi_comparison.py [reps=200] [pred_file=exp90_stage_predictions_final.csv]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp93_voi_comparison")
PROC = ROOT / "data/processed"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PRED = sys.argv[2] if len(sys.argv) > 2 else "exp90_stage_predictions_final.csv"
SEED, DELTA, TAU, ALPHA = 93, 0.10, 0.3, 0.05
LGRID = np.round(np.arange(0.60, -0.001, -0.01), 3)
QGRID = np.round(np.arange(1.0, -0.001, -0.01), 3)       # share acquiring, from all to none
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
P = pd.read_csv(PROC / PRED); P["id"] = P["id"].astype(str).str.replace(r"\.0$", "", regex=True)
log(f"predictions: {PRED}; reps {REPS}")


def wide(design, test, pop):
    d = P[(P.design == design) & (P.test == test) & (P["pop"] == pop)]
    w = d.pivot_table(index="id", columns="stage", values=["risk3y", "member_sd3y"])
    w.columns = [f"{a}_{b.split('_')[0]}" for a, b in w.columns]
    return w.join(d.drop_duplicates("id").set_index("id")[["T_YEARS", "EVENT"]]).reset_index()


def lab3(t, e):
    return np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1))


def feats(W):
    r = np.clip(W.risk3y_T1.to_numpy(), 1e-4, 1 - 1e-4)
    return np.c_[np.log(r / (1 - r)), W.member_sd3y_T1, np.abs(r - TAU)]


def voi_model(W):
    y = ((W.risk3y_T1 >= TAU) != (W.risk3y_T2 >= TAU)).astype(int).to_numpy()
    if y.sum() < 3:
        return lambda Z: np.zeros(len(Z))
    m = LogisticRegression(max_iter=2000, C=1.0).fit(feats(W), y)
    return lambda Z: m.predict_proba(feats(Z))[:, 1]


def top_share(score_te, score_cal, share):
    """acquire for the patients whose score exceeds the calibration (1 - share) quantile; none when share is 0"""
    if share <= 0:
        return np.zeros(len(score_te), bool)
    return score_te >= np.quantile(score_cal, 1 - share)


def apply(W, acquire):
    r = np.where(acquire, W.risk3y_T2, W.risk3y_T1); D = r >= TAU; Df = W.risk3y_T2.to_numpy() >= TAU
    y = lab3(W.T_YEARS.to_numpy(), W.EVENT.to_numpy()); m = y >= 0
    return dict(disagree=float((D != Df).mean()), acq_T2=float(acquire.mean()), rel_cost=(0.1 + acquire.mean()) / 1.1,
                sens=(D[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~D[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
                auroc=roc_auc_score(y[m], r[m]), missed_per100=100 * (~D[m] & (y[m] == 1)).sum() / m.sum())


def pval(L, alpha):
    n = len(L); return binom.cdf(np.floor(L.mean() * n), n, alpha)


def ltt_margin(W, alpha):
    chosen = LGRID[0]
    for l in LGRID:
        acq = ~(np.abs(W.risk3y_T1.to_numpy() - TAU) > l)
        L = (~acq) & ((W.risk3y_T1.to_numpy() >= TAU) != (W.risk3y_T2.to_numpy() >= TAU))
        if pval(L, alpha) <= DELTA:
            chosen = l
        else:
            break
    return chosen


def ltt_voi(W, score, alpha):
    """threshold on VoI quantile: acquire for the top q share; fixed-sequence from q = 1 (all) downwards"""
    s = score(W); chosen = 1.0
    for q in QGRID:
        thr = np.quantile(s, 1 - q) if q > 0 else np.inf
        acq = s >= thr
        L = (~acq) & ((W.risk3y_T1.to_numpy() >= TAU) != (W.risk3y_T2.to_numpy() >= TAU))
        if pval(L, alpha) <= DELTA:
            chosen = q
        else:
            break
    return np.quantile(s, 1 - chosen) if chosen > 0 else np.inf


rows = []
for pop in ["ALL", "MCI"]:
    Wa = wide("A_cv", "ADNI", pop); Wn = wide("C_external", "NACC", pop)
    # ---------------- internal repeated splits
    rs = np.random.default_rng(SEED); acc = {k: [] for k in ["LTT_margin", "LTT_VoI", "VoI_20pct", "VoI_matched"]}
    for r in range(REPS):
        idx = rs.permutation(len(Wa)); cal, te = Wa.iloc[idx[: len(Wa) // 2]], Wa.iloc[idx[len(Wa) // 2:]]
        g = voi_model(cal)
        lam = ltt_margin(cal, ALPHA); acq_m = ~(np.abs(te.risk3y_T1.to_numpy() - TAU) > lam)
        acc["LTT_margin"].append(apply(te, acq_m))
        acc["LTT_VoI"].append(apply(te, g(te) >= ltt_voi(cal, g, ALPHA)))
        sc = g(te)
        acc["VoI_20pct"].append(apply(te, top_share(sc, g(cal), 0.80)))          # acquire 80%: 20% saving
        acc["VoI_matched"].append(apply(te, top_share(sc, g(cal), acq_m.mean())))
    for k, L in acc.items():
        d = pd.DataFrame(L)
        rows.append(dict(setting="A_internal", pop=pop, method=k, violation_rate=float((d.disagree > ALPHA).mean()), **d.mean().to_dict()))
    # ---------------- external: calibrate on all ADNI out-of-fold, apply to NACC
    g = voi_model(Wa)
    lam = ltt_margin(Wa, ALPHA)
    rows.append(dict(setting="C_external", pop=pop, method="LTT_margin", **apply(Wn, ~(np.abs(Wn.risk3y_T1.to_numpy() - TAU) > lam))))
    rows.append(dict(setting="C_external", pop=pop, method="LTT_VoI", **apply(Wn, g(Wn) >= ltt_voi(Wa, g, ALPHA))))
    rows.append(dict(setting="C_external", pop=pop, method="VoI_20pct", **apply(Wn, top_share(g(Wn), g(Wa), 0.80))))
    rows.append(dict(setting="C_external", pop=pop, method="VoI_matched",
                     **apply(Wn, top_share(g(Wn), g(Wa), (~(np.abs(Wa.risk3y_T1.to_numpy() - TAU) > lam)).mean()))))
    rows.append(dict(setting="C_external", pop=pop, method="full_panel", **apply(Wn, np.ones(len(Wn), bool))))
    log(f"  {pop} done ({time.time() - T0:.0f}s)")

res = pd.DataFrame(rows); res.to_csv(OUT / "voi_comparison.csv", index=False)
log(f"\n=== VoI vs Learn-then-Test (tau {TAU}, alpha {ALPHA}, delta {DELTA}) ===")
log(res.round(3).to_string(index=False))
log(f"\nEXPERIMENT 93 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

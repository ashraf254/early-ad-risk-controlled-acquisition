"""
Experiment 91: risk-controlled sequential test acquisition (cognition -> MRI -> biomarkers) for early
prediction of 3-year conversion to dementia, with a shift-aware (weighted) variant for transport to NACC.

Inputs: stage-wise 3-year risks of the single SurvFormer ensemble (Exp 90, data/processed/exp90_stage_predictions.csv).
Decision: high risk if risk3y >= TAU. Full-panel decision D_full uses the last available stage
(T3 internally, T2 for NACC, which has no biomarkers).

Policy (per patient, after cognitive testing):
  stop at stage k if |risk_k - TAU| > lambda_k  (confidently on one side), else acquire the next test.
Risk controlled: disagreement with the full-panel decision caused by stopping early,
  L_k = 1[stopped at k and D_k != D_full], with  E[L_1] + E[L_2] <= alpha  via Learn-then-Test
  (fixed-sequence testing over lambda from large to small, exact binomial p-values, alpha/m and delta/m per stage,
  overall delta = 0.1).
This loss needs no outcome labels, only the costly test results on a calibration sample.
Shift-aware variant: importance weights w = p_NACC / p_ADNI estimated from the stage-1 risk and ensemble spread
by a probabilistic classifier on unlabelled NACC participants; weighted LTT uses the weighted loss on the
effective sample size (approximate, stated as such). Local variant: label-free calibration on a random 20% of NACC.

Comparators: full panel; cognition only; random acquisition at the same rate; fixed-band heuristic (no guarantee,
lambda chosen to match ML4H-style 20% saving); oracle-free unweighted LTT transferred from ADNI.
Outcomes: acquisition rates, relative cost, realised disagreement, violation frequency over repeated splits,
3-year sensitivity/specificity/AUROC against observed conversion, missed converters per 100.

Usage: python 91_risk_controlled_acquisition.py [reps=200]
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
OUT = A.run_dir(ROOT, "exp91_risk_controlled_acquisition")
PROC = ROOT / "data/processed"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PRED = sys.argv[2] if len(sys.argv) > 2 else "exp90_stage_predictions.csv"
SEED, DELTA = 91, 0.10
ALPHAS, TAUS, TAU0 = [0.02, 0.05, 0.10], [0.2, 0.3, 0.5], 0.3
COST = {"T1": 0.1, "T2": 1.0, "T3": 5.0}          # relative costs: cognition, MRI, PET-equivalent biomarker
LGRID = np.round(np.arange(0.60, -0.001, -0.01), 3)  # from conservative (large band) to aggressive
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)

P = pd.read_csv(PROC / PRED)
log(f"predictions: {PRED}")
FA = pd.read_csv(PROC / "adni_features_exp89.csv")
has_bio = FA.set_index("RID")[["adas13", "centiloid", "csf_ptau_ab42", "plasma_ptau217"]].drop(columns="adas13").notna().any(axis=1)
has_bio.index = has_bio.index.astype(int).astype(str)
P["id"] = P["id"].astype(str).str.replace(r"\.0$", "", regex=True)


def wide(design, test, pop):
    d = P[(P.design == design) & (P.test == test) & (P["pop"] == pop)]
    w = d.pivot_table(index="id", columns="stage", values=["risk3y", "member_sd3y"])
    w.columns = [f"{a}_{b.split('_')[0]}" for a, b in w.columns]
    o = d.drop_duplicates("id").set_index("id")[["T_YEARS", "EVENT"]]
    return w.join(o).reset_index()


def lab3(t, e):
    return np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1))


def stage_losses(W, stages, lam, tau):
    """stop index per patient and per-stage disagreement losses for margins lam (one per non-final stage)"""
    n = len(W); final = stages[-1]
    D_full = (W[f"risk3y_{final}"] >= tau).to_numpy()
    stop = np.full(n, len(stages) - 1); active = np.ones(n, bool); L = []
    for k, s in enumerate(stages[:-1]):
        r = W[f"risk3y_{s}"].to_numpy()
        st = active & (np.abs(r - tau) > lam[k])
        L.append(st & ((r >= tau) != D_full))
        stop[st] = k; active &= ~st
    return stop, L, D_full


def ltt(W, stages, tau, alpha, w=None):
    """Learn-then-Test per stage (alpha/2 each when two non-final stages); returns margins"""
    m = len(stages) - 1; a_k = alpha / m; lam = [LGRID[0]] * m
    wts = np.ones(len(W)) if w is None else w
    n_eff = wts.sum() ** 2 / (wts ** 2).sum()
    for k in range(m):
        chosen = LGRID[0]
        for l in LGRID:                                   # fixed-sequence testing
            trial = lam.copy(); trial[k] = l
            _, L, _ = stage_losses(W, stages, trial, tau)
            risk = (wts * L[k]).sum() / wts.sum()
            p = binom.cdf(np.floor(risk * n_eff), int(np.floor(n_eff)), a_k)
            if p <= DELTA / m:                            # Bonferroni over the m stage-wise tests
                chosen = l
            else:
                break
        lam[k] = chosen
    return lam


def evaluate(W, stages, lam, tau):
    stop, L, D_full = stage_losses(W, stages, lam, tau)
    n = len(W)
    r_final = np.choose(stop, [W[f"risk3y_{s}"].to_numpy() for s in stages])
    reached = {s: (stop >= k).mean() for k, s in enumerate(stages)}
    cost = sum(COST[s] * reached[s] for s in stages)
    full_cost = sum(COST[s] for s in stages)
    y = lab3(W.T_YEARS.to_numpy(), W.EVENT.to_numpy()); m = y >= 0
    D = r_final >= tau
    out = dict(disagree=float(np.sum(L, axis=0).sum() / n) if L else 0.0,
               **{f"acq_{s}": reached[s] for s in stages[1:]}, rel_cost=cost / full_cost,
               sens=(D[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~D[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
               auroc=roc_auc_score(y[m], r_final[m]) if len(np.unique(y[m])) == 2 else np.nan,
               missed_per100=100 * (~D[m] & (y[m] == 1)).sum() / m.sum())
    return out


def full_panel(W, stages, tau):
    return evaluate(W, stages, [np.inf] * (len(stages) - 1), tau)   # never stop early


def first_only(W, stages, tau):
    return evaluate(W, stages, [-np.inf] + [np.inf] * (len(stages) - 2), tau)      # always stop at stage 1


def random_policy(W, stages, rates, tau, rs):
    n = len(W); stop = np.full(n, len(stages) - 1); active = np.ones(n, bool)
    for k, s in enumerate(stages[:-1]):
        go_on = rs.random(n) < rates[k]
        st = active & ~go_on; stop[st] = k; active &= ~st
    r_final = np.choose(stop, [W[f"risk3y_{s}"].to_numpy() for s in stages])
    D_full = W[f"risk3y_{stages[-1]}"].to_numpy() >= tau
    y = lab3(W.T_YEARS.to_numpy(), W.EVENT.to_numpy()); m = y >= 0; D = r_final >= tau
    reached = {s: (stop >= k).mean() for k, s in enumerate(stages)}
    return dict(disagree=float((D != D_full).mean()), **{f"acq_{s}": reached[s] for s in stages[1:]},
                rel_cost=sum(COST[s] * reached[s] for s in stages) / sum(COST[s] for s in stages),
                sens=(D[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~D[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
                auroc=roc_auc_score(y[m], r_final[m]), missed_per100=100 * (~D[m] & (y[m] == 1)).sum() / m.sum())


rows = []
# ===================================================== A. internal: ADNI out-of-fold, repeated calibration/test splits
log("=== A. ADNI out-of-fold predictions, 50/50 calibration-test splits ===")
for pop in ["ALL", "MCI"]:
    W = wide("A_cv", "ADNI", pop)
    W3 = W[W.id.map(has_bio).fillna(False).astype(bool).to_numpy()].reset_index(drop=True)
    log(f"  {pop}: {len(W)} participants, {len(W3)} with a biomarker")
    for stages, WW, lab in [(["T1", "T2", "T3"], W3, "T1-T2-T3 (biomarker available)"), (["T1", "T2"], W, "T1-T2")]:
        for tau in TAUS:
            for alpha in ALPHAS:
                rs = np.random.default_rng(SEED); acc = {"LTT": [], "band_heuristic": [], "random_matched": []}
                for r in range(REPS):
                    idx = rs.permutation(len(WW)); cal, te = WW.iloc[idx[: len(WW) // 2]], WW.iloc[idx[len(WW) // 2:]]
                    lam = ltt(cal, stages, tau, alpha)
                    e = evaluate(te, stages, lam, tau); e["lambda"] = str(lam); acc["LTT"].append(e)
                    acc["band_heuristic"].append(evaluate(te, stages, [0.10] * (len(stages) - 1), tau))
                    rates = [e[f"acq_{s}"] / (e[f"acq_{stages[k]}"] if k else 1.0) for k, s in enumerate(stages[1:])]
                    acc["random_matched"].append(random_policy(te, stages, rates, tau, rs))
                for meth, L in acc.items():
                    d = pd.DataFrame(L)
                    rows.append(dict(setting="A_internal", pop=pop, stages=lab, tau=tau, alpha=alpha, method=meth, n=len(WW),
                                     violation_rate=float((d.disagree > alpha).mean()), **d.mean(numeric_only=True).to_dict()))
                rows.append(dict(setting="A_internal", pop=pop, stages=lab, tau=tau, alpha=alpha, method="full_panel", n=len(WW), **full_panel(WW, stages, tau)))
                rows.append(dict(setting="A_internal", pop=pop, stages=lab, tau=tau, alpha=alpha, method="first_stage_only", n=len(WW), **first_only(WW, stages, tau)))
        log(f"  {pop} {lab} done ({time.time() - T0:.0f}s)")

# ===================================================== B. temporal: calibrate on ADNI OOF (earlier phases), apply to ADNI3
log("\n=== B. Temporal: margins from ADNI out-of-fold, applied to the ADNI3 test set ===")
for pop in ["ALL", "MCI"]:
    Wc = wide("A_cv", "ADNI", pop); Wt = wide("B_temporal", "ADNI3", pop)
    for tau in TAUS:
        for alpha in ALPHAS:
            lam = ltt(Wc, ["T1", "T2"], tau, alpha)
            rows.append(dict(setting="B_temporal", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method="LTT_transferred", n=len(Wt),
                             lambda_=str(lam), **evaluate(Wt, ["T1", "T2"], lam, tau)))
            rows.append(dict(setting="B_temporal", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method="full_panel", n=len(Wt), **full_panel(Wt, ["T1", "T2"], tau)))

# ===================================================== C. external NACC: transferred, weighted (shift-aware), local
log("\n=== C. External NACC: transferred vs shift-aware weighted vs local label-free calibration ===")
for pop in ["ALL", "MCI"]:
    Wa = wide("A_cv", "ADNI", pop); Wn = wide("C_external", "NACC", pop)
    stg = ["T1", "T2"]
    f = lambda W: np.c_[np.log(np.clip(W.risk3y_T1, 1e-4, 1 - 1e-4) / np.clip(1 - W.risk3y_T1, 1e-4, 1)), W.member_sd3y_T1]
    Z = np.r_[f(Wa), f(Wn)]; s = np.r_[np.zeros(len(Wa)), np.ones(len(Wn))]
    clf = LogisticRegression(max_iter=2000).fit(Z, s)
    pa = clf.predict_proba(f(Wa))[:, 1]
    w = np.clip(pa / (1 - pa) * len(Wa) / len(Wn), 0, None); w = np.minimum(w, np.quantile(w, 0.99))
    log(f"  {pop}: density-ratio weights ESS {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(Wa)}; domain AUROC {roc_auc_score(s, clf.predict_proba(Z)[:, 1]):.3f}")
    for tau in TAUS:
        for alpha in ALPHAS:
            for meth, ww in [("LTT_transferred", None), ("LTT_weighted", w)]:
                lam = ltt(Wa, stg, tau, alpha, ww)
                rows.append(dict(setting="C_external", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method=meth, n=len(Wn), lambda_=str(lam),
                                 **evaluate(Wn, stg, lam, tau)))
            rs = np.random.default_rng(SEED); acc = []
            for r in range(REPS):
                idx = rs.permutation(len(Wn)); k = len(Wn) // 5
                lam = ltt(Wn.iloc[idx[:k]], stg, tau, alpha); e = evaluate(Wn.iloc[idx[k:]], stg, lam, tau); acc.append(e)
            d = pd.DataFrame(acc)
            rows.append(dict(setting="C_external", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method="LTT_local20pct", n=len(Wn) - len(Wn) // 5,
                             violation_rate=float((d.disagree > alpha).mean()), **d.mean(numeric_only=True).to_dict()))
            rows.append(dict(setting="C_external", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method="full_panel", n=len(Wn), **full_panel(Wn, stg, tau)))
            rows.append(dict(setting="C_external", pop=pop, stages="T1-T2", tau=tau, alpha=alpha, method="first_stage_only", n=len(Wn), **first_only(Wn, stg, tau)))
    log(f"  {pop} done ({time.time() - T0:.0f}s)")

res = pd.DataFrame(rows); res.to_csv(OUT / "acquisition_policies.csv", index=False)
cols = ["setting", "pop", "stages", "tau", "alpha", "method", "n", "disagree", "violation_rate", "acq_T2", "acq_T3", "rel_cost", "sens", "spec", "auroc",
        "missed_per100", "lambda_"]
log("\n=== PRIMARY (tau = 0.3) ===")
log(res[res.tau == TAU0][[c for c in cols if c in res]].round(3).to_string(index=False))
log("\n=== SENSITIVITY (tau 0.2 and 0.5, alpha 0.05) ===")
log(res[(res.tau != TAU0) & (res.alpha == 0.05)][[c for c in cols if c in res]].round(3).to_string(index=False))
log(f"\nEXPERIMENT 91 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

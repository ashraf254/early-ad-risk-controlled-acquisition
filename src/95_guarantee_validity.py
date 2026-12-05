"""
Experiment 95 (uses the functions of Exp 91)
Guarantee validity check: Learn-then-Test promises P(R(lambda_hat) > alpha) <= delta for the POPULATION risk R.
The violation frequency of Exp 91 compared the realised risk on a finite test half, which adds sampling noise.
Here each split's margins are also evaluated on the full out-of-fold pool (a low-noise proxy of R), and the
violation frequency is reported with a Clopper-Pearson interval.

Original description of Exp 91: risk-controlled sequential test acquisition (cognition -> MRI -> biomarkers) for early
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
OUT = A.run_dir(ROOT, "exp95_guarantee_validity")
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



from scipy.stats import beta as _beta


def cp(k, n):
    lo = _beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0; hi = _beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


rows = []
for pop in ["ALL", "MCI"]:
    W = wide("A_cv", "ADNI", pop)
    W3 = W[W.id.map(has_bio).fillna(False).astype(bool).to_numpy()].reset_index(drop=True)
    for stages, WW, lab in [(["T1", "T2", "T3"], W3, "T1-T2-T3"), (["T1", "T2"], W, "T1-T2")]:
        for tau in TAUS:
            for alpha in ALPHAS:
                rs = np.random.default_rng(SEED); te_r, pool_r = [], []
                for r in range(REPS):
                    idx = rs.permutation(len(WW)); cal, te = WW.iloc[idx[: len(WW) // 2]], WW.iloc[idx[len(WW) // 2:]]
                    lam = ltt(cal, stages, tau, alpha)
                    te_r.append(evaluate(te, stages, lam, tau)["disagree"]); pool_r.append(evaluate(WW, stages, lam, tau)["disagree"])
                te_r, pool_r = np.array(te_r), np.array(pool_r)
                kt, kp = int((te_r > alpha).sum()), int((pool_r > alpha).sum())
                rows.append(dict(pop=pop, stages=lab, tau=tau, alpha=alpha, reps=REPS, mean_test_risk=te_r.mean(), mean_pool_risk=pool_r.mean(),
                                 q90_pool_risk=np.quantile(pool_r, 0.9), viol_test=kt / REPS, viol_test_lo=cp(kt, REPS)[0], viol_test_hi=cp(kt, REPS)[1],
                                 viol_pool=kp / REPS, viol_pool_lo=cp(kp, REPS)[0], viol_pool_hi=cp(kp, REPS)[1]))
        log(f"  {pop} done ({time.time() - T0:.0f}s)")
res = pd.DataFrame(rows); res.to_csv(OUT / "guarantee_validity.csv", index=False)
log(res.round(3).to_string(index=False))
log(f"\nEXPERIMENT 95 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

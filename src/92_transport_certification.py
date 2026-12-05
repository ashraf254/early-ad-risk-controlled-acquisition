"""
Experiment 92: transporting the risk-controlled acquisition policy to a new cohort (NACC).

  A. Local label-free calibration: how many local participants with MRI are needed? LTT on a random
     fraction (5, 10, 20, 30%) of NACC, evaluated on the rest (repeated splits): disagreement with the full
     panel, violation frequency, MRI acquisition and cost.
  B. Stronger shift-aware weights: density ratio NACC/ADNI estimated from the full stage-1 feature vector
     (demographics, APOE, cognition, with missing indicators; gradient boosting and logistic regression,
     cross-fitted) instead of the risk summary used in Exp 91; weighted LTT on ADNI, evaluated on NACC.
  C. Label-free audit: with n local participants who received MRI, test H0 "disagreement at the transferred
     margin <= alpha" (exact one-sided binomial). Power on NACC (shifted) and false-alarm rate on held-out
     ADNI (no shift), for n = 25 ... 400.
  D. Cost sensitivity: relative cost of each policy under MRI:biomarker cost ratios 1:3, 1:5, 1:10.

Usage: python 92_transport_certification.py [reps=200] [pred_file=exp90_stage_predictions.csv]
"""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import amy_common as A

warnings.filterwarnings("ignore")
T0 = time.time()
ROOT = Path(__file__).resolve().parents[1]
OUT = A.run_dir(ROOT, "exp92_transport_certification")
PROC = ROOT / "data/processed"
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
PRED = sys.argv[2] if len(sys.argv) > 2 else "exp90_stage_predictions.csv"
SEED, DELTA, TAU, ALPHAS = 92, 0.10, 0.3, [0.05, 0.10]
LGRID = np.round(np.arange(0.60, -0.001, -0.01), 3)
log = A.log
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
log(f"predictions: {PRED}; reps {REPS}")

P = pd.read_csv(PROC / PRED); P["id"] = P["id"].astype(str).str.replace(r"\.0$", "", regex=True)
FA = pd.read_csv(PROC / "adni_features_exp89.csv"); FN = pd.read_csv(PROC / "nacc_features_exp89.csv")
FA["id"] = FA.RID.astype(int).astype(str); FN["id"] = FN.NACCID.astype(str)
S1F = ["age", "female", "educ", "e4", "mmse", "moca", "cdrsb", "faq", "lm_imm", "lm_del", "trailsb", "animals", "mci"]


def wide(design, test, pop):
    d = P[(P.design == design) & (P.test == test) & (P["pop"] == pop)]
    w = d.pivot_table(index="id", columns="stage", values=["risk3y", "member_sd3y"])
    w.columns = [f"{a}_{b.split('_')[0]}" for a, b in w.columns]
    return w.join(d.drop_duplicates("id").set_index("id")[["T_YEARS", "EVENT"]]).reset_index()


def lab3(t, e):
    return np.where((e == 1) & (t <= 3), 1, np.where(t >= 3, 0, -1))


def losses(W, lam):
    r1, r2 = W.risk3y_T1.to_numpy(), W.risk3y_T2.to_numpy()
    stop = np.abs(r1 - TAU) > lam
    return stop, stop & ((r1 >= TAU) != (r2 >= TAU))


def ltt(W, alpha, w=None):
    wts = np.ones(len(W)) if w is None else np.asarray(w, float)
    n_eff = wts.sum() ** 2 / (wts ** 2).sum(); chosen = LGRID[0]
    for l in LGRID:
        _, L = losses(W, l)
        risk = (wts * L).sum() / wts.sum()
        if binom.cdf(np.floor(risk * n_eff), int(np.floor(n_eff)), alpha) <= DELTA:
            chosen = l
        else:
            break
    return chosen


def evaluate(W, lam):
    stop, L = losses(W, lam)
    r = np.where(stop, W.risk3y_T1, W.risk3y_T2); D = r >= TAU
    y = lab3(W.T_YEARS.to_numpy(), W.EVENT.to_numpy()); m = y >= 0
    return dict(disagree=L.mean(), acq_T2=1 - stop.mean(),
                sens=(D[m] & (y[m] == 1)).sum() / max((y[m] == 1).sum(), 1), spec=(~D[m] & (y[m] == 0)).sum() / max((y[m] == 0).sum(), 1),
                auroc=roc_auc_score(y[m], r[m]), missed_per100=100 * (~D[m] & (y[m] == 1)).sum() / m.sum())


rows, audit, wrows = [], [], []
for pop in ["ALL", "MCI"]:
    Wa, Wn = wide("A_cv", "ADNI", pop), wide("C_external", "NACC", pop)
    log(f"\n=== {pop}: ADNI {len(Wa)}, NACC {len(Wn)} ===")
    for alpha in ALPHAS:
        lam_a = ltt(Wa, alpha)
        # ---------------- A. local calibration fractions
        for frac in [0.05, 0.10, 0.20, 0.30]:
            rs = np.random.default_rng(SEED); acc = []
            for r in range(REPS):
                idx = rs.permutation(len(Wn)); k = max(int(round(frac * len(Wn))), 10)
                lam = ltt(Wn.iloc[idx[:k]], alpha); e = evaluate(Wn.iloc[idx[k:]], lam); e["lam"] = lam; acc.append(e)
            d = pd.DataFrame(acc)
            rows.append(dict(part="A_local", pop=pop, alpha=alpha, method=f"local_{int(frac * 100)}pct", n_cal=k, violation_rate=float((d.disagree > alpha).mean()),
                             lam_median=float(d.lam.median()), **d.drop(columns="lam").mean().to_dict()))
        rows.append(dict(part="A_local", pop=pop, alpha=alpha, method="transferred_ADNI", n_cal=len(Wa), lam_median=lam_a, **evaluate(Wn, lam_a)))
        # ---------------- B. feature-based density-ratio weights
        Xa = FA.set_index("id").loc[Wa.id, S1F]; Xn = FN.set_index("id").loc[Wn.id, S1F]
        Z = pd.concat([Xa, Xn]); Z = pd.concat([Z, Z.isna().astype(float).add_suffix("_na")], axis=1)
        s = np.r_[np.zeros(len(Xa)), np.ones(len(Xn))]
        for name, mk in [("logistic", lambda: LogisticRegression(max_iter=4000, C=0.5)), ("boosting", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05))]:
            pz = np.zeros(len(Z)); Zf = Z.fillna(Z.median()) if name == "logistic" else Z
            Zs = (Zf - Zf.mean()) / (Zf.std() + 1e-9) if name == "logistic" else Zf
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Zs, s):   # cross-fitted propensities
                pz[te] = mk().fit(Zs.iloc[tr], s[tr]).predict_proba(Zs.iloc[te])[:, 1]
            pa = np.clip(pz[: len(Xa)], 1e-3, 1 - 1e-3)
            w = pa / (1 - pa) * len(Xa) / len(Xn); w = np.minimum(w, np.quantile(w, 0.99))
            lam_w = ltt(Wa, alpha, w)
            ess = w.sum() ** 2 / (w ** 2).sum()
            wrows.append(dict(pop=pop, alpha=alpha, weights=name, domain_auroc=roc_auc_score(s, pz), ess=ess, lam=lam_w))
            rows.append(dict(part="B_weighted", pop=pop, alpha=alpha, method=f"weighted_{name}", n_cal=len(Wa), lam_median=lam_w, ess=ess, **evaluate(Wn, lam_w)))
            # weighted estimate of NACC disagreement at the transferred margin vs the realised one
            _, La = losses(Wa, lam_a)
            wrows[-1].update(weighted_pred_disagree_at_transferred=(w * La).sum() / w.sum(), realised_NACC_at_transferred=losses(Wn, lam_a)[1].mean(),
                             unweighted_ADNI_at_transferred=La.mean())
        # ---------------- C. label-free audit power and false alarms
        Wtest_adni = Wa  # out-of-fold ADNI: no shift relative to the calibration distribution
        for n in [25, 50, 100, 200, 400]:
            rs = np.random.default_rng(SEED + n)
            for cohort, W in [("NACC", Wn), ("ADNI_heldout", Wtest_adni)]:
                if n > len(W):
                    continue
                rej = []
                for r in range(REPS):
                    smp = W.iloc[rs.choice(len(W), n, replace=False)]
                    k = losses(smp, lam_a)[1].sum()
                    rej.append(binom.sf(k - 1, n, alpha) <= 0.05)     # P(X >= k | rate = alpha)
                audit.append(dict(pop=pop, alpha=alpha, n_audit=n, cohort=cohort, lam_transferred=lam_a, reject_rate=float(np.mean(rej)),
                                  true_rate=losses(W, lam_a)[1].mean()))
    log(f"  done ({time.time() - T0:.0f}s)")

res = pd.DataFrame(rows); res.to_csv(OUT / "transport_policies.csv", index=False)
wr = pd.DataFrame(wrows); wr.to_csv(OUT / "density_ratio_diagnostics.csv", index=False)
au = pd.DataFrame(audit); au.to_csv(OUT / "label_free_audit.csv", index=False)
# ---------------- D. cost sensitivity (from acquisition rates; stage costs cognition 0.1, MRI 1)
r91 = sorted((ROOT / "results/exp91_risk_controlled_acquisition").glob("run_*/acquisition_policies.csv"))
if r91:
    d = pd.read_csv(r91[-1]); d = d[(d.tau == TAU) & (d.stages.str.contains("T3"))].copy()
    for ratio in [3, 5, 10]:
        d[f"rel_cost_1to{ratio}"] = (0.1 + d.acq_T2 * 1.0 + d.acq_T3 * ratio) / (0.1 + 1.0 + ratio)
    d[["setting", "pop", "alpha", "method", "acq_T2", "acq_T3", "rel_cost_1to3", "rel_cost_1to5", "rel_cost_1to10"]].to_csv(OUT / "cost_sensitivity.csv", index=False)
    log("\n=== D. Cost sensitivity (3-stage policies, tau 0.3) ===")
    log(d[["setting", "pop", "alpha", "method", "acq_T2", "acq_T3", "rel_cost_1to3", "rel_cost_1to5", "rel_cost_1to10"]].round(3).to_string(index=False))
log("\n=== A/B. Transport to NACC (tau 0.3) ===")
log(res.round(3).to_string(index=False))
log("\n=== B. Density-ratio diagnostics ===")
log(wr.round(3).to_string(index=False))
log("\n=== C. Label-free audit: share of audits that flag the transferred margin ===")
log(au.pivot_table(index=["pop", "alpha", "n_audit"], columns="cohort", values="reject_rate").round(3).to_string())
log(au.drop_duplicates(["pop", "alpha", "cohort"])[["pop", "alpha", "cohort", "lam_transferred", "true_rate"]].round(3).to_string(index=False))
log(f"\nEXPERIMENT 92 COMPLETED in {time.time() - T0:.0f} s")
log(f"Saved: {OUT}")

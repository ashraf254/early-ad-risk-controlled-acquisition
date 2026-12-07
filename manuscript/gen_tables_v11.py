"""Generate the LaTeX tables of manuscript V5 from aggregate CSVs of Exp 96a-d and the synthetic study.
Usage: python gen_tables_v5.py RESULTS_DIR SYNTHETIC_CSV OUTDIR"""
import sys, glob, os
import numpy as np
import pandas as pd

RES, SYN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SYN6, NMIN = sys.argv[4], sys.argv[5]
os.makedirs(OUT, exist_ok=True)


def latest(pattern):
    c = sorted(glob.glob(os.path.join(RES, pattern)))
    return c[-1] if c else None


MAIN = latest("exp96c_metrics_policies/run_*/policies.csv").rsplit("/", 1)[0]
P = pd.read_csv(f"{MAIN}/policies.csv"); M = pd.read_csv(f"{MAIN}/prediction_metrics.csv")
MR = pd.read_csv(f"{MAIN}/prediction_metrics_by_repeat.csv"); C = pd.read_csv(f"{MAIN}/paired_survformer_vs_cox.csv")
V = pd.read_csv(f"{MAIN}/validity_resplits.csv"); PR = pd.read_csv(f"{MAIN}/policies_by_repeat.csv"); AB = pd.read_csv(f"{MAIN}/ablation_policy_by_repeat.csv")
DCA = pd.read_csv(f"{MAIN}/decision_curves.csv"); CR = pd.read_csv(f"{MAIN}/competing_risk_nacc.csv")
f2 = lambda x: "--" if pd.isna(x) else f"{x:.2f}"
f3 = lambda x: "--" if pd.isna(x) else f"{x:.3f}"
pc = lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}"
POPN = {"MCI": "MCI", "ALL": "CN + MCI"}


def write(name, s):
    open(os.path.join(OUT, name + ".tex"), "w").write(s)


def table(caption, label, colspec, header, rows, size="\\footnotesize", resize=True):
    body = "\n".join(rows)
    tab = f"\\begin{{tabular}}{{{colspec}}}\\toprule\n{header}\\\\\\midrule\n{body}\n\\bottomrule\\end{{tabular}}"
    if resize:
        tab = f"\\resizebox{{\\linewidth}}{{!}}{{{tab}}}"
    return f"\\begin{{table}}[!htbp]\\centering{size}\\setlength{{\\tabcolsep}}{{3.5pt}}\n\\caption{{{caption}}}\\label{{{label}}}\n{tab}\n\\end{{table}}\n"


# ------------------------------------------------------------------ Table 1
t1 = latest("exp96d_table1/run_*/table1_landmark.csv")
if t1:
    T = pd.read_csv(t1)
    items = [("n", "Participants"), ("age", "Age, years"), ("female_pct", "Female, \\%"), ("education_y", "Education, years"),
             ("apoe4_carrier_pct", "APOE $\\varepsilon$4 carriers, \\%"), ("mmse", "MMSE"), ("cdrsb", "CDR-SB"), ("faq", "FAQ"),
             ("moca_available_pct", "MoCA available, \\%"), ("amyloid_pet_pct", "Amyloid PET, \\%"), ("csf_pct", "CSF p-tau/A$\\beta_{42}$, \\%"),
             ("plasma_ptau217_pct", "Plasma p-tau217, \\%"), ("landmark_lag_days_median", "Landmark lag, median days"),
             ("events", "Dementia events"), ("median_followup_y", "Median follow-up, years"), ("km_3y_conversion_pct", "3-year conversion (KM), \\%")]
    cols = [(c, g) for c in ["ADNI", "NACC"] for g in ["CN", "MCI"]]
    rows = []
    for k, lab in items:
        vals = []
        for c, g in cols:
            v = T[(T.cohort == c) & (T.group == g)][k].iloc[0]
            if isinstance(v, str):
                v = v.replace("%", "\\%")
            elif k in ("n", "events"):
                v = f"{int(v):,}"
            elif isinstance(v, float):
                v = f"{v:.1f}" if not k.endswith("days_median") else f"{v:.0f}"
            vals.append(str(v) if not (isinstance(v, float) and np.isnan(v)) else "--")
        rows.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    write("tab1", table("Baseline characteristics of the landmark cohorts. Mean (SD) unless stated. Time zero is the landmark, the date of the last measurement used as a predictor. NACC has no amyloid PET, CSF or plasma measures in this study. 3-year conversion is one minus the Kaplan--Meier estimate.",
                        "tab:t1", "lcccc", " & \\multicolumn{2}{c}{ADNI (development)} & \\multicolumn{2}{c}{NACC (external)}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} & CN & MCI & CN & MCI", rows, resize=False))
else:
    write("tab1", "\\begin{table}[!htbp]\\centering\\caption{Baseline characteristics (pending Exp 96d).}\\label{tab:t1}\\end{table}\n")

# ------------------------------------------------------------------ Table 2: discrimination
def cval(design, pop, model, stage, col="harrell_c"):
    d = M[(M.design == design) & (M["pop"] == pop) & (M.model == model) & (M.stage == stage)]
    if d.empty:
        return "--"
    m, s = d[col].iloc[0], d.get(col + "_sd", pd.Series([np.nan])).iloc[0]
    return f"{m:.3f}" + ("" if pd.isna(s) or design == "T" else f" ({s:.3f})")


def dval(design, pop, stage):
    d = C[(C.design == design) & (C["pop"] == pop) & (C.stage == stage)]
    if d.empty:
        return "--"
    k = int(((d.diff_lo > 0) | (d.diff_hi < 0)).sum())
    return f"{d['diff'].mean():+.3f} [{k}/{len(d)}]"


SN = {"T1": "Cognition", "T1_noCDRFAQ": "Cognition, no CDR-SB/FAQ", "T1_cogonly": "Cognitive tests only", "T2": "+ MRI", "T2_noCDRFAQ": "+ MRI, no CDR-SB/FAQ", "T2_cogonly": "+ MRI, cognitive tests only", "T3_any": "+ biomarkers"}
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for st in SN:
        r = [SN[st]]
        for des in ["F", "T", "E"]:
            r += [cval(des, pop, "survformer", st), cval(des, pop, "cox_stage", st)]
        r += [dval("F", pop, st), dval("E", pop, st)]
        rows.append(" & ".join(r) + " \\\\")
write("tab2", table("Discrimination (Harrell's C) of SurvFormer and stage-specific ridge Cox models. Each stage has its own Cox model; for the restricted stages (no CDR-SB/FAQ; cognitive tests only, which also drops the MCI label) SurvFormer is a separate network trained without those inputs (Table~\\ref{tab:s_restr} compares it with the full network with the inputs hidden). Internal: frozen models evaluated on the held-out 20\\% test split, mean (SD) over five repeats. Temporal: trained on ADNI1/GO/2, tested on ADNI3. External: models of the five repeats applied to NACC, mean (SD). $\\Delta C$: SurvFormer minus Cox, mean over repeats, with the number of repeats in which the paired bootstrap 95\\% interval (500 resamples) excluded zero in brackets. Biomarkers are not available in NACC.",
                    "tab:disc", "lcccccccc", " & \\multicolumn{2}{c}{Internal (ADNI)} & \\multicolumn{2}{c}{Temporal (ADNI3)} & \\multicolumn{2}{c}{External (NACC)} & \\multicolumn{2}{c}{$\\Delta C$ [repeats]}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9} Stage & SurvFormer & Cox & SurvFormer & Cox & SurvFormer & Cox & Internal & External", rows))

# ------------------------------------------------------------------ Table 3: calibration and overall accuracy (T2)
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{11}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for des, nm in [("F", "Internal"), ("T", "Temporal (ADNI3)"), ("E", "External (NACC)")]:
        for mdl, mn in [("survformer", "SurvFormer"), ("cox_stage", "Cox")]:
            d = M[(M.design == des) & (M["pop"] == pop) & (M.model == mdl) & (M.stage == "T2")]
            if d.empty:
                continue
            d = d.iloc[0]
            rows.append(f"{nm} & {mn} & {f3(d.uno_c)} & {f3(d.auc_3y)} & {f3(d.observed_3y_km)} & {f3(d.expected_3y)} & {f2(d.oe_ratio)} & {f2(d.cal_intercept_large)} / {f2(d.cal_intercept_large_ipcw)} & {f2(d.cal_slope)} / {f2(d.cal_slope_ipcw)} & {f3(d.brier_3y_ipcw)} & {f3(d.ibs)} \\\\")
write("tab3", table("Discrimination, calibration and overall accuracy of the 3-year risk after MRI. Uno's C truncated at 5 years (or the end of follow-up); AUC: cumulative/dynamic AUC at 3 years; observed: Kaplan--Meier 3-year conversion; expected: mean predicted 3-year risk; O/E: observed/expected; intercept: calibration in the large (logistic, slope fixed at 1) and slope: logistic calibration slope, each among participants evaluable at 3 years / with inverse-probability-of-censoring weights (Kaplan--Meier of censoring), so that participants censored before 3 years are represented; Brier: IPCW Brier score at 3 years; IBS: integrated Brier score from 0.5 years to 5 years or the end of follow-up. Internal and external values are means over five repeats. Calibration by risk quintile is shown in Fig.~\\ref{fig:dca}c.",
                    "tab:cal", "llccccccccc", "Design & Model & Uno C & AUC$_{3y}$ & Observed & Expected & O/E & Intercept (naive/IPCW) & Slope (naive/IPCW) & Brier$_{3y}$ & IBS", rows))

# ------------------------------------------------------------------ Table 4: two-stage policy
MN = {"LTT": "Learn-then-Test margin", "LTT_asym_au0.1": "LTT margin + under-triage $\\le$0.10", "LTT_VoI": "LTT on VoI score",
      "VoI_matched": "VoI, matched rate", "VoI_20pct": "VoI, 20\\% saving", "random_matched": "Random, matched rate", "band_0.10": "Fixed band 0.10",
      "cognition_only": "Cognition only", "full_information": "Full information"}
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for m, nm in MN.items():
        r = [nm]
        for a in [0.02, 0.05, 0.10]:
            d = P[(P.design == "F") & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == a) & (P.stages == "T1-T2") & (P.method == m)]
            if d.empty:
                r += ["--", "--"]; continue
            d = d.iloc[0]
            r += [f"{pc(d.disagree)} [{pc(d.disagree_max)}]", f"{pc(d.rel_cost)} [{pc(d.rel_cost_min)}--{pc(d.rel_cost_max)}]"]
        d = P[(P.design == "F") & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == 0.05) & (P.stages == "T1-T2") & (P.method == m)].iloc[0]
        r += [pc(d.under_cond), f3(d.auroc)]
        rows.append(" & ".join(r) + " \\\\")
write("tab4", table("Two-stage policy (cognition, then MRI) in the held-out ADNI test split, $\\tau=0.3$, $\\delta=0.10$; mean over five frozen-model repeats with the maximum (disagreement) or range (cost) over repeats in brackets. Disagreement: \\% of test participants whose decision differs from the full-information decision. Cost: expected cost relative to acquiring MRI for everyone (cognition 0.1, MRI 1). Under-triage: \\% of full-information positives classified negative, and AUROC of the final risk for observed 3-year conversion, both at $\\alpha=0.05$ (full-information AUROC: last row). Comparators that do not depend on $\\alpha$ repeat across columns; matched comparators use the acquisition rate of the LTT margin at that $\\alpha$.",
                    "tab:policy", "lcccccccc", " & \\multicolumn{2}{c}{$\\alpha=0.02$} & \\multicolumn{2}{c}{$\\alpha=0.05$} & \\multicolumn{2}{c}{$\\alpha=0.10$} & & \\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7} Method & Disagree & Cost & Disagree & Cost & Disagree & Cost & Under-triage & AUROC", rows))

# ------------------------------------------------------------------ Table 5: three-stage by biomarker scenario
SC = {"T1-T2-T3_any": "Any available", "T1-T2-T3_plasma": "Plasma p-tau217", "T1-T2-T3_pet": "Amyloid PET", "T1-T2-T3_csf": "CSF"}
ME = {"train_ordered": "Train-ordered Pareto", "pareto": "Pareto testing", "joint_diagonal": "Joint path $\\lambda_1=\\lambda_2$", "old_sequential": "Shared-sample stage-wise$^{\\dagger}$", "train_ordered_asym_au0.1": "Train-ordered + under-triage $\\le$0.10"}
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for s, sn in SC.items():
        for m, mn in ME.items():
            d = P[(P.design == "F") & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == 0.05) & (P.stages == s) & (P.method == m)]
            if d.empty:
                continue
            d = d.iloc[0]
            rows.append(f"{sn if m == 'train_ordered' else ''} & {mn} & {d.n:.0f} & {pc(d.disagree)} [{pc(d.disagree_max)}] & {pc(d.acq_stage2)} & {pc(d.acq_stage3)} & {pc(d.rel_cost)} [{pc(d.rel_cost_min)}--{pc(d.rel_cost_max)}] & {f3(d.auroc)} / {f3(d.auroc_full)} \\\\")
write("tab5", table("Three-stage policy (cognition, MRI, biomarker) by biomarker scenario, held-out ADNI test split, $\\tau=0.3$, $\\alpha=0.05$, $\\delta=0.10$; mean over five repeats, maximum or range in brackets. Each scenario includes participants with that biomarker; ``any available'' acquires every biomarker the participant has (full-available-information reference). Relative costs: cognition 0.1, MRI 1, plasma 0.3, CSF 1.5, amyloid PET 5. Train-ordered Pareto orders candidates on training-split predictions and tests them on the whole calibration split; Pareto testing orders and tests on two halves of the calibration split. When no candidate policy is certified the procedure acquires every test (cost 100\\%). AUROC: final risk / full information, observed 3-year conversion. $^{\\dagger}$The procedure of the first version of this work; it has no finite-sample guarantee and is shown for reference.",
                    "tab:three", "llcccccc", "Biomarker & Calibration & $n$ test & Disagree, \\% & MRI, \\% & Biomarker, \\% & Cost, \\% & AUROC", rows))

# ------------------------------------------------------------------ Table 6: transport
TM = [("T", "LTT_transferred", "ADNI3: transferred"), ("E", "LTT_transferred", "NACC: transferred"), ("E", "LTT_weighted", "NACC: density-ratio weighted"),
      ("E", "local_10pct", "NACC: local, 10\\%"), ("E", "local_20pct", "NACC: local, 20\\%"), ("E", "local_30pct", "NACC: local, 30\\%"),
      ("E", "local_recalibrated_risk_20pct", "NACC: recalibrated risk + local, 20\\%")]
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{10}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for des, m, nm in TM:
        r = [nm]
        for a in [0.02, 0.05, 0.10]:
            d = P[(P.design == des) & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == a) & (P.stages == "T1-T2") & (P.method == m)]
            if d.empty:
                r += ["--", "--", "--"]; continue
            d = d.iloc[0]
            if m in ("LTT_transferred", "LTT_weighted"):
                q = PR[(PR.design == des) & (PR["pop"] == pop) & (PR.tau == 0.3) & (PR.alpha == a) & (PR.stages == "T1-T2") & (PR.method == m)]
                extra = pc(q.ucb95.max())
            else:
                extra = pc(d.violation_rate) if not pd.isna(d.get("violation_rate", np.nan)) else "--"
            r += [pc(d.disagree), pc(d.acq_stage2), extra]
        rows.append(" & ".join(r) + " \\\\")
write("tab6", table("Transport of the two-stage policy ($\\tau=0.3$). Disagreement (\\%) with the full-information decision and MRI acquisition (\\%) in the target cohort. Last column per $\\alpha$: for transferred and weighted margins, the one-sided 95\\% Clopper--Pearson upper bound for the target-cohort disagreement (largest over the five frozen models); for local calibration, the \\% of random local samples whose margins exceeded $\\alpha$ on the remaining participants. The recalibrated variant fits the risk intercept on one half of the local sample (outcomes needed) and the margins on the other half (no outcomes). NACC values are means over the five frozen models. Density-ratio weighted calibration converts the weighted disagreement into an effective number of errors in an effective sample size; it is an approximation without the finite-sample guarantee of the unweighted procedure, is exploratory, and certified no saving in NACC. Transferred margins carry no guarantee in the target cohort; their target-cohort disagreement is an empirical result.",
                    "tab:transport", "lccccccccc", " & \\multicolumn{3}{c}{$\\alpha=0.02$} & \\multicolumn{3}{c}{$\\alpha=0.05$} & \\multicolumn{3}{c}{$\\alpha=0.10$}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10} Calibration & Dis. & MRI & UCB / viol. & Dis. & MRI & UCB / viol. & Dis. & MRI & UCB / viol.", rows))

# ------------------------------------------------------------------ S1 synthetic
S6 = pd.read_csv(SYN6); NM = pd.read_csv(NMIN)
M6 = {"pareto": "Pareto testing", "train_ordered": "Train-ordered Pareto", "joint_path": "Joint path", "pareto_asym_0.05": "Pareto + under-triage 0.05", "train_ordered_asym_0.05": "Train-ordered + under-triage 0.05",
      "train_ordered_asym_0.02": "Train-ordered + under-triage 0.02"}
rows = []
for sc in S6.scenario.unique():
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{sc}}}}}\\\\")
    for m, mn in M6.items():
        r = [mn]
        for n in [100, 200, 500, 1000]:
            d = S6[(S6.scenario == sc) & (S6.method == m) & (S6.n_cal == n) & (S6.delta == 0.10)].iloc[0]
            r += [pc(d.viol_any), pc(d.rel_cost)]
        rows.append(" & ".join(r) + " \\\\")
write("tabS7", table("Small-sample efficiency and under-triage control (synthetic; true risks from 2,000,000 simulated patients; 1,000 calibration samples per cell; $\\tau=0.3$, $\\alpha=0.05$, $\\delta=0.10$). In scenario B the cognition stage under-estimates risk for high-risk patients, so disagreement concentrates among full-information positives. Viol.: \\% of samples whose policy violates either controlled risk; cost relative to the full panel. Train-ordered Pareto uses an independent training sample of $2n$ patients for the order. Results at $\\delta=0.05$ are in the code repository output (maximum violation 3.7\\%).",
                     "tab:s_syn6", "lcccccccc", " & \\multicolumn{2}{c}{$n=100$} & \\multicolumn{2}{c}{$n=200$} & \\multicolumn{2}{c}{$n=500$} & \\multicolumn{2}{c}{$n=1{,}000$}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9} Calibration & Viol. & Cost & Viol. & Cost & Viol. & Cost & Viol. & Cost", rows))
pv_ = NM.pivot(index="alpha", columns="delta", values="n_min")
rows = [f"{a:.2f} & " + " & ".join(str(int(pv_.loc[a, d])) for d in [0.10, 0.05, 0.01]) + " \\\\" for a in pv_.index]
write("tabS8", table("Minimum number of calibration patients (or, for the under-triage bound, of full-information positives) for any saving to be certified, reached only when no disagreement is observed: $n_{\\min}=\\lceil\\log\\delta/\\log(1-\\alpha)\\rceil$. Pareto testing tests on half of the calibration sample.",
                     "tab:s_nmin", "lccc", "$\\alpha$ & $\\delta=0.10$ & $\\delta=0.05$ & $\\delta=0.01$", rows, resize=False))
S = pd.read_csv(SYN)
MS = {"old_sequential": "Shared-sample stage-wise$^{\\dagger}$", "split_sequential": "Split stage-wise", "joint_diagonal": "Joint path", "pareto_joint": "Pareto testing", "pareto_asymmetric": "Pareto + under-triage"}
rows = []
for sc in S.scenario.unique():
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{sc}}}}}\\\\")
    for m, mn in MS.items():
        r = [mn]
        for n in [300, 600, 1200]:
            d = S[(S.scenario == sc) & (S.method == m) & (S.n_cal == n)].iloc[0]
            r += [pc(d.viol_overall), pc(d.rel_cost_mean)]
        rows.append(" & ".join(r) + " \\\\")
write("tabS1", table("Synthetic study (three-stage policy; population risks approximated by Monte Carlo in 400,000 simulated patients; 2,000 calibration samples per cell; $\\tau=0.3$, $\\alpha=0.05$, $\\delta=0.10$). Violation: \\% of calibration samples whose selected policy has true disagreement above $\\alpha$ (must be $\\le$10\\%). Cost: true expected cost relative to the full panel (cognition 0.1, MRI 1, biomarker 5). The under-triage constraint (0.10) was not binding in these scenarios. $^{\\dagger}$No finite-sample guarantee.",
                     "tab:s_syn", "lcccccc", " & \\multicolumn{2}{c}{$n=300$} & \\multicolumn{2}{c}{$n=600$} & \\multicolumn{2}{c}{$n=1{,}200$}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7} Calibration & Viol. & Cost & Viol. & Cost & Viol. & Cost", rows, resize=False))

# ------------------------------------------------------------------ S2 validity re-splits
rows = []
V["method"] = V.method.replace({"joint_diagonal": "joint path", "pareto": "Pareto testing", "train_ordered": "train-ordered", "crossfit_ordered": "cross-fitted order"})
for _, d in V[V.tau == 0.3].iterrows():
    rows.append(f"{POPN[d['pop']]} & {d.method.replace('_', ' ')} & {d.stages.replace('T3_any', 'biomarker').replace('T1', 'cognition').replace('T2', 'MRI')} & {d.tau:.1f} & {d.alpha:.2f} & {d.n_pool} & {pc(d.mean_test_disagree)} & {pc(d.test_half_exceed)} \\\\")
write("tabS2", table("Split-level empirical check, not a test of the population guarantee: 200 random 50/50 re-splits of the pooled held-out ADNI participants of repeat 1 (frozen model, so calibration and test halves are exchangeable); $\\tau=0.3$. Exceed: \\% of splits in which the disagreement in the test half exceeded $\\alpha$. The splits reuse the same participants and each test half is itself a finite sample, so this frequency mixes calibration error with test-half sampling noise; procedures that certify policies close to $\\alpha$ (training-split and cross-fitted orders) therefore exceed $\\alpha$ in the test half more often than their population violation. The guarantee rests on Supplementary Note~1; the synthetic studies, with population risks approximated by Monte Carlo, evaluate it directly (Tables~\\ref{tab:s_syn} and \\ref{tab:s_syn6}).",
                     "tab:s_valid", "lllccccc", "Population & Calibration & Stages & $\\tau$ & $\\alpha$ & $n$ pool & Mean disagree, \\% & Exceed, \\%", rows, size="\\scriptsize"))

# ------------------------------------------------------------------ S3 ablation
rows = []
AN = {"survformer": "SurvFormer (5 members)", "survformer_1seed": "Single member", "no_stage_mask": "No stage-structured masking", "no_missing_token": "No learned missing token",
      "mlp": "MLP, same head and training", "cox_unified": "One Cox model + missing indicators", "cox_stage": "Stage-specific Cox models"}
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for m, mn in AN.items():
        ci = cval("F", pop, m, "T2"); ce = cval("E", pop, m, "T2")
        a2 = AB[(AB["pop"] == pop) & (AB.model == m) & (AB.stages == "T1-T2")]
        a3 = AB[(AB["pop"] == pop) & (AB.model == m) & (AB.stages == "T1-T2-T3_any")]
        cn = cval("E", pop, m, "T2_noCDRFAQ")
        rows.append(f"{mn} & {ci} & {ce} & {cn} & {pc(a2.disagree.mean())} & {pc(a2.rel_cost.mean())} & {f3(a2.auroc.mean())} \\\\")
write("tabS3", table("Architecture ablation and classical models within the same framework. C: Harrell's C of the risk after MRI (internal mean (SD) over five repeats; external NACC). NACC no CDR/FAQ: external C after MRI without CDR-SB and FAQ. Policy: two-stage Learn-then-Test margin at $\\tau=0.3$, $\\alpha=0.05$ on the held-out ADNI test split, mean over repeats.",
                     "tab:s_abl", "lcccccc", " & \\multicolumn{3}{c}{C after MRI} & \\multicolumn{3}{c}{Two-stage policy}\\\\\\cmidrule(lr){2-4}\\cmidrule(lr){5-7} Model & Internal & NACC & NACC, no CDR/FAQ & Disagree, \\% & Cost, \\% & AUROC", rows))

# ------------------------------------------------------------------ S4 timing sensitivity
rows = []
TA = pd.read_csv(latest("exp96a_landmark/run_*/predictor_timing_audit.csv"))
TA["measure"] = TA.measure.replace({"mri_freesurfer_minus_mri_date": "FreeSurfer scan minus MRI date", "bl": "baseline visit", "csf": "CSF", "plasma": "plasma p-tau217", "mri": "MRI"}).str.replace("_", " ")
for _, d in TA.iterrows():
    rows.append(f"{d.cohort} & {d.measure} & {int(d.n):,} & {pc(d.share_after_bl)} & {d.median_days:.0f} & {d.max_days:.0f} \\\\")
write("tabS4", table("Timing of predictors relative to the clinical baseline visit (main windows). Share after: \\% of measurements taken after the baseline visit, which motivated the landmark design: time zero is the date of the last predictor, so every predictor precedes the start of follow-up. For ADNI MRI the date is the later of the MRI visit and the FreeSurfer-processed scan actually used; no processed scan post-dated its MRI visit (first row).",
                     "tab:s_timing", "llcccc", "Cohort & Measure & $n$ & Share after, \\% & Median days & Max days", rows, resize=False))

WR = {"main": latest("exp96c_metrics_policies/run_*/policies.csv")}
for w in ["30", "90", "180"]:
    WR[w] = latest(f"exp96c_metrics_policies_win{w}/run_*/policies.csv")
rows = []
for w, f in WR.items():
    Pw = pd.read_csv(f); Mw = pd.read_csv(f.replace("policies.csv", "prediction_metrics.csv"))
    for pop in ["MCI", "ALL"]:
        q = Pw[(Pw.design == "F") & (Pw["pop"] == pop) & (Pw.tau == 0.3) & (Pw.alpha == 0.05) & (Pw.stages == "T1-T2") & (Pw.method == "LTT")].iloc[0]
        tr = Pw[(Pw.design.isin(["E", "T"])) & (Pw.method.isin(["LTT_transferred", "pareto_transferred"])) & (Pw["pop"] == pop)]
        g = lambda des: Mw[(Mw.design == des) & (Mw["pop"] == pop) & (Mw.model == "survformer") & (Mw.stage == "T2")].harrell_c.iloc[0]
        rows.append(f"{'Main' if w == 'main' else w + ' days'} & {POPN[pop]} & {g('F'):.3f} & {g('T'):.3f} & {g('E'):.3f} & {pc(q.disagree)} & {pc(q.rel_cost)} & {int((tr.disagree > tr.alpha).sum())}/{len(tr)} \\\\")
write("tabS5", table("Sensitivity to the maximum gap between the clinical baseline and any predictor (30, 90 or 180 days for every measurement, one frozen-model repeat; main: windows of the primary analysis, five repeats). C after MRI; two-stage LTT policy at $\\tau=0.3$, $\\alpha=0.05$; transport: number of transferred settings (ADNI3 and NACC, all $\\tau$ and $\\alpha$) whose disagreement exceeded $\\alpha$.",
                     "tab:s_window", "llcccccc", "Window & Population & C internal & C ADNI3 & C NACC & Disagree, \\% & Cost, \\% & Transport exceed", rows))

# ------------------------------------------------------------------ S6 DCA + competing risk
rows = []
for des, nm in [("F", "Internal"), ("E", "NACC")]:
    for pop in ["MCI", "ALL"]:
        for pt in [0.1, 0.2, 0.3, 0.4]:
            d = DCA[(DCA.design == des) & (DCA["pop"] == pop) & (np.isclose(DCA.threshold, pt))]
            g = lambda m, s: d[(d.model == m) & (d.stage == s)].net_benefit.iloc[0]
            ta = d.treat_all.iloc[0]
            rows.append(f"{nm} & {POPN[pop]} & {pt:.1f} & {g('survformer', 'T1'):.3f} & {g('survformer', 'T2'):.3f} & {g('cox_stage', 'T2'):.3f} & {ta:.3f} \\\\")
cr = CR[CR.stage == "T2"]
crtxt = "; ".join(f"{POPN[r['pop']]}: {int(r.deaths_before_dementia)} deaths before dementia, 3-year cumulative incidence {r.cif_3y_aalen_johansen:.3f} (Aalen--Johansen) vs {r.one_minus_km_3y:.3f} (one minus Kaplan--Meier), O/E {r.oe_cif:.2f}" for _, r in cr.iterrows())
write("tabS6", table(f"Decision-curve analysis at 3 years (net benefit; repeat 1 for internal and external) for SurvFormer after cognition (T1) and after MRI (T2), stage-specific Cox after MRI, and treating everyone. Competing risk of death in NACC (SurvFormer after MRI): {crtxt}.",
                     "tab:s_dca", "llcccccc", "Design & Population & Threshold & SurvFormer T1 & SurvFormer T2 & Cox T2 & Treat all", rows, size="\\scriptsize"))
print("tables written to", OUT, "from", MAIN)

# ------------------------------------------------------------------ S9 harmonisation and fixed landmark
VAR = [("Main (within-cohort CN reference, data-driven landmark)", f"{MAIN}"),
       ("NACC reference: held-out 30\\% of NACC CN", os.path.dirname(latest("exp96c_metrics_policies_harm_subset/run_*/policies.csv"))),
       ("NACC reference: ADNI training CN (strict)", os.path.dirname(latest("exp96c_metrics_policies_harm_strict/run_*/policies.csv"))),
       ("Fixed landmark, baseline + 180 days", os.path.dirname(latest("exp96c_metrics_policies_fixlm180/run_*/policies.csv")))]
rows = []
for nm, d_ in VAR:
    Pv = pd.read_csv(f"{d_}/policies.csv"); Mv = pd.read_csv(f"{d_}/prediction_metrics.csv"); PRv = Pv
    for pop in ["MCI", "ALL"]:
        g = lambda des, col: Mv[(Mv.design == des) & (Mv["pop"] == pop) & (Mv.model == "survformer") & (Mv.stage == "T2")][col].iloc[0]
        tr = PRv[(PRv.design.isin(["E", "T"])) & (PRv.method.isin(["LTT_transferred", "pareto_transferred"])) & (PRv["pop"] == pop)]
        e05 = Pv[(Pv.design == "E") & (Pv["pop"] == pop) & (Pv.tau == 0.3) & (Pv.alpha == 0.05) & (Pv.method == "LTT_transferred")].iloc[0]
        e10 = Pv[(Pv.design == "E") & (Pv["pop"] == pop) & (Pv.tau == 0.3) & (Pv.alpha == 0.10) & (Pv.method == "LTT_transferred")].iloc[0]
        rows.append(f"{nm if pop == 'MCI' else ''} & {POPN[pop]} & {g('F', 'harrell_c'):.3f} & {g('E', 'harrell_c'):.3f} & {g('E', 'oe_ratio'):.2f} & {pc(e05.disagree)} & {pc(e10.disagree)} & {int((tr.disagree > tr.alpha).sum())}/{len(tr)} \\\\")
write("tabS9", table("Sensitivity of discrimination and transport to NACC MRI harmonisation and to a fixed landmark (one frozen-model repeat for the variants; five for the main analysis). C: Harrell's C after MRI; O/E: observed/expected 3-year risk in NACC; disagreement of margins transferred to NACC at $\\tau=0.3$; transport exceed: transferred settings (all $\\tau$, $\\alpha$, frozen models; ADNI3 included where available) with disagreement above $\\alpha$. The held-out NACC CN reference participants are excluded from evaluation.",
                     "tab:s_harm", "llcccccc", "Variant & Population & C internal & C NACC & O/E NACC & Dis. $\\alpha$=0.05 & Dis. $\\alpha$=0.10 & Transport exceed", rows))

# ------------------------------------------------------------------ S10 AD-specific dementia in NACC
rows = []
for pop in ["MCI", "ALL"]:
    for st in ["T1", "T2", "T2_noCDRFAQ"]:
        r = [POPN[pop] if st == "T1" else "", SN[st]]
        for des in ["E", "E_AD"]:
            for mdl in ["survformer", "cox_stage"]:
                d = M[(M.design == des) & (M["pop"] == pop) & (M.model == mdl) & (M.stage == st)]
                r.append(f"{d.harrell_c.iloc[0]:.3f}" if len(d) else "--")
        d = M[(M.design == "E_AD") & (M["pop"] == pop) & (M.model == "survformer") & (M.stage == st)]
        r += [f3(d.auc_3y.iloc[0]), f2(d.oe_ratio.iloc[0])] if len(d) else ["--", "--"]
        rows.append(" & ".join(r) + " \\\\")
pa = P[(P.design == "E") & (P.tau == 0.3) & (P.alpha == 0.05) & P.method.isin(["LTT_transferred_ADoutcome", "full_information_ADoutcome"])]
adtxt = "; ".join(f"{POPN[r['pop']]}, {'policy' if 'LTT' in r.method else 'full information'}: sensitivity {r.sens:.3f}, specificity {r.spec:.3f}, AUROC {r.auroc:.3f}" for _, r in pa.iterrows())
write("tabS10", table(f"NACC external validation with AD dementia as the outcome (non-AD dementia censored) next to all-cause dementia. Harrell's C of SurvFormer and stage-specific Cox, mean over five frozen models; AUC$_{{3y}}$ and O/E for SurvFormer, AD outcome. Transferred two-stage policy against observed 3-year AD dementia ($\\tau=0.3$, $\\alpha=0.05$): {adtxt}.",
                      "tab:s_ad", "llcccccc", " & & \\multicolumn{2}{c}{All-cause dementia} & \\multicolumn{2}{c}{AD dementia} & & \\\\\\cmidrule(lr){3-4}\\cmidrule(lr){5-6} Population & Stage & SurvFormer & Cox & SurvFormer & Cox & AUC$_{3y}$ & O/E", rows))
print("V6 extra tables written")

# ================================================================== V10 tables
OM = [("train_ordered", "Training-split order (main)"), ("crossfit_ordered", "Cross-fitted training order"), ("random_ordered_front", "Same candidates, random order"),
      ("random_ordered", "Whole grid, random order"), ("train_ordered_halftest", "Training order, half calibration set"), ("pareto", "Pareto testing (halves)"), ("joint_diagonal", "Joint path")]
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for m, mn in OM:
        r = [mn]
        for s_ in ["T1-T2-T3_any", "T1-T2-T3_plasma", "T1-T2-T3_pet", "T1-T2-T3_csf"]:
            d = P[(P.design == "F") & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == 0.05) & (P.stages == s_) & (P.method == m)]
            r += [pc(d.rel_cost.iloc[0]), pc(d.disagree_max.iloc[0])] if len(d) else ["--", "--"]
        rows.append(" & ".join(r) + " \\\\")
write("tabS11", table("Where the saving of train-ordered Pareto testing comes from (three-stage policy, held-out ADNI test split, $\\tau=0.3$, $\\alpha=0.05$, $\\delta=0.10$, mean over five repeats). Cost: \\% of the full-panel cost; Max: largest test-split disagreement over repeats (\\%). Cross-fitted order: candidates ordered on two-fold cross-fitted predictions for the training split, which removes in-sample optimism. Same candidates, random order: the training-split Pareto frontier tested in a fixed random order (seed independent of the data), which isolates the value of the order. Whole grid, random order: every candidate margin pair in a fixed random order. Training order, half calibration set: the main order tested on half of the calibration split, which isolates the value of testing on the whole calibration split. Every order is fixed before the calibration data are used, so every row carries the guarantee of Proposition~3; the rows differ only in cost.",
                      "tab:s_order", "lcccccccc", " & \\multicolumn{2}{c}{Any available} & \\multicolumn{2}{c}{Plasma} & \\multicolumn{2}{c}{Amyloid PET} & \\multicolumn{2}{c}{CSF}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9} Candidate order & Cost & Max & Cost & Max & Cost & Max & Cost & Max", rows))

rows = []
for des, dn in [("F", "Internal"), ("E", "NACC")]:
    for pop in ["MCI", "ALL"]:
        for st in ["T1_noCDRFAQ", "T2_noCDRFAQ", "T1_cogonly", "T2_cogonly"]:
            full = cval(des, pop, "survformer", st.split("_")[0])
            rows.append(f"{dn if (pop == 'MCI' and st == 'T1_noCDRFAQ') else ''} & {POPN[pop] if st == 'T1_noCDRFAQ' else ''} & {SN[st]} & {full} & {cval(des, pop, 'survformer', st)} & {cval(des, pop, 'survformer_masked', st)} & {cval(des, pop, 'cox_stage', st)} \\\\")
write("tabS12", table("Stages without the diagnostic-severity inputs. Harrell's C, mean (SD) over five repeats. Full inputs: the same stage with CDR-SB, FAQ and the MCI label. Trained without: a SurvFormer network trained from the start without the listed inputs (used in all other tables). Hidden at test: the full network with those inputs treated as missing at prediction. Cox: ridge Cox model fitted on the restricted inputs. Cognitive tests only also removes the MCI label (MMSE, MoCA, logical memory, Trail Making B and animal fluency remain).",
                      "tab:s_restr", "lllcccc", "Design & Population & Stage & Full inputs & Trained without & Hidden at test & Cox", rows))

PD = pd.read_csv(f"{MAIN}/policy_decision_curves.csv")
rows = []
for des, dn in [("F", "Internal"), ("E", "NACC")]:
    for pop in ["MCI", "ALL"]:
        for pt in [0.2, 0.3, 0.4]:
            d = PD[(PD.design == des) & (PD["pop"] == pop) & np.isclose(PD.threshold, pt)].set_index("strategy")
            g = lambda st_, c: f"{d.loc[st_, c]:.3f}"
            rows.append(f"{dn if (pop == 'MCI' and pt == 0.2) else ''} & {POPN[pop] if pt == 0.2 else ''} & {pt:.1f} & " + " & ".join(
                f"{g(st_, 'net_benefit')} / {g(st_, 'net_benefit_ipcw')} / {g(st_, 'net_benefit_ipcw_cond')}" for st_ in ["policy_alpha0.05", "cognition_only", "full_information"]) + " \\\\")
mx = float((PD.net_benefit_ipcw_cond - PD.net_benefit).abs().max())
write("tabS13", table(f"Net benefit at 3 years of the two-stage policy (margins certified at $\\alpha=0.05$ with $\\tau$ equal to the threshold) and of the cognition-only and full-information decisions, under three treatments of censoring: Kaplan--Meier among decision-positives / inverse probability of censoring weights from the marginal Kaplan--Meier censoring distribution / conditional weights from a Cox model of censoring on the stage-1 and stage-2 risks (and diagnosis in CN + MCI). Each assumes censoring independent of conversion given the variables it uses. Largest absolute difference between the first and third estimates over all thresholds, designs and strategies: {mx:.3f}. Mean over five repeats.",
                      "tab:s_dca_ipcw", "lllccc", "Design & Population & Threshold & Policy & Cognition only & Full information", rows, size="\\scriptsize"))

rows = []
for pop in ["MCI", "ALL"]:
    for a in [0.02, 0.05, 0.10]:
        d = P[(P.design == "F") & (P["pop"] == pop) & (P.tau == 0.3) & (P.alpha == a) & (P.stages == "T1-T2") & (P.method == "LTT")].iloc[0]
        q = d.acq_stage2
        rows.append(f"{POPN[pop] if a == 0.02 else ''} & {a:.2f} & {pc(q)} & " + " & ".join(pc((1 + r * q) / (1 + r)) for r in [5, 10, 20]) + " \\\\")
write("tabS14", table("Two-stage cost under other price ratios. Certified margins and MRI acquisition do not depend on prices; the expected cost relative to universal MRI is $(1+rq)/(1+r)$, where $q$ is the MRI acquisition rate and $r$ the ratio of the MRI cost to the cognitive-assessment cost ($r=10$ in the main analysis). Held-out ADNI test split, $\\tau=0.3$, mean over five repeats. Costs are relative units, not prices.",
                      "tab:s_price", "lccccc", "Population & $\\alpha$ & MRI, \\% & $r=5$ & $r=10$ & $r=20$", rows, resize=False))
print("V10 tables written")

# ================================================================== V11 tables (fourth review)
V11R = lambda f: pd.read_csv(f"{MAIN}/v11_{f}.csv")
BN = {"T1-T2-T3_any": "Any", "T1-T2-T3_plasma": "Plasma", "T1-T2-T3_pet": "PET", "T1-T2-T3_csf": "CSF"}
MS = [("train_ordered", "TO"), ("joint_diagonal", "JP"), ("pareto", "PT")]
CS = V11R("cost_sensitivity_3stage")
SCN = [("base", "Main (MRI 1, plasma 0.3, CSF 1.5, PET 5)"), ("PET 2.0", "PET 2.0"), ("CSF 0.5, PET 2.0", "CSF 0.5, PET 2.0"), ("plasma 0.1", "Plasma 0.1"), ("MRI 2.0", "MRI 2.0")]
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for sc, sn in SCN:
        r = [sn]
        for b in BN:
            d = CS[(CS.cost_scenario == sc) & (CS["pop"] == pop) & (CS.stages == b)].groupby("method").rel_cost.mean()
            r.append(" / ".join(pc(d[m]) if m in d else "--" for m, _ in MS) if len(d) else "--")
        rows.append(" & ".join(r) + " \\\\")
mxd = CS[CS.method == "train_ordered"].disagree.max()
write("tabS15", table(f"Three-stage cost under other price ratios (cognition 0.1 throughout; other costs as in the main analysis unless stated). Cost, \\% of the full-panel cost under the same prices, for train-ordered Pareto testing / joint path / Pareto testing on halves; held-out ADNI test split, $\\tau=0.3$, $\\alpha=0.05$, mean over five repeats. Prices change the candidate frontier and therefore the certified policy. Largest test-split disagreement of a train-ordered policy over all scenarios and repeats: {pc(mxd)}\\%. Pareto testing uses random halves generated separately for this analysis, so its values differ from Table~\\ref{{tab:three}}.",
                      "tab:s_cost3", "lcccc", "Price scenario & Any & Plasma & Amyloid PET & CSF", rows))

TB = V11R("topt_by_model"); MN_ = {"survformer": "SurvFormer", "mlp": "MLP", "cox_stage": "Stage-specific Cox"}
rows = []
for pop in ["MCI", "ALL"]:
    rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{POPN[pop]}}}}}\\\\")
    for mdl, mn in MN_.items():
        r = [mn]
        for b in BN:
            d = TB[(TB.model == mdl) & (TB["pop"] == pop) & (TB.stages == b)].groupby("method").rel_cost.mean()
            r.append(" / ".join(pc(d[m]) if m in d else "--" for m in ["train_ordered", "random_ordered_front", "joint_diagonal", "pareto"]) if len(d) else "--")
        rows.append(" & ".join(r) + " \\\\")
write("tabS16", table(f"Train-ordered Pareto testing with other stage-wise risk models. Cost, \\% of the full-panel cost, for training order / same candidates in random order / joint path / Pareto testing on halves; each model supplies its own training-split order and calibration risks. Held-out ADNI test split, $\\tau=0.3$, $\\alpha=0.05$, mean over five repeats. Largest test-split disagreement of a train-ordered policy: SurvFormer {pc(TB[(TB.model=='survformer')&(TB.method=='train_ordered')].disagree.max())}\\%, MLP {pc(TB[(TB.model=='mlp')&(TB.method=='train_ordered')].disagree.max())}\\%, Cox {pc(TB[(TB.model=='cox_stage')&(TB.method=='train_ordered')].disagree.max())}\\%.",
                      "tab:s_models", "lcccc", "Risk model & Any & Plasma & Amyloid PET & CSF", rows, size="\\scriptsize"))

NB = V11R("net_benefit_bootstrap"); rows = []
for des, dn in [("F", "Internal"), ("E", "NACC")]:
    for pop in ["MCI", "ALL"]:
        for _, d in NB[(NB.design == des) & (NB["pop"] == pop)].iterrows():
            rows.append(f"{dn if (pop == 'MCI' and d.threshold == 0.2) else ''} & {POPN[pop] if d.threshold == 0.2 else ''} & {d.threshold:.1f} & {d.nb_policy:.3f} & {d.diff_vs_full:+.3f} ({d.lo_vs_full:+.3f} to {d.hi_vs_full:+.3f}) & {d.diff_vs_cognition:+.3f} ({d.lo_vs_cognition:+.3f} to {d.hi_vs_cognition:+.3f}) \\\\")
write("tabS17", table("Net benefit of the certified two-stage policy at 3 years and its differences from universal MRI (full information) and from cognition alone, with 95\\% intervals from a participant-cluster bootstrap (1,000 resamples of participants; a resampled participant brings every repeat in which he or she was a test participant, so repeated appearances are not treated as independent). Margins certified at $\\alpha=0.05$ with $\\tau$ equal to the threshold; Kaplan--Meier event rates among decision-positives; mean over five repeats (ADNI) or five frozen models (NACC).",
                      "tab:s_nbboot", "lllccc", "Design & Population & Threshold & Policy NB & Policy $-$ universal MRI & Policy $-$ cognition only", rows))

RC = V11R("nacc_local_recalibration_effect"); rows = []
VN_ = [("transferred, original risk", "ADNI margins, original risk"), ("local margins, original risk", "Local margins, original risk"), ("local margins, recalibrated risk", "Local margins, recalibrated risk")]
for pop in ["MCI", "ALL"]:
    for v, vn in VN_:
        d = RC[(RC["pop"] == pop) & (RC.variant == v)].iloc[0]
        rows.append(f"{POPN[pop] if v.startswith('transferred') else ''} & {vn} & {pc(d.expected)} / {pc(d.observed)} & {f2(d.cal_int_ipcw)} & {f2(d.cal_slope_ipcw)} & {f3(d.brier3_ipcw)} & {d.nb:.3f} & {pc(d.sens)} / {pc(d.spec)} & {pc(d.disagree)} & {pc(d.acq_stage2)} \\\\")
write("tabS18", table("NACC: effect of local, label-free calibration and of intercept recalibration (fitted on 10\\% of NACC with Kaplan--Meier conversion; margins on another 10\\%; evaluation on the remaining 80\\%; 200 random splits; frozen ADNI model of repeat 1; $\\tau=0.3$, $\\alpha=0.05$). Expected / observed: mean predicted and Kaplan--Meier 3-year risk after MRI; intercept and slope: IPCW calibration in the large and slope; Brier: IPCW Brier score at 3 years; NB: net benefit at threshold 0.3; sensitivity / specificity of the final decision for 3-year conversion; disagreement with the full-information decision; MRI: share acquiring MRI. Recalibration fits one intercept, so it leaves the slope and ranking unchanged.",
                      "tab:s_recal", "llcccccccc", "Population & Variant & Exp./Obs., \\% & Intercept & Slope & Brier & NB & Sens./Spec., \\% & Disagree, \\% & MRI, \\%", rows, size="\\scriptsize"))

DS = V11R("delta_sensitivity"); rows = []
for pop in ["MCI", "ALL"]:
    for st_, mth in [("T1-T2", "LTT"), ("T1-T2-T3_any", "train_ordered")]:
        for a in [0.02, 0.05, 0.10]:
            g = DS[(DS["pop"] == pop) & (DS.stages == st_) & (DS.alpha == a)].groupby("delta")
            m_ = g[["disagree", "rel_cost"]].mean(); mx = g.disagree.max()
            rows.append(f"{POPN[pop] if (st_ == 'T1-T2' and a == 0.02) else ''} & {'Two stages' if st_ == 'T1-T2' else 'Three stages, any biomarker'} & {a:.2f} & {pc(m_.loc[0.10, 'rel_cost'])} & {pc(m_.loc[0.05, 'rel_cost'])} & {pc(m_.loc[0.10, 'disagree'])} / {pc(mx.loc[0.10])} & {pc(m_.loc[0.05, 'disagree'])} / {pc(mx.loc[0.05])} \\\\")
write("tabS19", table("Certification confidence: $\\delta=0.10$ (90\\%, main analysis) versus $\\delta=0.05$ (95\\%). Cost, \\% of universal MRI (two stages) or of the full panel (three stages); disagreement: mean / maximum over five repeats. Held-out ADNI test split, $\\tau=0.3$.",
                      "tab:s_delta", "llccccc", "Population & Policy & $\\alpha$ & Cost, $\\delta=0.10$ & Cost, $\\delta=0.05$ & Disagree, $\\delta=0.10$ & Disagree, $\\delta=0.05$", rows))

NSD = latest("exp96c_metrics_policies_nostrat/run_*/policies.csv").rsplit("/", 1)[0]
PN = pd.read_csv(f"{NSD}/policies.csv"); MNs = pd.read_csv(f"{NSD}/prediction_metrics.csv"); MSs = pd.read_csv(f"{MAIN}/prediction_metrics.csv")
rows = []
for pop in ["MCI", "ALL"]:
    for st_, mth, lab in [("T1-T2", "LTT", "Two stages"), ("T1-T2-T3_any", "train_ordered", "Three stages, train-ordered"), ("T1-T2-T3_any", "pareto", "Three stages, Pareto testing")]:
        r = [POPN[pop] if st_ == "T1-T2" else "", lab]
        for X in (P, PN):
            d = X[(X.design == "F") & (X["pop"] == pop) & (X.tau == 0.3) & (X.alpha == 0.05) & (X.stages == st_) & (X.method == mth)].iloc[0]
            r += [f"{pc(d.disagree)} / {pc(d.disagree_max)}", f"{pc(d.rel_cost)} ({pc(d.rel_cost_min)}--{pc(d.rel_cost_max)})"]
        rows.append(" & ".join(r) + " \\\\")
cS = lambda M, des, pop: f"{M[(M.design == des) & (M['pop'] == pop) & (M.model == 'survformer') & (M.stage == 'T2')].harrell_c.iloc[0]:.3f}"
fN = PN[(PN.design == "F") & (PN.method == "LTT") & (PN.stages == "T1-T2")]; eN = PN[(PN.design == "E") & (PN.method == "LTT_transferred")]
write("tabS20", table(f"Simple random (unstratified) train/calibration/test splits versus splits stratified by diagnosis and conversion. Disagreement: mean / maximum over five repeats, \\%; cost: mean (range), \\%; $\\tau=0.3$, $\\alpha=0.05$. With unstratified splits the mean disagreement stayed below $\\alpha$ in all {len(fN)} two-stage settings and the transferred margins exceeded $\\alpha$ in NACC in {(eN.disagree > eN.alpha).sum()} of {len(eN)}; SurvFormer C after MRI was {cS(MNs, 'F', 'MCI')} (stratified {cS(MSs, 'F', 'MCI')}) in ADNI MCI and {cS(MNs, 'E', 'MCI')} ({cS(MSs, 'E', 'MCI')}) in NACC MCI.",
                      "tab:s_nostrat", "llcccc", "Population & Policy & Stratified: disagree & Stratified: cost & Unstratified: disagree & Unstratified: cost", rows))
print("V11 tables written")

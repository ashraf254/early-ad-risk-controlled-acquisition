"""Generates every manuscript table from the aggregate CSVs of Exp 88-95 (no number typed by hand)."""
import sys, glob, os
import pandas as pd, numpy as np
RES = sys.argv[1] if len(sys.argv) > 1 else "results"          # project results folder
OUTDIR = sys.argv[2] if len(sys.argv) > 2 else "manuscript/tables"
os.makedirs(OUTDIR, exist_ok=True)


def latest(exp, fname):
    runs = sorted(glob.glob(os.path.join(RES, exp, "run_*", fname)))
    if not runs:
        raise FileNotFoundError(f"{exp}/{fname}: run the experiment first")
    return runs[-1]
t1 = pd.read_csv(latest("exp94_table1_calibration", "table1_baseline_characteristics.csv"))
b89 = pd.read_csv(latest("exp89_harmonized_baselines", "baseline_metrics.csv"))
d90 = pd.read_csv(latest("exp90_deep_survival_final", "deep_metrics.csv"))
a91 = pd.read_csv(latest("exp91_risk_controlled_acquisition", "acquisition_policies.csv"))
tp = pd.read_csv(latest("exp92_transport_certification", "transport_policies.csv"))
dr = pd.read_csv(latest("exp92_transport_certification", "density_ratio_diagnostics.csv"))
au = pd.read_csv(latest("exp92_transport_certification", "label_free_audit.csv"))
cs = pd.read_csv(latest("exp92_transport_certification", "cost_sensitivity.csv"))
vo = pd.read_csv(latest("exp93_voi_comparison", "voi_comparison.csv"))
cal = pd.read_csv(latest("exp94_table1_calibration", "calibration_summary.csv"))
g95 = pd.read_csv(latest("exp95_guarantee_validity", "guarantee_validity.csv"))
f3 = lambda v: "--" if pd.isna(v) else f"{v:.3f}"
f2 = lambda v: "--" if pd.isna(v) else f"{v:.2f}"
f1 = lambda v: "--" if pd.isna(v) else f"{v:.1f}"
pc = lambda v: "--" if pd.isna(v) else f"{100 * v:.1f}"
def save(name, lines): open(os.path.join(OUTDIR, f"{name}.tex"), "w").write("\n".join(lines).replace("\\begin{table}[t]", "\\begin{table}[!htbp]") + "\n")

# ---------------- Table 1
c = {(r.cohort, r.group): r for r in t1.itertuples()}
cols = [("ADNI", "CN"), ("ADNI", "MCI"), ("NACC", "CN"), ("NACC", "MCI")]
rowsdef = [("Participants, n", "n"), ("Age, years, mean (SD)", "age"), ("Female, \\%", "female_pct"), ("Education, years", "educ"),
           ("APOE $\\varepsilon$4 carriers, \\%", "e4_carrier_pct"), ("MMSE", "mmse"), ("MoCA", "moca"), ("CDR-SB", "cdrsb"), ("FAQ", "faq"),
           ("Follow-up, years, median", "followup_median_y"), ("Dementia events, n", "dementia_events"),
           ("3-year converters / evaluable", "conv3y"), ("Kaplan--Meier 3-year conversion, \\%", "km_3y_pct"),
           ("Amyloid PET at baseline, \\%", "amyloid_pet_pct"), ("CSF at baseline, \\%", "csf_pct"), ("Plasma p-tau217 at baseline, \\%", "plasma_pct")]
L = ["\\begin{table}[t]\\centering\\small", "\\caption{Baseline characteristics. Every participant had a FreeSurfer MRI within 90 days (ADNI) or 365 days (NACC) of the baseline visit. Values are mean (SD) unless stated. Biomarkers were not available in NACC. MoCA was administered in a subset (ADNI2 onwards; NACC UDS3 onwards).}\\label{tab:t1}",
     "\\begin{tabular}{lcccc}\\toprule", " & \\multicolumn{2}{c}{ADNI (development)} & \\multicolumn{2}{c}{NACC (external)}\\\\\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
     " & CN & MCI & CN & MCI\\\\\\midrule"]
for lab, k in rowsdef:
    vals = []
    for cc in cols:
        v = getattr(c[cc], k, np.nan)
        vals.append("--" if (isinstance(v, float) and np.isnan(v)) else str(v))
    L.append(lab + " & " + " & ".join(vals) + "\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tab1", L)

# ---------------- Table 2: discrimination, SurvFormer vs best stage-specific classical model
tiers = [("T1_cognition", "T1_cognition", "Cognition (T1)"), ("T1_cognition_noCDRFAQ", "T1_noCDRFAQ", "T1 without CDR-SB, FAQ"),
         ("T2_mri", "T2_mri", "+ MRI (T2)"), ("T3_biomarkers", "T3_biomarkers", "+ biomarkers (T3)")]
des = [("A_cv", "ADNI", "ADNI, 5-fold CV"), ("B_temporal", "ADNI3", "ADNI3, temporal"), ("C_external", "NACC", "NACC, external"), ("C_external", "NACC_ADdementia", "NACC, AD dementia")]
b = b89[b89.task == "survival"]
L = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Harrell's C-index for time to dementia. SurvFormer is one network evaluated at every stage by masking the groups not yet acquired; the comparator is the best of Cox, random survival forest and gradient-boosted survival trained separately for each stage (model in brackets: C Cox, R RSF, G gradient boosting). Cross-validation values are means (SD across folds) over 15 (classical, 3 repeats) or 5 (SurvFormer) folds; temporal and external values carry bootstrap 95\\% intervals. Biomarkers were not available in NACC.}\\label{tab:disc}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{llcccccccc}\\toprule",
     " & & \\multicolumn{4}{c}{CN + MCI} & \\multicolumn{4}{c}{MCI}\\\\\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
     "Design & Stage & " + " & ".join(["SurvFormer", "Classical"] * 2) + " & " + " & ".join(["SurvFormer", "Classical"] * 0) + "\\\\"]
L[-1] = "Design & Stage & SurvFormer & SD / 95\\% CI & Classical & SD / 95\\% CI & SurvFormer & SD / 95\\% CI & Classical & SD / 95\\% CI\\\\\\midrule"
ab = {"Cox": "C", "RSF": "R", "GBSurv": "G"}
for dd, test, dlab in des:
    first = True
    for t90, t89, tlab in tiers:
        cells = []
        if dd == "C_external" and t90 == "T3_biomarkers":
            continue
        for pop in ["ALL", "MCI"]:
            s = d90[(d90.design == dd) & (d90.test == test) & (d90["pop"] == pop) & (d90.tier == t90)]
            k = b[(b.design == dd) & (b.test == test) & (b["pop"] == pop) & (b.tier == t89)]
            if len(s) == 0 or len(k) == 0:
                cells += ["--"] * 4; continue
            s = s.iloc[0]; kb = k.loc[k.harrell_c.idxmax()]
            ci = lambda lo, hi: "--" if pd.isna(lo) else f"{lo:.3f}--{hi:.3f}"
            if dd == "A_cv":
                sd = lambda v: "--" if pd.isna(v) else f"SD {v:.3f}"
                cells += [f3(s.harrell_c), sd(s.get("harrell_c_std")), f"{kb.harrell_c:.3f} ({ab[kb.model]})", sd(kb.get("harrell_c_std"))]
            else:
                cells += [f3(s.harrell_c), ci(s.get("harrell_c_lo"), s.get("harrell_c_hi")), f"{kb.harrell_c:.3f} ({ab[kb.model]})", ci(kb.get("harrell_c_lo"), kb.get("harrell_c_hi"))]
        L.append((dlab if first else "") + " & " + tlab + " & " + " & ".join(cells) + "\\\\"); first = False
    L.append("\\midrule")
L[-1] = "\\bottomrule"; L.append("\\end{tabular}}\\end{table}"); save("tab2", L)

# ---------------- Table 3: calibration of 3-year conversion in NACC (slope) and decile ECE
L = ["\\begin{table}[t]\\centering\\small", "\\caption{Calibration of predicted 3-year conversion in the external NACC cohort (participants followed 3 years or converted). Calibration slope from logistic recalibration (ideal 1); ECE: decile expected calibration error against Kaplan--Meier conversion (SurvFormer only).}\\label{tab:cal}",
     "\\begin{tabular}{lllccc}\\toprule", "Population & Stage & Outcome & SurvFormer slope & LR slope & XGBoost slope\\\\\\midrule"]
bb = b89[(b89.task == "conv3y") & (b89.design == "C_external")]
for pop in ["ALL", "MCI"]:
    for t90, t89, tlab in tiers[:3]:
        for test, olab in [("NACC", "any dementia"), ("NACC_ADdementia", "AD dementia")]:
            s = d90[(d90.design == "C_external") & (d90.test == test) & (d90["pop"] == pop) & (d90.tier == t90)].iloc[0]
            lr = bb[(bb.test == test) & (bb["pop"] == pop) & (bb.tier == t89) & (bb.model == "LR")].cal_slope.iloc[0]
            xg = bb[(bb.test == test) & (bb["pop"] == pop) & (bb.tier == t89) & (bb.model == "XGB")].cal_slope.iloc[0]
            L.append(f"{'CN + MCI' if pop == 'ALL' else 'MCI'} & {tlab} & {olab} & {f2(s.conv3y_cal_slope)} & {f2(lr)} & {f2(xg)}\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tab3", L)

# ---------------- Table 4: internal policies
M = [("LTT", "Learn-then-Test margin"), ("band_heuristic", "Fixed band 0.10 (no guarantee)"), ("random_matched", "Random, same rates"), ("first_stage_only", "Cognition only"), ("full_panel", "Full panel")]
L = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Sequential acquisition in ADNI (out-of-fold risks; 200 random 50/50 calibration--test splits; threshold $\\tau=0.3$, $\\alpha=0.05$, $\\delta=0.10$). Disagreement: share of test patients whose decision differs from the full-panel decision. Violation: share of splits in which the test-half disagreement exceeded $\\alpha$ (in brackets for Learn-then-Test: share in which the disagreement on the whole out-of-fold pool exceeded $\\alpha$, 500 splits, Exp~95). Cost relative to the full panel with cognition 0.1, MRI 1 and biomarker 5. Sensitivity, specificity, AUROC and missed converters per 100 refer to observed conversion within 3 years.}\\label{tab:policy}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lllccccccccc}\\toprule",
     "Population & Stages & Policy & Disagree & Violation & MRI & Biomarker & Cost & Se & Sp & AUROC & Missed/100\\\\\\midrule"]
for pop in ["ALL", "MCI"]:
    for stg, slab, glab in [("T1-T2-T3 (biomarker available)", "T1-T2-T3", "T1-T2-T3"), ("T1-T2", "T1-T2", "T1-T2")]:
        first = True
        for m, mlab in M:
            r = a91[(a91["pop"] == pop) & (a91.stages == stg) & (a91.tau == 0.3) & (a91.alpha == 0.05) & (a91.method == m)].iloc[0]
            v = f2(r.violation_rate) if not pd.isna(r.violation_rate) else "--"
            if m == "LTT":
                g = g95[(g95["pop"] == pop) & (g95.stages == glab) & (g95.tau == 0.3) & (g95.alpha == 0.05)].iloc[0]
                v += f" ({g.viol_pool:.3f})"
            n = int(r.n)
            L.append((f"{'CN + MCI' if pop == 'ALL' else 'MCI'} & {slab} (n = {n})" if first else " & ") + f" & {mlab} & {f3(r.disagree)} & {v} & {pc(r.acq_T2)} & {pc(r.get('acq_T3'))} & {pc(r.rel_cost)} & {f3(r.sens)} & {f3(r.spec)} & {f3(r.auroc)} & {f1(r.missed_per100)}\\\\")
            first = False
        L.append("\\midrule")
L[-1] = "\\bottomrule"; L.append("\\end{tabular}}\\end{table}"); save("tab4", L)

# ---------------- Table 5: transport (temporal + NACC)
L = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Transport of the two-stage policy (cognition, then MRI; $\\tau=0.3$). Transferred: margins calibrated on ADNI out-of-fold risks. Weighted: calibrated on ADNI with NACC/ADNI density-ratio weights estimated from the stage-1 features (cross-fitted logistic regression or gradient boosting; effective sample size in brackets). Local: label-free calibration on a random 20\\% of NACC, evaluated on the remaining 80\\% (mean of 200 splits). Values above $\\alpha$ in bold.}\\label{tab:transport}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{llllccccccc}\\toprule",
     "Test cohort & Population & $\\alpha$ & Calibration & Disagree & MRI, \\% & Cost, \\% & Se & Sp & AUROC & Missed/100\\\\\\midrule"]
bold = lambda v, a: f"\\textbf{{{v:.3f}}}" if v > a else f"{v:.3f}"
for pop in ["ALL", "MCI"]:
    for al in [0.05, 0.10]:
        r = a91[(a91.setting == "B_temporal") & (a91["pop"] == pop) & (a91.tau == 0.3) & (a91.alpha == al) & (a91.method == "LTT_transferred")].iloc[0]
        L.append(f"ADNI3 (temporal) & {'CN + MCI' if pop == 'ALL' else 'MCI'} & {al:g} & transferred & {bold(r.disagree, al)} & {pc(r.acq_T2)} & {pc(r.rel_cost)} & {f3(r.sens)} & {f3(r.spec)} & {f3(r.auroc)} & {f1(r.missed_per100)}\\\\")
L.append("\\midrule")
for pop in ["ALL", "MCI"]:
    for al in [0.05, 0.10]:
        for m, mlab in [("transferred_ADNI", "transferred"), ("weighted_logistic", "weighted, logistic"), ("weighted_boosting", "weighted, boosting"), ("local_20pct", "local 20\\%")]:
            r = tp[(tp["pop"] == pop) & (tp.alpha == al) & (tp.method == m)].iloc[0]
            lab = mlab + (f" ({r.ess:.0f})" if m.startswith("weighted") else "")
            cost = (0.1 + r.acq_T2) / 1.1
            L.append(f"NACC (external) & {'CN + MCI' if pop == 'ALL' else 'MCI'} & {al:g} & {lab} & {bold(r.disagree, al)} & {pc(r.acq_T2)} & {pc(cost)} & {f3(r.sens)} & {f3(r.spec)} & {f3(r.auroc)} & {f1(r.missed_per100)}\\\\")
        r = a91[(a91.setting == "C_external") & (a91["pop"] == pop) & (a91.tau == 0.3) & (a91.alpha == al) & (a91.method == "full_panel")].iloc[0]
        L.append(f" & & & full panel & 0.000 & 100.0 & 100.0 & {f3(r.sens)} & {f3(r.spec)} & {f3(r.auroc)} & {f1(r.missed_per100)}\\\\")
L += ["\\bottomrule\\end{tabular}}\\end{table}"]; save("tab5", L)

# ---------------- Table 6: VoI comparison
L = ["\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\caption{Value-of-information (VoI) acquisition versus Learn-then-Test (two-stage policy, $\\tau=0.3$, $\\alpha=0.05$). VoI score: a logistic model predicting from stage-1 information whether MRI would change the decision. VoI 20\\%: acquisition saved for the 20\\% lowest scores (the operating point reported by the ML4H 2025 two-stage framework); VoI matched: same acquisition rate as the margin policy; LTT-VoI: Learn-then-Test applied to the VoI score threshold. ADNI: mean over 200 calibration--test splits; NACC: calibrated on ADNI.}\\label{tab:voi}",
     "\\resizebox{\\linewidth}{!}{\\begin{tabular}{lllcccccccc}\\toprule",
     "Setting & Population & Policy & Disagree & Violation & MRI, \\% & Cost, \\% & Se & Sp & AUROC & Missed/100\\\\\\midrule"]
ML = [("LTT_margin", "LTT margin"), ("LTT_VoI", "LTT-VoI"), ("VoI_matched", "VoI matched"), ("VoI_20pct", "VoI 20\\%"), ("full_panel", "Full panel")]
for st, slab in [("A_internal", "ADNI"), ("C_external", "NACC")]:
    for pop in ["ALL", "MCI"]:
        for m, mlab in ML:
            q = vo[(vo.setting == st) & (vo["pop"] == pop) & (vo.method == m)]
            if not len(q):
                continue
            r = q.iloc[0]
            L.append(f"{slab} & {'CN + MCI' if pop == 'ALL' else 'MCI'} & {mlab} & {f3(r.disagree)} & {f2(r.violation_rate) if not pd.isna(r.violation_rate) else '--'} & {pc(r.acq_T2)} & {pc(r.rel_cost)} & {f3(r.sens)} & {f3(r.spec)} & {f3(r.auroc)} & {f1(r.missed_per100)}\\\\")
        L.append("\\midrule")
L[-1] = "\\bottomrule"; L.append("\\end{tabular}}\\end{table}"); save("tab6", L)

# ---------------- Supplementary S1: tau sensitivity (internal, alpha 0.05)
L = ["\\begin{table}[H]\\centering\\scriptsize", "\\caption{Supplementary. Sensitivity of the Learn-then-Test policy to the decision threshold $\\tau$ ($\\alpha=0.05$; ADNI internal and NACC external).}\\label{tab:s_tau}",
     "\\begin{tabular}{lllcccccc}\\toprule", "Setting & Population & Stages & $\\tau$ & Disagree & MRI, \\% & Biomarker, \\% & Cost, \\% & Pool violation\\\\\\midrule"]
for pop in ["ALL", "MCI"]:
    for stg, glab in [("T1-T2-T3 (biomarker available)", "T1-T2-T3"), ("T1-T2", "T1-T2")]:
        for tau in [0.2, 0.3, 0.5]:
            r = a91[(a91.setting == "A_internal") & (a91["pop"] == pop) & (a91.stages == stg) & (a91.tau == tau) & (a91.alpha == 0.05) & (a91.method == "LTT")].iloc[0]
            g = g95[(g95["pop"] == pop) & (g95.stages == glab) & (g95.tau == tau) & (g95.alpha == 0.05)].iloc[0]
            L.append(f"ADNI & {'CN + MCI' if pop == 'ALL' else 'MCI'} & {glab} & {tau:g} & {f3(r.disagree)} & {pc(r.acq_T2)} & {pc(r.get('acq_T3'))} & {pc(r.rel_cost)} & {g.viol_pool:.3f}\\\\")
for pop in ["ALL", "MCI"]:
    for tau in [0.2, 0.3, 0.5]:
        for m, mlab in [("LTT_transferred", "transferred"), ("LTT_weighted", "risk-weighted"), ("LTT_local20pct", "local 20\\%")]:
            r = a91[(a91.setting == "C_external") & (a91["pop"] == pop) & (a91.tau == tau) & (a91.alpha == 0.05) & (a91.method == m)].iloc[0]
            L.append(f"NACC, {mlab} & {'CN + MCI' if pop == 'ALL' else 'MCI'} & T1-T2 & {tau:g} & {bold(r.disagree, 0.05)} & {pc(r.acq_T2)} & -- & {pc(r.rel_cost)} & --\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tabS1", L)

# ---------------- S2 cost sensitivity
L = ["\\begin{table}[H]\\centering\\scriptsize", "\\caption{Supplementary. Relative cost of the three-stage Learn-then-Test policy under MRI:biomarker cost ratios of 1:3, 1:5 and 1:10 (cognition 0.1; ADNI, $\\tau=0.3$).}\\label{tab:s_cost}",
     "\\begin{tabular}{llcccccc}\\toprule", "Population & $\\alpha$ & MRI, \\% & Biomarker, \\% & 1:3 & 1:5 & 1:10\\\\\\midrule"]
for pop in ["ALL", "MCI"]:
    for al in [0.02, 0.05, 0.10]:
        r = cs[(cs["pop"] == pop) & (cs.alpha == al) & (cs.method == "LTT")].iloc[0]
        L.append(f"{'CN + MCI' if pop == 'ALL' else 'MCI'} & {al:g} & {pc(r.acq_T2)} & {pc(r.acq_T3)} & {pc(r.rel_cost_1to3)} & {pc(r.rel_cost_1to5)} & {pc(r.rel_cost_1to10)}\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tabS2", L)

# ---------------- S3 audit and density-ratio diagnostics
L = ["\\begin{table}[H]\\centering\\scriptsize", "\\caption{Supplementary. Label-free audit of the transferred margin: share of 200 random audits of $n$ participants with MRI in which an exact one-sided binomial test (level 0.05) flagged the margin, in NACC and in held-out ADNI; and density-ratio diagnostics (domain AUROC of the NACC-vs-ADNI classifier on stage-1 features; weighted prediction of the NACC disagreement at the transferred margin against the realised value).}\\label{tab:s_audit}",
     "\\begin{tabular}{llccccc}\\toprule", "Population & $\\alpha$ & $n$ = 25 & 50 & 100 & 200 & 400\\\\\\midrule"]
for pop in ["ALL", "MCI"]:
    for al in [0.05, 0.10]:
        for coh in ["NACC", "ADNI_heldout"]:
            s = au[(au["pop"] == pop) & (au.alpha == al) & (au.cohort == coh)].set_index("n_audit").reject_rate
            L.append(f"{'CN + MCI' if pop == 'ALL' else 'MCI'}, {coh.replace('_heldout', ' held-out')} & {al:g} & " + " & ".join(f2(s.get(n, np.nan)) for n in [25, 50, 100, 200, 400]) + "\\\\")
L += ["\\midrule", "Population & $\\alpha$ & Weights & Domain AUROC & ESS & Weighted predicted & Realised (unweighted ADNI)\\\\\\midrule"]
for r in dr.itertuples():
    L.append(f"{'CN + MCI' if r.pop == 'ALL' else 'MCI'} & {r.alpha:g} & {r.weights} & {r.domain_auroc:.3f} & {r.ess:.0f} & {r.weighted_pred_disagree_at_transferred:.3f} & {r.realised_NACC_at_transferred:.3f} ({r.unweighted_ADNI_at_transferred:.3f})\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tabS3", L)
print("tables written")

# ---------------- S4: transport over the full grid
L = ["\\begin{table}[H]\\centering\\scriptsize", "\\caption{Supplementary. Disagreement in NACC for every threshold and target (two-stage policy). Transferred: margins from ADNI out-of-fold risks; risk-weighted: density-ratio weights from the stage-1 risk and ensemble spread (Exp 91); local: label-free calibration on 20\\% of NACC (mean of 200 splits). Values above $\\alpha$ in bold.}\\label{tab:s_grid}",
     "\\begin{tabular}{llcccc}\\toprule", "Population & $\\tau$ & $\\alpha$ & Transferred & Risk-weighted & Local 20\\%\\\\\\midrule"]
x = a91[a91.setting == "C_external"]
for pop in ["ALL", "MCI"]:
    for tau in [0.2, 0.3, 0.5]:
        for al in [0.02, 0.05, 0.10]:
            g = lambda m: x[(x["pop"] == pop) & (x.tau == tau) & (x.alpha == al) & (x.method == m)].disagree.iloc[0]
            L.append(f"{'CN + MCI' if pop == 'ALL' else 'MCI'} & {tau:g} & {al:g} & {bold(g('LTT_transferred'), al + 1e-9)} & {bold(g('LTT_weighted'), al + 1e-9)} & {bold(g('LTT_local20pct'), al + 1e-9)}\\\\")
L += ["\\bottomrule\\end{tabular}\\end{table}"]; save("tabS4", L)
print("S4 written")

for name in ["tab1", "tab3", "tabS1", "tabS3", "tabS4"]:
    p = os.path.join(OUTDIR, f"{name}.tex"); s = open(p).read()
    if "resizebox" not in s:
        s = s.replace("\\begin{tabular}", "\\resizebox{\\linewidth}{!}{\\begin{tabular}", 1).replace("\\end{tabular}", "\\end{tabular}}", 1)
        open(p, "w").write(s)
print("resized")

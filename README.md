# Risk-controlled sequential test acquisition for early prediction of Alzheimer's dementia

Code for the manuscript *"Risk-controlled sequential test acquisition for early prediction of Alzheimer's dementia: a missing-modality deep survival model with finite-sample guarantees, validated across ADNI and NACC"* (Mohamed, Sayed and Omara).

The pipeline builds progression cohorts from ADNI and NACC, harmonises cognitive and MRI features, trains one missing-modality deep survival network (**SurvFormer**) that predicts 3-year dementia risk at every acquisition stage (cognition → MRI → biomarker), calibrates a test-ordering policy with **Learn-then-Test** so that the share of decisions differing from the full-panel decision is at most α with probability ≥ 1 − δ, and evaluates its transport to a temporal (ADNI3) and an external (NACC) cohort.

> **No data are included.** ADNI and NACC data are available to qualified researchers under their own data use agreements and must not be redistributed. Every script reads data from a local `data/` folder and writes participant-level intermediate files only to `data/processed/`, which is excluded from version control.

## Data access
* **ADNI** — apply at <https://adni.loni.usc.edu>. Needed: the ADNIMERGE2 R package data (`.rda` files, including the ADSP-PHC harmonised FreeSurfer and amyloid PET tables), `UCBERKELEY_AMY_6MM_<date>.csv` and `C2N_PRECIVITYAD2_PLASMA_<date>.csv`.
* **NACC** — request at <https://naccdata.org>: Uniform Data Set with neuropathology and genetics (`investigator_ftldlbd_nacc75.csv`) and mixed-protocol MRI (`investigator_mri_nacc75.csv`).

## Expected layout
```
data/raw/clinical/ADNIMERGE2_extracted/clinical_data/ADNIMERGE2/data/*.rda
data/raw/pet/UCBERKELEY_AMY_6MM_26Oct2026.csv          # rename or edit the path in src/88 for another release
data/raw/blood/C2N_PRECIVITYAD2_PLASMA_26Oct2026.csv
data/external/nacc/raw/investigator_ftldlbd_nacc75.csv
data/external/nacc/raw/investigator_mri_nacc75.csv
```

## Installation
```
python -m pip install -r requirements.txt
```
Tested with Python 3.11 and PyTorch 2.15 (CPU). The full pipeline runs in about 2.5 hours on a laptop CPU; SurvFormer training dominates.

## Running
Windows: `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1` — Linux/macOS: `bash scripts/run_all.sh`

| Script | Purpose |
|---|---|
| `00_extract_clinical_tables.py` | Export ADNIMERGE2 clinical tables to CSV |
| `88_progression_audit.py` | ADNI and NACC baseline cohorts, events, modality availability |
| `89_harmonized_baselines.py` | Harmonised features (CN-referenced MRI W-scores); Cox, RSF, gradient-boosted survival, LR, XGBoost; CV, temporal and external validation |
| `90_deep_survival_final.py` | SurvFormer (5-member ensemble, stage-structured masking); stage-wise risks |
| `91_risk_controlled_acquisition.py` | Learn-then-Test acquisition policy and comparators; temporal and external transport |
| `92_transport_certification.py` | Local label-free calibration, feature-based density-ratio weights, label-free audit, cost sensitivity |
| `93_voi_comparison.py` | Value-of-information acquisition vs Learn-then-Test |
| `94_table1_calibration.py` | Baseline characteristics and calibration deciles (aggregate only) |
| `95_guarantee_validity.py` | Guarantee validity over 500 calibration splits |
| `manuscript/gen_tables.py` | Generates every manuscript table from the aggregate outputs |

Each experiment writes to `results/<experiment>/run_<timestamp>/`; the table generator uses the most recent run of each experiment. Seeds are fixed in every script.

## Privacy and AI tools
Participant-level data must stay on the analyst's computer and must not be uploaded to third-party services, including AI tools, in line with the ADNI and NACC data use agreements. Only aggregate outputs (metrics, counts, calibration deciles) are written to `results/`.

## Citation
If you use this code, please cite the manuscript (citation to be added on publication) and acknowledge ADNI and NACC as required by their data use agreements.

## License
MIT (see `LICENSE`).

## Revision pipeline (Exp 96)
| Step | Script | What it does |
|---|---|---|
| 96a | `src/96a_landmark_features.py [WIN or fixlm180]` | landmark cohorts; raw features with measurement dates (no look-ahead) |
| 96b | `src/96b_frozen_models.py R ablate WIN mode` | frozen-model splits, SurvFormer, ablations, Cox comparators; modes `coxonly`, `addtrain`, `extraview`, `harm_strict`, `harm_subset` |
| 96c | `src/96c_metrics_policies.py reps WIN harm` | prediction metrics; Learn-then-Test, Pareto and train-ordered Pareto calibration; transport; decision curves |
| 96d | `src/96d_table1.py` | baseline characteristics |

Run `scripts/run_v5.ps1`, then `run_v5b.ps1`, `run_v6.ps1` and `run_v9.ps1` from the project root.

### Revision V10 (independent code audit)
* MRI predictor date: the date of the FreeSurfer-processed scan actually used (it may follow the MRI visit date by up to 30 days);
  the landmark and the fixed-landmark exclusion use this date (`96a`).
* No-CDR-SB/FAQ and cognitive-test-only stages: SurvFormer is retrained without those inputs (restricted models); the full model
  with the inputs hidden at prediction is reported separately as `survformer_masked` (`96b`).
* Candidate ordering: training-split order, cross-fitted (2-fold) training order, the same frontier in a fixed random order, a random
  order of the whole grid, and training order tested on half of the calibration set (`96c`).
* IPCW calibration (slope, calibration-in-the-large) and decision curves with marginal and conditional (Cox model of censoring) IPCW.
* Each run writes `run_manifest.csv` (arguments, seeds, package versions, SHA-256 of its inputs). `scripts/run_v10.ps1` reruns every
  analysis from the landmark cohorts; the main 96c run stops with an error if the training-split predictions are missing.

### Revision V11 (fourth review)
* `96b` mode `v11`: retrains SurvFormer, MLP and stage-specific Cox with the same seeds and adds training-split predictions for MLP and Cox
  (train-ordered testing with other risk models) and a plasma-before-MRI stage `T2p`; mode `nostrat`: simple random, unstratified splits.
* `96c`: LTT-VoI candidate thresholds now come from the fitting half only; new outputs `v11_*.csv` (three-stage cost sensitivity,
  cognition -> plasma -> MRI pathway, train-ordered testing by model, participant-cluster bootstrap of net-benefit differences,
  calibration by quintile with one row per participant, NACC local recalibration effect, delta 0.05 versus 0.10).
* `scripts/run_v11.ps1` runs these steps after the V10 pipeline.


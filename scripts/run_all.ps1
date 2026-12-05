# Full pipeline (Windows PowerShell). Run from the repository root after placing the data as described in README.md.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
python src\00_extract_clinical_tables.py
python src\88_progression_audit.py            2>&1 | Tee-Object -FilePath "results\logs\exp88.log"
python src\89_harmonized_baselines.py         2>&1 | Tee-Object -FilePath "results\logs\exp89.log"
python src\90_deep_survival_final.py          2>&1 | Tee-Object -FilePath "results\logs\exp90.log"
python src\91_risk_controlled_acquisition.py 200 exp90_stage_predictions_final.csv 2>&1 | Tee-Object -FilePath "results\logs\exp91.log"
python src\92_transport_certification.py 200 exp90_stage_predictions_final.csv     2>&1 | Tee-Object -FilePath "results\logs\exp92.log"
python src\93_voi_comparison.py 200 exp90_stage_predictions_final.csv              2>&1 | Tee-Object -FilePath "results\logs\exp93.log"
python src\94_table1_calibration.py exp90_stage_predictions_final.csv              2>&1 | Tee-Object -FilePath "results\logs\exp94.log"
python src\95_guarantee_validity.py 500 exp90_stage_predictions_final.csv          2>&1 | Tee-Object -FilePath "results\logs\exp95.log"
python manuscript\gen_tables.py results manuscript\tables
Write-Host "PIPELINE FINISHED"

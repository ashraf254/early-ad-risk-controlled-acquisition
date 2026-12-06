# Revision V5, step 2: refit the Cox comparators (dedicated no-CDR/FAQ models) without retraining the neural models,
# then recompute metrics and policies. Neural-network predictions from run_v5.ps1 are kept.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
python src\96b_frozen_models.py 5 0 0 coxonly  2>&1 | Tee-Object -FilePath "results\logs\exp96b_cox.log"
python src\96c_metrics_policies.py 200         2>&1 | Tee-Object -FilePath "results\logs\exp96c.log"
foreach ($w in 30, 90, 180) {
  python src\96b_frozen_models.py 1 0 $w coxonly 2>&1 | Tee-Object -FilePath "results\logs\exp96b_cox_win$w.log"
  python src\96c_metrics_policies.py 50 $w       2>&1 | Tee-Object -FilePath "results\logs\exp96c_win$w.log"
}
Write-Host "V5 STEP 2 FINISHED"

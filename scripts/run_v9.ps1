# Revision V9: cognitive-test-only stages (no CDR-SB, FAQ or MCI status), ordering ablations for train-ordered
# Pareto testing (random fixed order; training order with half-sample testing) and IPCW decision curves.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
python src\96b_frozen_models.py 5 0 0 extraview       2>&1 | Tee-Object -FilePath "results\logs\exp96b_extraview.log"
python src\96c_metrics_policies.py 200                2>&1 | Tee-Object -FilePath "results\logs\exp96c_v9.log"
Write-Host "V9 PIPELINE FINISHED"

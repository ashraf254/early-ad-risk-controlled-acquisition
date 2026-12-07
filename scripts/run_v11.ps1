# Revision V11 (fourth review): MLP/Cox with train-ordered testing, plasma-first pathway, three-stage cost sensitivity,
# net-benefit cluster bootstrap, NACC recalibration effect, delta 0.05, unstratified splits. Requires the V10 outputs.
Set-Location (Split-Path -Parent $PSScriptRoot)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
function Step($label, $cmdArgs, $log, [switch]$critical) {
  Write-Host "`n>>> $label"
  python @cmdArgs 2>&1 | Tee-Object -FilePath "results\logs\$log"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "STEP FAILED: $label (see results\logs\$log)"
    if ($critical) { Write-Host "V11 PIPELINE STOPPED"; exit 1 }
  }
}
# keep the V10 predictions (local only) before new rows are added
$bk = "data\processed\backup_v10"
New-Item -ItemType Directory -Force -Path $bk | Out-Null
if (-not (Test-Path "$bk\v5_predictions.csv")) { Copy-Item "data\processed\v5_predictions.csv" $bk }
# 1. add MLP and Cox training-split predictions and the plasma-first stage (models are retrained with the same seeds)
Step "96b v11"        @("src\96b_frozen_models.py", "5", "0", "0", "v11")      "exp96b_v11.log" -critical
# 2. main metrics and policies, including the V11 analyses (cost sensitivity, plasma-first pathway, other models, bootstrap, recalibration, delta)
Step "96c main"       @("src\96c_metrics_policies.py", "200")                  "exp96c_v11.log" -critical
# 3. simple random (unstratified) splits
Step "96b nostrat"    @("src\96b_frozen_models.py", "5", "0", "0", "nostrat")  "exp96b_nostrat.log"
Step "96c nostrat"    @("src\96c_metrics_policies.py", "200", "0", "nostrat")  "exp96c_nostrat.log"
Write-Host "V11 PIPELINE FINISHED"

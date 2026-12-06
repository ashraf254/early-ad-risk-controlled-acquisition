# Revision V10 (code audit): corrected MRI predictor date, restricted cognitive models, ordering ablations
# (same frontier in random order; cross-fitted ordering), IPCW calibration and conditional-IPCW decision curves.
# Self-contained: reruns every analysis from the landmark cohorts. Participant-level files stay in data\processed.
Set-Location (Split-Path -Parent $PSScriptRoot)
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
function Step($label, $cmdArgs, $log, [switch]$critical) {
  Write-Host "`n>>> $label"
  python @cmdArgs 2>&1 | Tee-Object -FilePath "results\logs\$log"
  if ($LASTEXITCODE -ne 0) {
    Write-Host "STEP FAILED: $label (see results\logs\$log)"
    if ($critical) { Write-Host "V10 PIPELINE STOPPED"; exit 1 }
  }
}
python -c "import torch, sksurv, sklearn; print('torch', torch.__version__, 'sksurv', sksurv.__version__, 'sklearn', sklearn.__version__)"
# 0. keep the V6 participant-level working files (local only) before they are overwritten
$bk = "data\processed\backup_v6"
New-Item -ItemType Directory -Force -Path $bk | Out-Null
Get-ChildItem "data\processed\v5_*.csv" | ForEach-Object { if (-not (Test-Path "$bk\$($_.Name)")) { Copy-Item $_.FullName $bk } }
# 1. landmark cohorts with the corrected MRI predictor date (FreeSurfer scan date)
Step "96a main"      @("src\96a_landmark_features.py")             "exp96a_v10.log" -critical
foreach ($w in 30, 90, 180) { Step "96a win$w" @("src\96a_landmark_features.py", "$w") "exp96a_win${w}_v10.log" }
Step "96a fixlm180"  @("src\96a_landmark_features.py", "fixlm180") "exp96a_fixlm180_v10.log"
Step "96d table 1"   @("src\96d_table1.py")                        "exp96d_v10.log"
# 2. main frozen models: 5 repeats, ablations, restricted (no CDR-SB/FAQ[/MCI]) models, training and cross-fitted training predictions
Step "96b main"      @("src\96b_frozen_models.py", "5", "1")       "exp96b_v10.log" -critical
Step "96c main"      @("src\96c_metrics_policies.py", "200")       "exp96c_v10.log" -critical
# 3. sensitivity analyses (one repeat each, exploratory)
foreach ($w in 30, 90, 180) {
  Step "96b win$w"   @("src\96b_frozen_models.py", "1", "0", "$w") "exp96b_win${w}_v10.log"
  Step "96c win$w"   @("src\96c_metrics_policies.py", "50", "$w")  "exp96c_win${w}_v10.log"
}
foreach ($h in "strict", "subset") {
  Step "96b harm_$h" @("src\96b_frozen_models.py", "1", "0", "0", "harm_$h") "exp96b_harm_${h}_v10.log"
  Step "96c harm_$h" @("src\96c_metrics_policies.py", "50", "0", "$h")       "exp96c_harm_${h}_v10.log"
}
Step "96b fixlm180"  @("src\96b_frozen_models.py", "1", "0", "fixlm180") "exp96b_fixlm180_v10.log"
Step "96c fixlm180"  @("src\96c_metrics_policies.py", "50", "fixlm180") "exp96c_fixlm180_v10.log"
Write-Host "V10 PIPELINE FINISHED"

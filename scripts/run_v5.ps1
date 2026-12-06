# Revision V5 pipeline (Windows PowerShell). Run from the project root. Requires the outputs of Exp 88 (baseline cohorts)
# and the clinical tables of step 00. Participant-level files stay in data\processed; results\ holds aggregate outputs only.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force -Path "results\logs" | Out-Null
python -c "import torch, sksurv, sklearn; print('torch', torch.__version__, 'sksurv', sksurv.__version__, 'sklearn', sklearn.__version__)"
# 1. landmark cohorts (main windows) and timing sensitivity (30, 90, 180 days)
python src\96a_landmark_features.py            2>&1 | Tee-Object -FilePath "results\logs\exp96a.log"
foreach ($w in 30, 90, 180) { python src\96a_landmark_features.py $w 2>&1 | Tee-Object -FilePath "results\logs\exp96a_win$w.log" }
# 2. frozen models: 5 repeats with ablations (main analysis, about 2-3 h on a laptop CPU)
python src\96b_frozen_models.py 5 1            2>&1 | Tee-Object -FilePath "results\logs\exp96b.log"
# 3. metrics and policies (main)
python src\96c_metrics_policies.py 200         2>&1 | Tee-Object -FilePath "results\logs\exp96c.log"
# 4. timing sensitivity: one repeat, no ablations, 50 re-splits
foreach ($w in 30, 90, 180) {
  python src\96b_frozen_models.py 1 0 $w       2>&1 | Tee-Object -FilePath "results\logs\exp96b_win$w.log"
  python src\96c_metrics_policies.py 50 $w     2>&1 | Tee-Object -FilePath "results\logs\exp96c_win$w.log"
}
Write-Host "V5 PIPELINE FINISHED"

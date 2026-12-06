# Revision V6: Table 1, training-split predictions (train-ordered Pareto testing), NACC harmonisation variants,
# fixed landmark, and the extended metrics/policies. Participant-level files stay in data\processed.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path -Parent $PSScriptRoot)
python src\96d_table1.py                              2>&1 | Tee-Object -FilePath "results\logs\exp96d.log"
python src\96b_frozen_models.py 5 0 0 addtrain        2>&1 | Tee-Object -FilePath "results\logs\exp96b_addtrain.log"
python src\96c_metrics_policies.py 200                2>&1 | Tee-Object -FilePath "results\logs\exp96c_v6.log"
foreach ($h in "strict", "subset") {
  python src\96b_frozen_models.py 1 0 0 harm_$h       2>&1 | Tee-Object -FilePath "results\logs\exp96b_harm_$h.log"
  python src\96c_metrics_policies.py 50 0 $h          2>&1 | Tee-Object -FilePath "results\logs\exp96c_harm_$h.log"
}
python src\96a_landmark_features.py fixlm180          2>&1 | Tee-Object -FilePath "results\logs\exp96a_fixlm180.log"
python src\96b_frozen_models.py 1 0 fixlm180          2>&1 | Tee-Object -FilePath "results\logs\exp96b_fixlm180.log"
python src\96c_metrics_policies.py 50 fixlm180        2>&1 | Tee-Object -FilePath "results\logs\exp96c_fixlm180.log"
Write-Host "V6 PIPELINE FINISHED"

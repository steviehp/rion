# Resume Cycle 60 exactly where it paused (mid-run checkpoint + completed-run skip).
Remove-Item "data\cycle60\PAUSE" -ErrorAction SilentlyContinue
Write-Host "Resuming Cycle 60 on the 5070 Ti..."
# prep skips any rep whose stream is already built; then the matrix skips
# completed runs and resumes any mid-run pause checkpoint exactly.
python cycles\cycle60_real_gating_bridge.py prep --gpu 5070
python cycles\cycle60_real_gating_bridge.py matrix --gpu 5070

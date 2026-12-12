# Pause Cycle 60 so the 5070 Ti is free for games.
# The training loop sees this file within ~1 step, checkpoints mid-run, and exits.
New-Item -ItemType File -Path "data\cycle60\PAUSE" -Force | Out-Null
Write-Host "PAUSE flag set. The run will checkpoint and free the GPU within ~30 seconds."
Write-Host "Resume later with:  .\scripts\resume_cycle60.ps1"

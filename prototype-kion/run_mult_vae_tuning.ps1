# Chains the Mult-VAE tuning stages; halts at the first stage that fails or is stopped (exit code != 0).
# Re-running resumes: finished stages are cheap no-ops (stage0/confirm/export skip finished work).
param([string]$StopAt = "")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
$py = Join-Path $here "..\.venv-cuda\Scripts\python.exe"
$logs = Join-Path $here "results\mult_vae_tuning\logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$extra = @(); if ($StopAt) { $extra = @("--stop-at", $StopAt) }
$steps = @(
  @("mult_vae_tune.py", "stage0"), @("mult_vae_tune.py", "bench"), @("mult_vae_tune.py", "search"),
  @("mult_vae_tune.py", "confirm"), @("mult_vae_tune.py", "export"),
  @("mult_vae_final.py", "test"), @("mult_vae_final.py", "baseline"), @("mult_vae_final.py", "compare"))
foreach ($s in $steps) {
  $done = Join-Path $here "results\mult_vae_tuning\logs\done_$($s[1]).flag"
  if (Test-Path $done) { continue }
  $log = Join-Path $logs "$($s[1]).log"
  $e = @(); if ($s[0] -eq "mult_vae_tune.py") { $e = $extra }
  & $py -B $s[0] $s[1] @e 2>&1 | Tee-Object -FilePath $log -Append
  if ($LASTEXITCODE -ne 0) { "HALT: $($s[1]) exited with $LASTEXITCODE" | Tee-Object -FilePath (Join-Path $logs "chain.log") -Append; exit $LASTEXITCODE }
  Get-Date -Format s | Set-Content $done
}
"ALL STAGES DONE" | Tee-Object -FilePath (Join-Path $logs "chain.log") -Append
Get-Date -Format s | Set-Content (Join-Path $logs "ALL_DONE.flag")

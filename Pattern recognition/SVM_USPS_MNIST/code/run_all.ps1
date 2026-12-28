$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
python (Join-Path $PSScriptRoot 'run_experiment.py') --project-root $projectRoot
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

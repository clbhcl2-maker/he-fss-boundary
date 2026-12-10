param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
$ErrorActionPreference='Stop'
$projectRoot=$PSScriptRoot
if(-not $env:HEFSS_HOME){$env:HEFSS_HOME=Join-Path (Split-Path $projectRoot) ((Split-Path $projectRoot -Leaf)+'-local')}
$python=Join-Path $env:HEFSS_HOME 'venv/Scripts/python.exe'
if(-not(Test-Path -LiteralPath $python)){throw 'Run scripts/install.ps1 first, or set HEFSS_HOME.'}
$env:PYTHONPATH='';$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
foreach($name in @('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS')){[Environment]::SetEnvironmentVariable($name,'1','Process')}
Push-Location -LiteralPath $projectRoot
try {& $python -B (Join-Path $projectRoot 'src/cli.py') @Arguments;exit $LASTEXITCODE} finally {Pop-Location}

param([switch]$Offline)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot
if(-not $env:HEFSS_HOME){$env:HEFSS_HOME=Join-Path (Split-Path $projectRoot) ((Split-Path $projectRoot -Leaf)+'-local')}
$python=Join-Path $env:HEFSS_HOME 'venv/Scripts/python.exe'
if(-not(Test-Path -LiteralPath $python)){throw 'Run install.ps1 -Build first'}
$env:PYTHONNOUSERSITE='1';$env:PYTHONUTF8='1';$env:PYTHONDONTWRITEBYTECODE='1'
$env:CARGO_HOME=Join-Path $env:HEFSS_HOME 'cargo'
$env:CARGO_TARGET_DIR=Join-Path $env:HEFSS_HOME 'build/dcf'
$env:Path="$env:HEFSS_HOME/tools/rust/bin;$env:HEFSS_HOME/venv/Scripts;$env:HEFSS_HOME/tools/clang/Library/bin;$env:HEFSS_HOME/tools/openmp/Library/bin;$env:HEFSS_HOME/tools/openssl/Library/bin;$env:Path"
if(-not $Offline){& $python -I -B "$PSScriptRoot/dependencies.py";if($LASTEXITCODE){throw 'Dependency fetch failed'}}
# A portable, checksum-locked MSVC/SDK is preferred; no system installation needed.
& $python -B "$PSScriptRoot/build_native.py"
if($LASTEXITCODE){throw 'Native build failed; inspect HEFSS_HOME/build/logs'}

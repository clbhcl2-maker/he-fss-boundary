param([string]$Python='python',[string]$DependencyHome,[switch]$Build,[switch]$Plot,[switch]$Extract)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path $PSScriptRoot
if($DependencyHome){$env:HEFSS_HOME=[IO.Path]::GetFullPath($DependencyHome)}
if(-not $env:HEFSS_HOME){$env:HEFSS_HOME=Join-Path (Split-Path $projectRoot) ((Split-Path $projectRoot -Leaf)+'-local')}
if([IO.Path]::GetFullPath($env:HEFSS_HOME).StartsWith([IO.Path]::GetFullPath($projectRoot)+[IO.Path]::DirectorySeparatorChar)){throw 'HEFSS_HOME must be outside the repository'}
$env:PYTHONNOUSERSITE='1';$env:PYTHONDONTWRITEBYTECODE='1';$env:PYTHONUTF8='1'
$env:PIP_CACHE_DIR=Join-Path $env:HEFSS_HOME 'pip-cache'
New-Item -ItemType Directory -Force -Path $env:HEFSS_HOME | Out-Null
& $Python -I -B -c 'import sys; assert sys.version_info[:2]==(3,10) and sys.maxsize>2**32, "Use Python 3.10 x64"'
if($LASTEXITCODE){throw 'Python 3.10 x64 required'}
$venv=Join-Path $env:HEFSS_HOME 'venv'
if(-not(Test-Path -LiteralPath "$venv/Scripts/python.exe")){& $Python -I -B -m venv --copies $venv;if($LASTEXITCODE){throw 'venv creation failed'}}
$packages=@('-r',(Join-Path $projectRoot 'requirements-dev.txt'))
if($Build){$packages+=@('-r',(Join-Path $projectRoot 'requirements-build.txt'))}
if($Plot){$packages+=@('-r',(Join-Path $projectRoot 'requirements-plot.txt'))}
if($Extract){$packages+=@('-r',(Join-Path $projectRoot 'requirements-extract.txt'))}
& "$venv/Scripts/python.exe" -I -B -m pip install @packages --disable-pip-version-check
if($LASTEXITCODE){throw 'Pinned package installation failed'}
& "$venv/Scripts/python.exe" -I -B -m pip check
if($LASTEXITCODE){throw 'Dependency validation failed'}

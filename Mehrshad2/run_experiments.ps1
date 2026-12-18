param(
    [string]$Python = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    [string]$DataRoot = 'C:\0Me\Hosbital_Rasol\2\main'
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$study = Join-Path $PSScriptRoot 'experiments\automatic_ahi'
$windows = Join-Path $PSScriptRoot 'experiments\onset_windows'
& $Python -c "import sys,numpy,pandas,lightgbm,sklearn; print(sys.version)"
if ($LASTEXITCODE) { throw 'Python environment check failed' }
& $Python -B -m unittest discover -s $study -p test_guards.py -v
if ($LASTEXITCODE) { throw 'Safety tests failed' }
& $Python -B -m unittest discover -s $windows -p test_onsets.py -v
if ($LASTEXITCODE) { throw 'Window tests failed' }
& $Python -B (Join-Path $windows 'run.py') --repo $repo --data $DataRoot
if ($LASTEXITCODE) { throw 'Window experiment failed' }
& $Python -B (Join-Path $windows 'report.py')
if ($LASTEXITCODE) { throw 'Window report failed' }
& $Python -B (Join-Path $study 'run.py') --repo $repo --data $DataRoot --out (Join-Path $study 'results')
if ($LASTEXITCODE) { throw 'Experiment failed' }
& $Python -B (Join-Path $study 'report.py')
if ($LASTEXITCODE) { throw 'Report failed' }

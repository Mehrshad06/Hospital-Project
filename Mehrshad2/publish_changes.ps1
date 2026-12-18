param(
    [string]$Python = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    [string]$DataRoot = 'C:\0Me\Hosbital_Rasol\2\main',
    [switch]$Push
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$env:PYTHONPATH = Join-Path $repo 'src'
$env:SLEEPLAB_PRIVATE_ROOT = Join-Path $DataRoot 'private'
Push-Location $repo
try {
    & $Python -B -c "from sleeplab.anonymize import scan_for_identifiers; import sys; hits=scan_for_identifiers('Mehrshad2'); print('Privacy scan:', 'PASS' if not hits else 'FAIL'); sys.exit(bool(hits))"
    if ($LASTEXITCODE) { throw 'Privacy scan failed' }
    git add -- .gitignore README.md Mehrshad2
    if ($LASTEXITCODE) { throw 'Git add failed' }
    $files = @(git diff --cached --name-only)
    if ($LASTEXITCODE) { throw 'Cannot inspect staged files' }
    foreach ($file in $files) {
        if ($file -ne '.gitignore' -and $file -ne 'README.md' -and -not $file.StartsWith('Mehrshad2/')) {
            throw 'Unrelated staged files exist. Review the index before publishing.'
        }
        if ($file -match '\.(edf|xlsx?|parquet|npy|npz|pkl|pt|pth|joblib)$' -or $file -match 'id_key') {
            throw 'Patient data or model artifact is staged. Review the index.'
        }
    }
    if ($files.Count) {
        git commit -m "Evaluate automatic AHI alternatives and organize experiment reports"
        if ($LASTEXITCODE) { throw 'Git commit failed' }
    }
    if ($Push) {
        git push origin HEAD
        if ($LASTEXITCODE) { throw 'Git push failed' }
    }
    git status --short
} finally {
    Pop-Location
}

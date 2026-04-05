$ErrorActionPreference = 'SilentlyContinue'

Write-Host '=== Env: CONDA* / CONDARC ==='
Get-ChildItem Env: | Where-Object { $_.Name -match '^(CONDA|CONDARC)' } | Sort-Object Name | Format-Table -AutoSize Name, Value

function Show-File($label, $path) {
    Write-Host ""
    Write-Host "=== $label ==="
    if (Test-Path $path) { Get-Content -Raw $path } else { Write-Host '(missing)' }
}

Show-File 'User .condarc' (Join-Path $env:USERPROFILE '.condarc')
Show-File 'USERPROFILE\.conda\condarc' (Join-Path $env:USERPROFILE '.conda\condarc')
Show-File 'E:\anaconda3\.condarc' 'E:\anaconda3\.condarc'
Show-File 'E:\anaconda3\condarc' 'E:\anaconda3\condarc'
Show-File 'E:\anaconda3\etc\conda\.condarc' 'E:\anaconda3\etc\conda\.condarc'
Show-File 'C:\ProgramData\conda\.condarc' 'C:\ProgramData\conda\.condarc'

Write-Host ''
Write-Host '=== E:\anaconda3\etc\conda\ (listing) ==='
Get-ChildItem 'E:\anaconda3\etc\conda' -Force | Format-Table Mode, Name, Length

$d = 'E:\anaconda3\etc\conda\condarc.d'
if (Test-Path $d) {
    Write-Host ''
    Write-Host '=== condarc.d fragments ==='
    Get-ChildItem $d -Force | ForEach-Object {
        Write-Host "--- $($_.FullName) ---"
        Get-Content -Raw $_.FullName
    }
} else {
    Write-Host ''
    Write-Host '=== condarc.d === (missing)'
}

Write-Host ''
Write-Host '=== conda config (if available) ==='
& 'E:\anaconda3\Scripts\conda.exe' config --show-sources 2>&1
& 'E:\anaconda3\Scripts\conda.exe' config --show channels 2>&1
& 'E:\anaconda3\Scripts\conda.exe' config --show default_channels 2>&1
& 'E:\anaconda3\Scripts\conda.exe' config --show channel_alias 2>&1

Write-Host ''
Write-Host '=== conda info (channel URLs head) ==='
& 'E:\anaconda3\Scripts\conda.exe' info 2>&1 | Select-String -Pattern 'config file|populated|channel URL|active env'

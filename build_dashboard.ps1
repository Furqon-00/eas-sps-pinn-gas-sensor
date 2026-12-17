$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $Root
try {
    & (Join-Path $Root ".venv\Scripts\pyinstaller.exe") --noconfirm --clean (Join-Path $Root "EASPinnLab.spec")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Build selesai: $Root\dist\EASPinnLab\EASPinnLab.exe"
} finally {
    Pop-Location
}

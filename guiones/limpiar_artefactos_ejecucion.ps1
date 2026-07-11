$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

$targets = @(
    (Join-Path $repoRoot "__pycache__"),
    (Join-Path $repoRoot "fuente\__pycache__"),
    (Join-Path $repoRoot "datos\intermedios")
)

foreach ($target in $targets) {
    if (-not (Test-Path $target)) {
        continue
    }

    if ($target -eq (Join-Path $repoRoot "datos\intermedios")) {
        Get-ChildItem -LiteralPath $target -Force |
            Where-Object { $_.Name -ne ".gitkeep" } |
            Remove-Item -Recurse -Force
        continue
    }

    Remove-Item -LiteralPath $target -Recurse -Force
}

Write-Host "Artefactos regenerables limpiados."

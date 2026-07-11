$ErrorActionPreference = "Stop"

$condaCommand = Get-Command conda -ErrorAction SilentlyContinue
$fallbackConda = "C:\ProgramData\miniconda3\Scripts\conda.exe"
if ($condaCommand) {
    $condaExe = $condaCommand.Source
} elseif (Test-Path $fallbackConda) {
    $condaExe = $fallbackConda
} else {
    throw "No se encontro conda en PATH ni en $fallbackConda. Activa el entorno manualmente y ejecuta: python ejecutar_flujo.py --config configuraciones/config_extraversion.yaml"
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"

& $condaExe run -n Cap_libro python ejecutar_flujo.py --config configuraciones/config_extraversion.yaml


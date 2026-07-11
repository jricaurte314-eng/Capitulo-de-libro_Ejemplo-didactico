param(
    [string]$EnvFile = "entorno.yml",
    [string]$EnvName = "Cap_libro"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    Write-Host "Conda no esta disponible en PATH." -ForegroundColor Yellow
    Write-Host "Instala Miniconda o Mambaforge y luego ejecuta:" -ForegroundColor Yellow
    Write-Host "  conda env create -f $EnvFile" -ForegroundColor Cyan
    Write-Host "  conda activate $EnvName" -ForegroundColor Cyan
    exit 1
}

Write-Host "Creando entorno $EnvName desde $EnvFile..." -ForegroundColor Cyan
conda env create -f $EnvFile

Write-Host "Registrando kernel Jupyter..." -ForegroundColor Cyan
conda run -n $EnvName python -m ipykernel install --user --name $EnvName --display-name "Python ($EnvName)"

Write-Host "Entorno listo. Activalo con:" -ForegroundColor Green
Write-Host "  conda activate $EnvName" -ForegroundColor Green


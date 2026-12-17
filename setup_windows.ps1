$ErrorActionPreference = "Stop"
$environmentName = "spectral-pls-reproducibility"
$repositoryRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $repositoryRoot

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Conda was not found on PATH. Install Miniconda or Anaconda for the current user, then retry."
}

$environments = conda env list --json | ConvertFrom-Json
$existing = $environments.envs | Where-Object { (Split-Path -Leaf $_) -eq $environmentName }
if ($existing) {
    Write-Host "Updating existing environment '$environmentName' (it will not be removed)."
    conda env update --name $environmentName --file environment.yml
} else {
    Write-Host "Creating environment '$environmentName'."
    conda env create --file environment.yml
}
if ($LASTEXITCODE -ne 0) { throw "Conda environment operation failed." }

conda run --name $environmentName python -m pip install --editable .
if ($LASTEXITCODE -ne 0) { throw "Editable local installation failed." }
Write-Host "Setup complete. Activate with: conda activate $environmentName"


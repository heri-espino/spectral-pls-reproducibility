param([string]$EnvironmentName = "spectral-pls-locked")
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "Conda was not found on PATH. Install Miniconda or Anaconda for the current user, then retry."
}
$info = conda info --json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $info.platform -ne "win-64") {
    throw "This lock requires win-64 Conda. See environments/README.md for other platforms."
}
$environments = conda env list --json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Cannot list Conda environments." }
if ($environments.envs | Where-Object { (Split-Path -Leaf $_) -eq $EnvironmentName }) {
    throw "Environment '$EnvironmentName' already exists. Activate it or specify a fresh -EnvironmentName."
}
conda create --yes --name $EnvironmentName --file environments/conda-win-64.lock
if ($LASTEXITCODE -ne 0) { throw "Locked environment creation failed." }
conda run --name $EnvironmentName python -m pip install --no-index --no-build-isolation --no-deps --editable .
if ($LASTEXITCODE -ne 0) { throw "Editable local installation failed." }
conda run --name $EnvironmentName python -m pip check
if ($LASTEXITCODE -ne 0) { throw "Dependency check failed." }
Write-Host "Setup complete. Activate with: conda activate $EnvironmentName"

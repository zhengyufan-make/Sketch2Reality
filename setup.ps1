param([switch]$RefreshPackages, [switch]$FetchModels)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot '.cache\pip'
$env:PYTHONUTF8 = '1'
$python = Join-Path $PSScriptRoot '.venv-local\Scripts\python.exe'
$new = -not (Test-Path -LiteralPath $python)
if ($new) {
    & py -3.11 -m venv .venv-local
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python 3.11 venv.' }
}
if ($new -or $RefreshPackages) {
    & $python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE -ne 0) { throw 'CUDA PyTorch installation failed.' }
    & $python -m pip install -r requirements-local.txt
    if ($LASTEXITCODE -ne 0) { throw 'Python dependencies failed.' }
}
if (-not (Test-Path -LiteralPath 'upstream\src\pix2pix_turbo.py')) {
    throw 'Missing upstream source. See README.md for the pinned img2img-turbo revision.'
}
& $python -B -c "import torch, gradio, transformers, diffusers, cv2; assert torch.cuda.is_available(), 'CUDA required'; print('CUDA:',torch.cuda.get_device_name())"
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed.' }
if ($FetchModels) { & $python -B scripts/models.py --fetch } else { & $python -B scripts/models.py }
if ($LASTEXITCODE -ne 0) { throw 'Model verification failed. See scripts/models.py --help.' }
Write-Host 'Environment and models checked. Run .\start.ps1'

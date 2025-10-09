# GPU Support Installation Script for Virtual Environment
# This script installs PyTorch with CUDA and all dependencies

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " Installing PyTorch with CUDA in venv" -ForegroundColor Cyan  
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "This will take 5-10 minutes. Please be patient..." -ForegroundColor Yellow
Write-Host "Do NOT close this window!" -ForegroundColor Red
Write-Host ""

$ErrorActionPreference = "Stop"

try {
    Write-Host "Step 1: Checking virtual environment..." -ForegroundColor Green
    $venvPath = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPath)) {
        throw "Virtual environment not found at $venvPath"
    }
    Write-Host "  Virtual environment found!" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "Step 2: Installing PyTorch with CUDA 12.1..." -ForegroundColor Green
    Write-Host "  Download size: ~2.4 GB (this may take several minutes)" -ForegroundColor Gray
    & $venvPath -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
    if ($LASTEXITCODE -ne 0) {
        throw "PyTorch installation failed"
    }
    Write-Host "  PyTorch installed successfully!" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "Step 3: Installing Transformers..." -ForegroundColor Green
    & $venvPath -m pip install transformers==4.36.0 tokenizers==0.15.2
    if ($LASTEXITCODE -ne 0) {
        throw "Transformers installation failed"
    }
    Write-Host "  Transformers installed successfully!" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "Step 4: Installing scientific libraries..." -ForegroundColor Green
    & $venvPath -m pip install numpy==1.24.3 scipy==1.11.4 scikit-learn==1.3.2 pandas==2.0.3
    if ($LASTEXITCODE -ne 0) {
        throw "Scientific libraries installation failed"
    }
    Write-Host "  Scientific libraries installed successfully!" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "Step 5: Installing remaining dependencies..." -ForegroundColor Green
    & $venvPath -m pip install tqdm tree-sitter datasets huggingface-hub
    if ($LASTEXITCODE -ne 0) {
        throw "Additional dependencies installation failed"
    }
    Write-Host "  All dependencies installed successfully!" -ForegroundColor Gray
    
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host " Verifying Installation" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host ""
    
    & $venvPath -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else chr(34) + chr(78) + chr(111) + chr(110) + chr(101) + chr(34)}')"
    
    if ($LASTEXITCODE -ne 0) {
        throw "Verification failed"
    }
    
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host " Installation Complete!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "You can now run training with:" -ForegroundColor Yellow
    Write-Host "  .\quick_start.ps1 -Mode quick_test" -ForegroundColor Cyan
    Write-Host ""
    
} catch {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Red
    Write-Host " Installation Failed!" -ForegroundColor Red
    Write-Host "========================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "Error: $_" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please check the error message above and try again." -ForegroundColor Yellow
    Write-Host "See GPU_SETUP_GUIDE.md for manual installation steps." -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

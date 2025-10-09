# Fix GPU Training - Install PyTorch with CUDA Support
# This script will install the correct PyTorch version with CUDA 12.1 support

Write-Host "="*100 -ForegroundColor Red
Write-Host "                        CRITICAL: PyTorch CPU-Only Detected!" -ForegroundColor Red
Write-Host "="*100 -ForegroundColor Red
Write-Host ""
Write-Host "Your current PyTorch installation is CPU-only." -ForegroundColor Yellow
Write-Host "This will make training 50-100x slower!" -ForegroundColor Yellow
Write-Host ""
Write-Host "Installing PyTorch with CUDA 12.1 support..." -ForegroundColor Cyan
Write-Host ""

# Uninstall CPU-only PyTorch
Write-Host "[1/3] Uninstalling CPU-only PyTorch..." -ForegroundColor Yellow
& .\.venv\Scripts\python.exe -m pip uninstall -y torch torchvision torchaudio

if ($LASTEXITCODE -ne 0) {
    Write-Host "Warning: Uninstall had issues, but continuing..." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[2/3] Installing PyTorch with CUDA 12.x support (compatible with your CUDA 12.8)..." -ForegroundColor Yellow
Write-Host "This may take 5-10 minutes depending on your internet speed..." -ForegroundColor Gray
Write-Host ""

# Install PyTorch with CUDA 12.1 support (compatible with CUDA 12.8)
# PyTorch CUDA 12.1 build works with CUDA 12.x drivers
& .\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "ERROR: PyTorch installation failed!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Try manually:" -ForegroundColor Yellow
    Write-Host "  .\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Note: PyTorch CUDA 12.1 build is compatible with your CUDA 12.8 driver" -ForegroundColor Gray
    exit 1
}

Write-Host ""
Write-Host "[3/3] Verifying installation..." -ForegroundColor Yellow

# Verify CUDA is available
$cudaCheck = & .\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch version:', torch.__version__); print('CUDA version:', torch.version.cuda)" 2>&1

Write-Host ""
Write-Host "Verification Results:" -ForegroundColor Cyan
Write-Host $cudaCheck

if ($cudaCheck -match "CUDA available: True") {
    Write-Host ""
    Write-Host "="*100 -ForegroundColor Green
    Write-Host "                        SUCCESS: PyTorch with CUDA installed!" -ForegroundColor Green
    Write-Host "="*100 -ForegroundColor Green
    Write-Host ""
    Write-Host "GPU training is now enabled!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Your Setup:" -ForegroundColor Cyan
    Write-Host "  CUDA Driver: 12.8" -ForegroundColor Gray
    Write-Host "  PyTorch CUDA: 12.1 (compatible with 12.8)" -ForegroundColor Gray
    Write-Host "  GPU: NVIDIA RTX 6000 Ada Generation" -ForegroundColor Gray
    Write-Host ""
    Write-Host "You can restart your training now." -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Expected improvements:" -ForegroundColor Yellow
    Write-Host "  - GPU utilization: 90-100% (was 1-6%)" -ForegroundColor Gray
    Write-Host "  - Training speed: 50-100x faster" -ForegroundColor Gray
    Write-Host "  - Memory usage: 8-12GB GPU RAM" -ForegroundColor Gray
    Write-Host "  - Time for 2 epochs: 10-12 hours (not 3-5 days)" -ForegroundColor Gray
    Write-Host ""
} else {
    Write-Host ""
    Write-Host "="*100 -ForegroundColor Red
    Write-Host "                        WARNING: CUDA still not available" -ForegroundColor Red
    Write-Host "="*100 -ForegroundColor Red
    Write-Host ""
    Write-Host "Note: PyTorch CUDA 12.1 should work with your CUDA 12.8 driver" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Troubleshooting steps:" -ForegroundColor Yellow
    Write-Host "  1. Restart PowerShell/VSCode and try verification again" -ForegroundColor Gray
    Write-Host "  2. Check if any Python processes are still running (Task Manager)" -ForegroundColor Gray
    Write-Host "  3. Verify PyTorch version shows +cu121:" -ForegroundColor Gray
    Write-Host "     .\.venv\Scripts\python.exe -c 'import torch; print(torch.__version__)'" -ForegroundColor Cyan
    Write-Host ""
}

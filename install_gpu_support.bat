@echo off
echo ========================================
echo  Installing PyTorch with CUDA in venv
echo ========================================
echo.
echo This will take 5-10 minutes. Please be patient...
echo Do NOT close this window!
echo.

cd /d "%~dp0"

echo Step 1: Activating virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)

echo.
echo Step 2: Installing PyTorch with CUDA 12.1 support...
echo Download size: ~2.4 GB
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 (
    echo ERROR: PyTorch installation failed
    pause
    exit /b 1
)

echo.
echo Step 3: Installing Transformers and tokenizers...
pip install transformers==4.36.0 tokenizers==0.15.2
if errorlevel 1 (
    echo ERROR: Transformers installation failed
    pause
    exit /b 1
)

echo.
echo Step 4: Installing scientific computing libraries...
pip install numpy==1.24.3 scipy==1.11.4 scikit-learn==1.3.2 pandas==2.0.3
if errorlevel 1 (
    echo ERROR: Scientific libraries installation failed
    pause
    exit /b 1
)

echo.
echo Step 5: Installing remaining dependencies...
pip install tqdm tree-sitter datasets huggingface-hub
if errorlevel 1 (
    echo ERROR: Additional dependencies installation failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Verifying Installation
echo ========================================
echo.

python -c "import torch; print(f'PyTorch Version: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"

if errorlevel 1 (
    echo ERROR: Verification failed
    pause
    exit /b 1
)

echo.
echo ========================================
echo  Installation Complete!
echo ========================================
echo.
echo You can now run training with:
echo   .\quick_start.ps1 -Mode quick_test
echo.
pause

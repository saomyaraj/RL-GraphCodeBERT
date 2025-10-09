# RL-Enhanced GraphCodeBERT - Quick Start Script for Windows
# This script helps you get started quickly

param(
    [Parameter(Mandatory=$false)]
    [ValidateSet('quick_test', 'small_experiment', 'full_training')]
    [string]$Mode = 'quick_test',
    
    [Parameter(Mandatory=$false)]
    [switch]$SetupOnly,
    
    [Parameter(Mandatory=$false)]
    [switch]$SkipBaseline
)

Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host "                    RL-Enhanced GraphCodeBERT - Quick Start                                    " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""

$ProjectRoot = $PSScriptRoot
if (-not $ProjectRoot) {
    $ProjectRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Definition
}
Set-Location $ProjectRoot

# Step 1: Check Python
Write-Host "Step 1: Checking Python installation..." -ForegroundColor Yellow
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✅ Python found: $pythonVersion" -ForegroundColor Green
} else {
    Write-Host "  ❌ Python not found! Please install Python 3.7+" -ForegroundColor Red
    exit 1
}

# Step 2: Check PyTorch
Write-Host "`nStep 2: Checking PyTorch installation..." -ForegroundColor Yellow
$torchCheck = python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')" 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "  ✅ PyTorch installed:" -ForegroundColor Green
    Write-Host "     $torchCheck" -ForegroundColor Gray
} else {
    Write-Host "  ⚠️  PyTorch not found. Installing dependencies..." -ForegroundColor Yellow
    pip install -r requirements.txt
}

# Step 3: Check Data
Write-Host "`nStep 3: Checking data files..." -ForegroundColor Yellow
$dataPath = Join-Path $ProjectRoot "refinement\data\small\train.buggy-fixed.buggy"
if (Test-Path $dataPath) {
    $lineCount = (Get-Content $dataPath | Measure-Object -Line).Lines
    Write-Host "  ✅ Data found: $lineCount training examples" -ForegroundColor Green
} else {
    Write-Host "  ❌ Data not found! Please extract data.zip files" -ForegroundColor Red
    exit 1
}

# Step 4: Check Parser
Write-Host "`nStep 4: Checking tree-sitter parsers..." -ForegroundColor Yellow
$parserPath = Join-Path $ProjectRoot "parser\my-languages.so"
if (Test-Path $parserPath) {
    Write-Host "  ✅ Parsers built successfully" -ForegroundColor Green
} else {
    Write-Host "  ⚠️  Parsers not found. Building..." -ForegroundColor Yellow
    Set-Location (Join-Path $ProjectRoot "parser")
    python build.py
    Set-Location $ProjectRoot
    if (Test-Path $parserPath) {
        Write-Host "  ✅ Parsers built successfully" -ForegroundColor Green
    } else {
        Write-Host "  ❌ Parser build failed" -ForegroundColor Red
        exit 1
    }
}

if ($SetupOnly) {
    Write-Host "`n✅ Setup completed successfully!" -ForegroundColor Green
    Write-Host 'You can now run training with: .\quick_start.ps1 -Mode quick_test' -ForegroundColor Cyan
    exit 0
}

# Step 5: Create results directory
Write-Host "`nStep 5: Creating results directory..." -ForegroundColor Yellow
$resultsDir = Join-Path $ProjectRoot "results"
if (-not (Test-Path $resultsDir)) {
    New-Item -ItemType Directory -Path $resultsDir | Out-Null
}
Write-Host "  ✅ Results directory: $resultsDir" -ForegroundColor Green

# Step 6: Run training
Write-Host "`n================================================================================================" -ForegroundColor Cyan
Write-Host "                                   STARTING TRAINING                                           " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""

switch ($Mode) {
    'quick_test' {
        Write-Host 'MODE: Quick Test (100 samples, approximately 5 minutes)' -ForegroundColor Magenta
        Write-Host "This is perfect for testing that everything works!" -ForegroundColor Gray
        Write-Host ""
        
        $outputDir = Join-Path $resultsDir "quick_test_rl"
        
        Write-Host "Running training..." -ForegroundColor Yellow
        Write-Host ""
        
        & .\.venv\Scripts\python.exe rl_train_complete.py `
            --model_name_or_path microsoft/graphcodebert-base `
            --train_filename refinement/data/small/train.buggy-fixed.buggy `
            --dev_filename refinement/data/small/valid.buggy-fixed.buggy `
            --output_dir $outputDir `
            --language java `
            --do_train --do_eval `
            --create_small_dataset --small_dataset_size 100 `
            --use_rl `
            --train_batch_size 2 `
            --num_train_epochs 2 `
            --rl_start_epoch 1 `
            --max_source_length 128 `
            --max_target_length 64 `
            --beam_size 3 `
            --warmup_steps 10 `
            --eval_steps 50
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n Quick test completed successfully!" -ForegroundColor Green
            Write-Host "Results saved to: $outputDir" -ForegroundColor Cyan
        } else {
            Write-Host "`n Training failed! Check the error messages above." -ForegroundColor Red
            exit 1
        }
    }
    
    'small_experiment' {
        Write-Host 'MODE: Small Experiment (5000 samples, approximately 2-3 hours)' -ForegroundColor Magenta
        Write-Host "This is recommended before full training!" -ForegroundColor Gray
        Write-Host ""
        
        $outputDir = Join-Path $resultsDir "refinement_rl_5k"
        
        Write-Host "Running training..." -ForegroundColor Yellow
        Write-Host ""
        
        & .\.venv\Scripts\python.exe rl_train_complete.py `
            --model_name_or_path microsoft/graphcodebert-base `
            --train_filename refinement/data/small/train.buggy-fixed.buggy `
            --dev_filename refinement/data/small/valid.buggy-fixed.buggy `
            --test_filename refinement/data/small/test.buggy-fixed.buggy `
            --output_dir $outputDir `
            --language java `
            --do_train --do_eval `
            --create_small_dataset --small_dataset_size 5000 `
            --use_rl `
            --train_batch_size 8 `
            --eval_batch_size 16 `
            --num_train_epochs 2 `
            --rl_start_epoch 3 `
            --learning_rate 5e-5 `
            --rl_learning_rate 1e-5 `
            --save_steps 500 `
            --eval_steps 500 `
            --early_stopping_patience 3
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n Small experiment completed successfully!" -ForegroundColor Green
            Write-Host "Results saved to: $outputDir" -ForegroundColor Cyan
            
            # Show results
            $configPath = Join-Path $outputDir "training_config.json"
            if (Test-Path $configPath) {
                Write-Host "`n Training Configuration:" -ForegroundColor Yellow
                Get-Content $configPath | ConvertFrom-Json | Format-List
            }
        } else {
            Write-Host "`n Training failed! Check the error messages above." -ForegroundColor Red
            exit 1
        }
    }
    
    'full_training' {
        Write-Host 'MODE: Full Training (46680 samples, approximately 8-10 hours)' -ForegroundColor Magenta
        Write-Host 'This will train on the complete small dataset!' -ForegroundColor Gray
        Write-Host ""
        
        $confirmation = Read-Host "This will take several hours. Continue? (yes/no)"
        if ($confirmation -ne 'yes') {
            Write-Host "Cancelled." -ForegroundColor Yellow
            exit 0
        }
        
        $outputDir = Join-Path $resultsDir "refinement_rl_full"
        
        Write-Host "Running training..." -ForegroundColor Yellow
        Write-Host ""
        
        & .\.venv\Scripts\python.exe rl_train_complete.py `
            --model_name_or_path microsoft/graphcodebert-base `
            --train_filename refinement/data/small/train.buggy-fixed.buggy `
            --dev_filename refinement/data/small/valid.buggy-fixed.buggy `
            --test_filename refinement/data/small/test.buggy-fixed.buggy `
            --output_dir $outputDir `
            --language java `
            --do_train --do_eval --do_test `
            --use_rl `
            --max_source_length 320 `
            --max_target_length 256 `
            --beam_size 10 `
            --train_batch_size 8 `
            --eval_batch_size 16 `
            --learning_rate 5e-5 `
            --rl_learning_rate 1e-5 `
            --num_train_epochs 2 `
            --rl_start_epoch 5 `
            --warmup_steps 1000 `
            --save_steps 2000 `
            --eval_steps 2000 `
            --early_stopping_patience 5
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "`n Full training completed successfully!" -ForegroundColor Green
            Write-Host "Results saved to: $outputDir" -ForegroundColor Cyan
            
            # Compare with baseline
            Write-Host "`n Comparing with GraphCodeBERT baseline..." -ForegroundColor Yellow
            Write-Host 'Baseline BLEU: 80.02' -ForegroundColor Gray
            $bestBleuPath = Join-Path $outputDir "checkpoint-best-bleu"
            Write-Host "Your results are in: $bestBleuPath" -ForegroundColor Gray
        } else {
            Write-Host "`n Training failed! Check the error messages above." -ForegroundColor Red
            exit 1
        }
    }
}

Write-Host "" -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host "                                   TRAINING COMPLETE                                           " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Yellow
Write-Host ('  1. Check results in: ' + $resultsDir) -ForegroundColor Gray
Write-Host '  2. Compare with baseline (BLEU: 80.02)' -ForegroundColor Gray
Write-Host '  3. If satisfied, try: .\quick_start.ps1 -Mode full_training' -ForegroundColor Gray
Write-Host ""
Write-Host 'For help: Get-Help .\quick_start.ps1 -Detailed' -ForegroundColor Cyan
Write-Host ""
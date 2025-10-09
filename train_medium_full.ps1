# RL-Enhanced GraphCodeBERT - Medium Dataset Full Training
# This script trains on the medium dataset (52,364 examples) with 2 epochs

param(
    [Parameter(Mandatory=$false)]
    [int]$BatchSize = 8,
    
    [Parameter(Mandatory=$false)]
    [int]$EvalBatchSize = 16,
    
    [Parameter(Mandatory=$false)]
    [int]$NumEpochs = 2,
    
    [Parameter(Mandatory=$false)]
    [switch]$SkipConfirmation
)

$ProjectRoot = $PSScriptRoot
if (-not $ProjectRoot) {
    $ProjectRoot = Split-Path -Parent -Path $MyInvocation.MyCommand.Definition
}
Set-Location $ProjectRoot

Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host "                RL-Enhanced GraphCodeBERT - Medium Dataset Training                            " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""

# Check if medium dataset exists
$mediumTrainPath = Join-Path $ProjectRoot "refinement\data\medium\train.buggy-fixed.buggy"
$mediumValidPath = Join-Path $ProjectRoot "refinement\data\medium\valid.buggy-fixed.buggy"
$mediumTestPath = Join-Path $ProjectRoot "refinement\data\medium\test.buggy-fixed.buggy"

if (-not (Test-Path $mediumTrainPath)) {
    Write-Host "ERROR: Medium training dataset not found at: $mediumTrainPath" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $mediumValidPath)) {
    Write-Host "ERROR: Medium validation dataset not found at: $mediumValidPath" -ForegroundColor Red
    exit 1
}

# Count examples
$trainLines = (Get-Content $mediumTrainPath | Measure-Object -Line).Lines
$validLines = (Get-Content $mediumValidPath | Measure-Object -Line).Lines

Write-Host "Dataset Information:" -ForegroundColor Yellow
Write-Host "  Training examples: $trainLines" -ForegroundColor Gray
Write-Host "  Validation examples: $validLines" -ForegroundColor Gray
Write-Host "  Batch size: $BatchSize" -ForegroundColor Gray
Write-Host "  Eval batch size: $EvalBatchSize" -ForegroundColor Gray
Write-Host "  Number of epochs: $NumEpochs" -ForegroundColor Gray
Write-Host ""

# Calculate estimated time
$batchesPerEpoch = [math]::Ceiling($trainLines / $BatchSize)
$estimatedSecondsPerBatch = 1.5  # Conservative estimate
$estimatedHours = ($batchesPerEpoch * $NumEpochs * $estimatedSecondsPerBatch) / 3600

Write-Host "Estimated Training Time:" -ForegroundColor Yellow
Write-Host "  Batches per epoch: $batchesPerEpoch" -ForegroundColor Gray
Write-Host "  Total batches: $($batchesPerEpoch * $NumEpochs)" -ForegroundColor Gray
Write-Host "  Estimated duration: $([math]::Round($estimatedHours, 1)) hours" -ForegroundColor Gray
Write-Host ""

# Confirmation prompt
if (-not $SkipConfirmation) {
    Write-Host "This training will take approximately $([math]::Round($estimatedHours, 1)) hours." -ForegroundColor Magenta
    $confirmation = Read-Host "Do you want to continue? (yes/no)"
    if ($confirmation -ne 'yes') {
        Write-Host "Training cancelled." -ForegroundColor Yellow
        exit 0
    }
    Write-Host ""
}

# Create results directory with timestamp
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$resultsDir = Join-Path $ProjectRoot "results"
$outputDir = Join-Path $resultsDir "medium_full_${NumEpochs}ep_$timestamp"

Write-Host "Creating output directory: $outputDir" -ForegroundColor Yellow
New-Item -ItemType Directory -Path $outputDir -Force | Out-Null

# Create log file path
$logFile = Join-Path $outputDir "training.log"
Write-Host "Log file will be saved to: $logFile" -ForegroundColor Yellow
Write-Host ""

Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host "                                STARTING TRAINING                                              " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""

# Set environment variables for better progress bar display
$env:PYTHONUNBUFFERED = "1"
$env:TERM = "xterm"

# Run training with proper logging
& .\.venv\Scripts\python.exe rl_train_complete.py `
    --model_name_or_path microsoft/graphcodebert-base `
    --train_filename refinement/data/medium/train.buggy-fixed.buggy `
    --dev_filename refinement/data/medium/valid.buggy-fixed.buggy `
    --test_filename refinement/data/medium/test.buggy-fixed.buggy `
    --output_dir $outputDir `
    --log_file $logFile `
    --language java `
    --do_train --do_eval `
    --use_rl `
    --max_source_length 320 `
    --max_target_length 256 `
    --beam_size 10 `
    --train_batch_size $BatchSize `
    --eval_batch_size $EvalBatchSize `
    --num_workers 6 `
    --learning_rate 5e-5 `
    --rl_learning_rate 1e-5 `
    --num_train_epochs $NumEpochs `
    --rl_start_epoch 1 `
    --warmup_steps 1000 `
    --save_steps 2000 `
    --eval_steps 2000 `
    --early_stopping_patience 3

$exitCode = $LASTEXITCODE

Write-Host ""
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host "                              TRAINING COMPLETED                                               " -ForegroundColor Cyan
Write-Host "================================================================================================" -ForegroundColor Cyan
Write-Host ""

if ($exitCode -eq 0) {
    Write-Host "SUCCESS: Training completed successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Results saved to: $outputDir" -ForegroundColor Cyan
    Write-Host "Log file: $logFile" -ForegroundColor Cyan
    Write-Host ""
    
    # Check for best model
    $bestBleuPath = Join-Path $outputDir "checkpoint-best-bleu"
    if (Test-Path $bestBleuPath) {
        Write-Host "Best model saved at: $bestBleuPath" -ForegroundColor Green
    }
    
    # Show configuration
    $configPath = Join-Path $outputDir "training_config.json"
    if (Test-Path $configPath) {
        Write-Host ""
        Write-Host "Training Configuration:" -ForegroundColor Yellow
        $config = Get-Content $configPath | ConvertFrom-Json
        Write-Host "  Model: $($config.training_args.model_name_or_path)" -ForegroundColor Gray
        Write-Host "  Training examples: $trainLines" -ForegroundColor Gray
        Write-Host "  Epochs completed: $NumEpochs" -ForegroundColor Gray
        Write-Host "  Batch size: $BatchSize" -ForegroundColor Gray
    }
    
    Write-Host ""
    Write-Host "Next Steps:" -ForegroundColor Yellow
    Write-Host "  1. Review the training log: $logFile" -ForegroundColor Gray
    Write-Host "  2. Check the model checkpoints in: $outputDir" -ForegroundColor Gray
    Write-Host "  3. Use the best model for evaluation or inference" -ForegroundColor Gray
    
} else {
    Write-Host "ERROR: Training failed!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Check the log file for details: $logFile" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

Write-Host ""

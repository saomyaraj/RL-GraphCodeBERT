# GraphCodeBERT Training Script - Simplified
# All hyperparameters are now in train_rl.py (TrainingConfig class)
# This script just handles basic execution

param(
    [string]$Dataset = "small",
    [int]$Epochs = 15,
    [int]$BatchSize = 128
)

Write-Host "=== GraphCodeBERT RL Training ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Configuration:" -ForegroundColor Yellow
Write-Host "  Dataset: $Dataset"
Write-Host "  Epochs: $Epochs"
Write-Host "  Batch Size: $BatchSize"
Write-Host "  (Other params from TrainingConfig in train_rl.py)"
Write-Host ""

# Activate virtual environment
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment..." -ForegroundColor Green
    & .\.venv\Scripts\Activate.ps1
}
else {
    Write-Host "Warning: Virtual environment not found" -ForegroundColor Red
}

# Set output directory with timestamp
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutputDir = ".\results\${Dataset}_${Epochs}ep_$Timestamp"

Write-Host "Output directory: $OutputDir" -ForegroundColor Green
Write-Host ""

# Simple training command - all hyperparameters from TrainingConfig
python train_rl.py `
    --do_train `
    --do_eval `
    --train_filename "refinement/data/$Dataset/train.buggy-fixed.buggy" `
    --dev_filename "refinement/data/$Dataset/valid.buggy-fixed.buggy" `
    --test_filename "refinement/data/$Dataset/test.buggy-fixed.buggy" `
    --output_dir $OutputDir `
    --num_train_epochs $Epochs `
    --train_batch_size $BatchSize `
    --eval_batch_size $BatchSize

Write-Host ""
Write-Host "=== Training Complete ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "View results with TensorBoard:" -ForegroundColor Yellow
Write-Host "  tensorboard --logdir $OutputDir" -ForegroundColor White
Write-Host ""
Write-Host "To modify hyperparameters:" -ForegroundColor Yellow
Write-Host "  Edit TrainingConfig class in train_rl.py (lines 37-95)" -ForegroundColor White
Write-Host ""

# GraphCodeBERT Training Script
# Supports both Windows (PowerShell) and Unix (bash via WSL)

param(
    [string]$Dataset = "small",
    [int]$Epochs = 20,
    [int]$BatchSize = 64,
    [float]$LearningRate = 1e-5
)

Write-Host "=== GraphCodeBERT RL Training ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Configuration:" -ForegroundColor Yellow
Write-Host "  Dataset: $Dataset"
Write-Host "  Epochs: $Epochs"
Write-Host "  Batch Size: $BatchSize"
Write-Host "  Learning Rate: $LearningRate"
Write-Host ""

# Activate virtual environment
if (Test-Path ".\.venv\Scripts\Activate.ps1") {
    Write-Host "Activating virtual environment..." -ForegroundColor Green
    & .\.venv\Scripts\Activate.ps1
} else {
    Write-Host "Warning: Virtual environment not found" -ForegroundColor Red
}

# Set output directory with timestamp
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutputDir = ".\results\${Dataset}_${Epochs}ep_$Timestamp"

Write-Host "Output directory: $OutputDir" -ForegroundColor Green
Write-Host ""

# Training command
python train_rl.py `
    --do_train `
    --do_eval `
    --train_filename "refinement/data/$Dataset/train.buggy-fixed.buggy" `
    --dev_filename "refinement/data/$Dataset/valid.buggy-fixed.buggy" `
    --test_filename "refinement/data/$Dataset/test.buggy-fixed.buggy" `
    --output_dir $OutputDir `
    --num_train_epochs $Epochs `
    --train_batch_size $BatchSize `
    --eval_batch_size $BatchSize `
    --learning_rate $LearningRate `
    --use_rl `
    --use_ppo `
    --rl_start_epoch 5 `
    --ppo_clip_ratio 0.2 `
    --ppo_epochs 4 `
    --gae_lambda 0.95 `
    --gamma 0.99 `
    --ppo_value_coef 0.5 `
    --ppo_entropy_coef 0.01 `
    --reward_weight_bleu 0.05 `
    --reward_weight_em 0.50 `
    --reward_weight_edit 0.30 `
    --reward_weight_anticopy 0.15 `
    --gradient_accumulation_steps 4 `
    --early_stopping_patience 15 `
    --fp16

Write-Host ""
Write-Host "=== Training Complete ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "View results with TensorBoard:" -ForegroundColor Yellow
Write-Host "  tensorboard --logdir $OutputDir" -ForegroundColor White
Write-Host ""
Write-Host "Check metrics:" -ForegroundColor Yellow
# RL-GraphCodeBERT Training Guide

## Dataset Information

This project contains two datasets in the `refinement/data/` directory:

### Small Dataset

- **Location**: `refinement/data/small/`
- **Training examples**: 46,680
- **Validation examples**: 5,835
- **Test examples**: 5,835
- **Use case**: Quick experiments and testing

### Medium Dataset

- **Location**: `refinement/data/medium/`
- **Training examples**: 52,364
- **Validation examples**: 6,545
- **Test examples**: 6,545
- **Use case**: Full training runs

## Training Scripts

### 1. Quick Test (100 samples)

**Purpose**: Verify everything works correctly
**Time**: ~5 minutes
**Command**:

```powershell
.\quick_start.ps1 -Mode quick_test
```

### 2. Small Experiment (5,000 samples)

**Purpose**: Run a meaningful experiment before full training
**Time**: ~2-3 hours
**Command**:

```powershell
.\quick_start.ps1 -Mode small_experiment
```

### 3. Full Training on Small Dataset (46,680 samples)

**Purpose**: Complete training on small dataset
**Time**: ~8-10 hours
**Command**:

```powershell
.\quick_start.ps1 -Mode full_training
```

### 4. Full Training on Medium Dataset (52,364 samples) ⭐ RECOMMENDED

**Purpose**: Train on the larger dataset with 2 epochs
**Time**: ~10-12 hours (estimated)
**Command**:

```powershell
.\train_medium_full.ps1
```

**Custom options**:

```powershell
# Custom batch size
.\train_medium_full.ps1 -BatchSize 16

# Custom number of epochs
.\train_medium_full.ps1 -NumEpochs 3

# Skip confirmation prompt
.\train_medium_full.ps1 -SkipConfirmation

# Combined
.\train_medium_full.ps1 -BatchSize 8 -NumEpochs 2 -SkipConfirmation
```

## Training Configuration

### Default Parameters (Medium Dataset)

- **Dataset**: `refinement/data/medium/`
- **Model**: `microsoft/graphcodebert-base`
- **Max source length**: 320 tokens
- **Max target length**: 256 tokens
- **Beam size**: 10
- **Train batch size**: 8
- **Eval batch size**: 16
- **Learning rate**: 5e-5
- **RL learning rate**: 1e-5
- **Number of epochs**: 2
- **RL start epoch**: 1 (RL enabled from epoch 1)
- **Warmup steps**: 1000
- **Evaluation steps**: 2000
- **Save steps**: 2000
- **Early stopping patience**: 3 epochs

## Logging

### Log Files

All training runs automatically create detailed log files:

- **Location**: `results/<experiment_name>/training.log`
- **Format**: Professional, structured, NO emojis
- **Content**:
  - Training configuration
  - System information (GPU, CUDA version, etc.)
  - Per-epoch training metrics
  - Evaluation results
  - Model checkpoints information
  - Time tracking

### Log File Structure

```
================================================================================
RL-Enhanced GraphCodeBERT Training Log
Started at: 2025-10-09 14:30:00
================================================================================

[Timestamp] | LEVEL    | Module | Message
--------------------------------------------------------------------------------
2025-10-09 14:30:01 | INFO     | __main__ | Device: cuda, GPU count: 1
2025-10-09 14:30:01 | INFO     | __main__ | PyTorch version: 2.5.1+cu121
2025-10-09 14:30:01 | INFO     | __main__ | GPU: NVIDIA GeForce RTX 3080
...
================================================================================
EPOCH 1 SUMMARY
================================================================================
Training:
  Time taken: 245.32 minutes (14719 seconds)
  Steps: 6546
  Average loss: 2.453167
  Average CE loss: 2.451234
Evaluation:
  Loss: 1.678945
  BLEU: 11.234567
  Exact Match: 0.000000
  Best model: YES
  Best BLEU so far: 11.234567
================================================================================
```

## Output Structure

After training, you'll find:

```
results/
└── medium_full_2ep_20251009_143000/
    ├── training.log              # Detailed training log
    ├── training_config.json      # Complete configuration
    ├── checkpoint-best-bleu/     # Best model by BLEU score
    │   ├── pytorch_model.bin
    │   ├── config.json
    │   ├── training_args.bin
    │   └── tokenizer files...
    ├── checkpoint-epoch-0/       # Checkpoint after epoch 1
    └── checkpoint-epoch-1/       # Checkpoint after epoch 2
```

## Monitoring Training

### Real-time Monitoring

Watch the console output for:

- Current epoch and step
- Loss values
- Learning rate
- RL status (enabled/disabled)
- Progress bars

### Log File Monitoring

Open another terminal and monitor the log:

```powershell
Get-Content results\<experiment_name>\training.log -Wait
```

Or use grep to filter:

```powershell
# Watch for evaluation results only
Get-Content results\<experiment_name>\training.log -Wait | Select-String "BLEU"

# Watch for epoch summaries
Get-Content results\<experiment_name>\training.log -Wait | Select-String "EPOCH.*SUMMARY"
```

## Troubleshooting

### Out of Memory (OOM)

If you get OOM errors:

```powershell
# Reduce batch size
.\train_medium_full.ps1 -BatchSize 4 -EvalBatchSize 8
```

### Training Too Slow

If training is too slow:

```powershell
# Increase batch size (if you have GPU memory)
.\train_medium_full.ps1 -BatchSize 16
```

### Want to Resume Training

If training is interrupted, you can modify the script to load from a checkpoint:

- Edit `train_medium_full.ps1`
- Add `--resume_from_checkpoint <path_to_checkpoint>` parameter

## Performance Expectations

### Baseline (GraphCodeBERT)

- BLEU score on CodeXGLUE refinement task: ~80.02

### RL-Enhanced Model (Target)

- Expected improvement: 2-5% over baseline
- Target BLEU: ~82-85

## System Requirements

### Minimum

- GPU: 8GB VRAM (NVIDIA GTX 1080 / RTX 2070)
- RAM: 16GB
- Storage: 10GB free space

### Recommended

- GPU: 12GB+ VRAM (NVIDIA RTX 3080 / RTX 4070)
- RAM: 32GB
- Storage: 20GB free space
- SSD for faster data loading

## Pre-Training Checklist

Before starting full training, verify:

- [ ] Quick test completed successfully
- [ ] GPU is recognized and CUDA is available
- [ ] Requirements are installed correctly
- [ ] Medium dataset files exist
- [ ] Sufficient disk space for checkpoints
- [ ] Tree-sitter parsers are built
- [ ] Results directory is writable

Run this command to check:

```powershell
.\quick_start.ps1 -SetupOnly
```

## Post-Training Steps

After training completes:

1. **Check the best model**:

   ```powershell
   cd results\<experiment_name>\checkpoint-best-bleu
   ls
   ```

2. **Review the training log**:

   ```powershell
   notepad results\<experiment_name>\training.log
   ```

3. **Compare BLEU scores**:
   - Check log file for final BLEU score
   - Compare with baseline (80.02)

4. **Test the model** (if needed):
   - Load the best checkpoint
   - Run inference on test set
   - Analyze prediction quality

## Tips for Better Results

1. **Use the medium dataset** for best performance
2. **Monitor early epochs** to catch issues quickly
3. **Check GPU utilization** - should be 90%+
4. **Save the log files** for analysis
5. **Compare multiple runs** if training with different hyperparameters

## Getting Help

If you encounter issues:

1. Check `training.log` for detailed error messages
2. Verify GPU memory usage: `nvidia-smi`
3. Check disk space: `Get-PSDrive C`
4. Review the error messages in console output

## Ready to Start?

Run the medium dataset training with:

```powershell
.\train_medium_full.ps1
```

Good luck with your training! 🚀

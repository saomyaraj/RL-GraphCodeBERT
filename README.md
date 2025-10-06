# RL-Enhanced GraphCodeBERT

A fine-tuned version of GraphCodeBERT that uses Reinforcement Learning (RL) to improve contextual embedding generation for code understanding tasks.

## Architecture

The core of this model enhances GraphCodeBERT by replacing its simple embedding averaging mechanism with learned policy networks.

### 1. Core RL Components

- **Contextual Embedding Policy**: Uses RL to learn optimal token-node interactions within the Data Flow Graph (DFG).
- **Adaptive Attention**: Employs policy networks for dynamic, context-aware attention weighting.
- **Cross-Modal Enhancement**: Improves the relationships between code tokens and DFG nodes.
- **Value Function**: Provides a baseline for advantage estimation during RL training.

### 2. Training Strategy

- **Curriculum Learning**: The model starts with standard supervised training and gradually introduces RL after a few epochs to ensure stability.
- **Policy Gradient**: Uses the REINFORCE algorithm to optimize policy networks based on reward signals.
- **Multi-Component Rewards**: The reward function combines multiple metrics to guide policy learning effectively.

  ```python
  reward = bleu_score + 0.1 * exact_match + 0.05 * length_penalty
  ```

## Getting Started

### 1. Install Dependencies

Install the required Python packages.

```bash
pip install torch transformers tree-sitter==0.20.4 tree-sitter-languages>=1.10.0 datasets
```

### 2. Build Parsers

The project uses `tree-sitter` to parse source code.

```bash
cd parser
python build.py
cd ..
```

### 3. Prepare Data

The training data for the refinement task is included in the repository. If it's not already unzipped, extract it.

```bash
cd refinement
unzip data.zip
cd ..
```

## Training

You can start training using the provided PowerShell script or by running the Python script directly.

### Option 1: PowerShell Script (Windows)

The script provides presets for different training durations.

```powershell
# Quick test (100 samples, ~5 minutes)
.\quick_start.ps1 -Mode quick_test

# Small experiment (5,000 samples, ~2-3 hours)
.\quick_start.ps1 -Mode small_experiment

# Full training (46,680 samples, ~8-10 hours)
.\quick_start.ps1 -Mode full_training
```

### Option 2: Direct Python Execution

For more control, run the training script directly with your desired parameters.

```bash
python rl_train_complete.py \
    --model_name_or_path microsoft/graphcodebert-base \
    --train_filename refinement/data/small/train.buggy-fixed.buggy \
    --dev_filename refinement/data/small/valid.buggy-fixed.buggy \
    --output_dir ./results/refinement_rl \
    --language java \
    --do_train --do_eval \
    --use_rl \
    --train_batch_size 8 \
    --num_train_epochs 30 \
    --rl_start_epoch 5
```

### Key Training Parameters

- `--use_rl`: Enable RL training.
- `--rl_start_epoch`: Epoch to activate RL (default: 5).
- `--rl_learning_rate`: Learning rate for RL components (default: 1e-5).
- `--rl_weight`: Weight for the RL loss component (default: 0.1).
- `--entropy_weight`: Entropy regularization to encourage exploration (default: 0.01).

## Evaluation

After training, you can view the evaluation metrics saved in the output directory.

```bash
# Linux/Mac
cat results/refinement_rl/checkpoint-best-bleu/eval_results.json

# Windows PowerShell
Get-Content results\refinement_rl\checkpoint-best-bleu\eval_results.json
```

## Key Implementation Details

### Data Flow Graph (DFG) Extraction

The system uses tree-sitter to parse source code and extract data flow information:

1. Parse code into an Abstract Syntax Tree (AST).
2. Extract variable definitions and usages.
3. Build data flow edges between related nodes.
4. Create a position mapping between tokens and DFG nodes.

### Policy Network Forward Pass

```text
1. Token Attention: Learn importance weights for each token.
2. Node Attention: Learn importance weights for each DFG node.
3. Cross-Attention: Compute token-node interactions.
4. Adaptive Weighting: Combine embeddings with learned weights.
5. Output: Enhanced contextual embeddings.
```

## License

This project follows the same license as the original GraphCodeBERT (MIT License).

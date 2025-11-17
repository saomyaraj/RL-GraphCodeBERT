# GraphCodeBERT for Code Refinement

GraphCodeBERT with PPO reinforcement learning for bug fixing.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build Parsers

```bash
cd parser
python build.py
cd ..
```

### 3. Train

**Windows (PowerShell):**

```powershell
.\train.ps1
```

**Linux/Mac/WSL:**

```bash
chmod +x train.sh
./train.sh
```

**Custom parameters:**

```powershell
# Windows
.\train.ps1 -Dataset medium -Epochs 20 -BatchSize 64 -LearningRate 1e-5

# Linux/Mac/WSL
./train.sh medium 20 64 1e-5
```

### 4. Monitor Training

```bash
tensorboard --logdir ./results
```

## Architecture

- **Model**: GraphCodeBERT encoder-decoder
- **RL Algorithm**: PPO (Proximal Policy Optimization)
- **Attention**: RoPE (Rotary Position Embedding)
- **Anti-Hacking**: Contrastive learning + multi-component rewards

### Reward Function

```python
reward = 0.05 * BLEU + 0.50 * ExactMatch + 0.30 * EditDistance + 0.15 * AntiCopy
```

This prevents reward hacking where the model copies input instead of fixing bugs.

## Files

- `train_rl.py` - Main training script
- `model.py` - Seq2Seq model with RL
- `rl_trainer.py` - PPO trainer and reward computer
- `rl_components.py` - RoPE attention and contrastive learning
- `rl_dataset.py` - Dataset loader (Windows-compatible)
- `bleu.py` - BLEU metric computation
- `train.ps1` / `train.sh` - Training scripts

## Expected Results

**Before (reward hacking):**

- BLEU: 85.7%
- Exact Match: 1.88%
- Problem: Model copies input

**After (with anti-hacking):**

- BLEU: 70-80%
- Exact Match: 40-60%
- Improvement: Model actually fixes bugs

## Citation

Based on GraphCodeBERT:

```
@article{guo2020graphcodebert,
  title={GraphCodeBERT: Pre-training Code Representations with Data Flow},
  author={Guo, Daya and Ren, Shuo and Lu, Shuai and Feng, Zhangyin and Tang, Duyu and Liu, Shujie and Zhou, Long and Duan, Nan and Svyatkovskiy, Alexey and Fu, Shengyu and others},
  journal={arXiv preprint arXiv:2009.08366},
  year={2020}
}
```

```text
1. Token Attention: Learn importance weights for each token.
2. Node Attention: Learn importance weights for each DFG node.
3. Cross-Attention: Compute token-node interactions.
4. Adaptive Weighting: Combine embeddings with learned weights.
5. Output: Enhanced contextual embeddings.
```

## License

This project follows the same license as the original GraphCodeBERT (MIT License).

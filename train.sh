#!/bin/bash
# GraphCodeBERT Training Script (Unix/WSL)

DATASET=${1:-medium}
EPOCHS=${2:-20}
BATCH_SIZE=${3:-64}
LEARNING_RATE=${4:-1e-5}

echo "=== GraphCodeBERT RL Training ==="
echo ""
echo "Configuration:"
echo "  Dataset: $DATASET"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo ""

# Activate virtual environment
if [ -f ".venv/bin/activate" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
elif [ -f ".venv/Scripts/activate" ]; then
    echo "Activating virtual environment (Windows)..."
    source .venv/Scripts/activate
else
    echo "Warning: Virtual environment not found"
fi

# Set output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="./results/${DATASET}_${EPOCHS}ep_${TIMESTAMP}"

echo "Output directory: $OUTPUT_DIR"
echo ""

# Training command
python train_rl.py \
    --do_train \
    --do_eval \
    --train_filename "refinement/data/$DATASET/train.buggy-fixed.buggy" \
    --dev_filename "refinement/data/$DATASET/valid.buggy-fixed.buggy" \
    --test_filename "refinement/data/$DATASET/test.buggy-fixed.buggy" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs "$EPOCHS" \
    --train_batch_size "$BATCH_SIZE" \
    --eval_batch_size "$BATCH_SIZE" \
    --learning_rate "$LEARNING_RATE" \
    --use_rl \
    --use_ppo \
    --rl_start_epoch 5 \
    --ppo_clip_ratio 0.2 \
    --ppo_epochs 4 \
    --gae_lambda 0.95 \
    --gamma 0.99 \
    --ppo_value_coef 0.5 \
    --ppo_entropy_coef 0.01 \
    --reward_weight_bleu 0.05 \
    --reward_weight_em 0.50 \
    --reward_weight_edit 0.30 \
    --reward_weight_anticopy 0.15 \
    --gradient_accumulation_steps 4 \
    --early_stopping_patience 15 \
    --fp16

echo ""
echo "=== Training Complete ==="
echo ""
echo "View results with TensorBoard:"
echo "  tensorboard --logdir $OUTPUT_DIR"
echo ""
echo "Check metrics:"
echo "  - BLEU: Should be 70-80% (lower than old 85.7%)"
echo "  - Exact Match: Should be 40-60% (vs old 1.88%)"
echo "  - Anti-Copy Reward: Should be > 0.5"

#!/bin/bash

set -e

echo "=== RL-Enhanced GraphCodeBERT Training ==="

# Configuration
TASK="refinement"  # refinement, translation, codesearch
SCALE="small"      # small, medium
MODEL_PATH="microsoft/graphcodebert-base"
OUTPUT_DIR="./saved_models/rl_enhanced_${TASK}_${SCALE}"
DATA_DIR="./refinement/data"

# RL Configuration
USE_RL=true
RL_START_EPOCH=2
RL_LEARNING_RATE=1e-5
RL_WEIGHT=0.1
ENTROPY_WEIGHT=0.01

# Training Configuration
LEARNING_RATE=1e-4
BATCH_SIZE=8
EVAL_BATCH_SIZE=16
EPOCHS=10
MAX_SOURCE_LENGTH=320
MAX_TARGET_LENGTH=256
BEAM_SIZE=10

# Small dataset configuration for testing
CREATE_SMALL_DATASET=true
SMALL_DATASET_SIZE=1000

# GPU Configuration
export CUDA_VISIBLE_DEVICES=0  # Use single GPU for small experiments

echo "Creating output directory..."
mkdir -p $OUTPUT_DIR

echo "Extracting data if needed..."
cd refinement
if [ -f "data.zip" ] && [ ! -d "data" ]; then
    echo "Extracting data.zip..."
    unzip -q data.zip
fi
cd ..

# Check if data exists
if [ ! -f "${DATA_DIR}/${SCALE}/train.buggy-fixed.buggy" ]; then
    echo "Error: Training data not found at ${DATA_DIR}/${SCALE}/train.buggy-fixed.buggy"
    echo "Available files in ${DATA_DIR}:"
    ls -la ${DATA_DIR}/ || echo "Data directory not found"
    exit 1
fi

# Prepare file paths
TRAIN_FILES="${DATA_DIR}/${SCALE}/train.buggy-fixed.buggy,${DATA_DIR}/${SCALE}/train.buggy-fixed.fixed"
DEV_FILES="${DATA_DIR}/${SCALE}/valid.buggy-fixed.buggy,${DATA_DIR}/${SCALE}/valid.buggy-fixed.fixed"
TEST_FILES="${DATA_DIR}/${SCALE}/test.buggy-fixed.buggy,${DATA_DIR}/${SCALE}/test.buggy-fixed.fixed"

echo "Training configuration:"
echo "  Task: $TASK"
echo "  Scale: $SCALE"
echo "  Model: $MODEL_PATH"
echo "  Output: $OUTPUT_DIR"
echo "  Use RL: $USE_RL"
echo "  RL Start Epoch: $RL_START_EPOCH"
echo "  Small Dataset: $CREATE_SMALL_DATASET (size: $SMALL_DATASET_SIZE)"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  RL Learning Rate: $RL_LEARNING_RATE"

# Training command
echo "Starting training..."
python rl_train.py \
    --model_name_or_path $MODEL_PATH \
    --config_name $MODEL_PATH \
    --tokenizer_name $MODEL_PATH \
    --train_filename "$TRAIN_FILES" \
    --dev_filename "$DEV_FILES" \
    --test_filename "$TEST_FILES" \
    --output_dir $OUTPUT_DIR \
    --do_train \
    --do_eval \
    --max_source_length $MAX_SOURCE_LENGTH \
    --max_target_length $MAX_TARGET_LENGTH \
    --beam_size $BEAM_SIZE \
    --train_batch_size $BATCH_SIZE \
    --eval_batch_size $EVAL_BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --num_train_epochs $EPOCHS \
    --warmup_steps 1000 \
    --save_steps 1000 \
    --seed 42 \
    $(if [ "$USE_RL" = true ]; then echo "--use_rl"; fi) \
    --rl_learning_rate $RL_LEARNING_RATE \
    --rl_weight $RL_WEIGHT \
    --rl_start_epoch $RL_START_EPOCH \
    --entropy_weight $ENTROPY_WEIGHT \
    $(if [ "$CREATE_SMALL_DATASET" = true ]; then echo "--create_small_dataset --small_dataset_size $SMALL_DATASET_SIZE"; fi) \
    2>&1 | tee $OUTPUT_DIR/train.log

echo "Training completed! Results saved to: $OUTPUT_DIR"

# Evaluation
if [ -f "$OUTPUT_DIR/pytorch_model.bin" ]; then
    echo "Running evaluation..."
    python rl_train.py \
        --model_name_or_path $OUTPUT_DIR \
        --config_name $MODEL_PATH \
        --tokenizer_name $MODEL_PATH \
        --dev_filename "$DEV_FILES" \
        --test_filename "$TEST_FILES" \
        --output_dir $OUTPUT_DIR \
        --do_eval \
        --do_test \
        --max_source_length $MAX_SOURCE_LENGTH \
        --max_target_length $MAX_TARGET_LENGTH \
        --beam_size $BEAM_SIZE \
        --eval_batch_size $EVAL_BATCH_SIZE \
        2>&1 | tee $OUTPUT_DIR/eval.log
    
    echo "Evaluation completed!"
else
    echo "Warning: Model not found for evaluation"
fi

echo "=== Training Summary ==="
echo "Check the following files for results:"
echo "  - Training log: $OUTPUT_DIR/train.log"
echo "  - Evaluation log: $OUTPUT_DIR/eval.log"
echo "  - Model checkpoint: $OUTPUT_DIR/pytorch_model.bin"
echo "  - Configuration: $OUTPUT_DIR/training_config.json"

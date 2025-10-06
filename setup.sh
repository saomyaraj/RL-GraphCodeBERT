#!/bin/bash

# RL-Enhanced GraphCodeBERT Quick Setup Script
echo "Setting up RL-Enhanced GraphCodeBERT..."

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "Python not found. Please install Python 3.7+ first."
    exit 1
fi

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Extract data if needed
echo "Extracting datasets..."
if [ -f "refinement/data.zip" ] && [ ! -d "refinement/data" ]; then
    cd refinement
    unzip -q data.zip
    echo "Extracted refinement data"
    cd ..
fi

if [ -f "translation/data.zip" ] && [ ! -d "translation/data" ]; then
    cd translation
    unzip -q data.zip
    echo "Extracted translation data"
    cd ..
fi

# Build tree-sitter parsers if needed
echo "Building tree-sitter parsers..."
cd parser
if [ ! -f "my-languages.so" ]; then
    bash build.sh
    echo "Built tree-sitter parsers"
else
    echo "Tree-sitter parsers already built"
fi
cd ..

# Test setup with a minimal example
echo "Testing setup..."
python -c "
import torch
import transformers
from tree_sitter import Language, Parser
from rl_enhanced_model import RLEnhancedSeq2Seq, ContextualEmbeddingPolicy
print('✓ All imports successful!')
print(f'✓ PyTorch version: {torch.__version__}')
print(f'✓ Transformers version: {transformers.__version__}')
print(f'✓ CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'✓ GPU count: {torch.cuda.device_count()}')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "Setup completed successfully!"
    echo ""
    echo "Quick start commands:"
    echo "1. Test with small dataset:"
    echo "   bash train_rl_refinement.sh"
    echo ""
    echo "2. Or run manually:"
    echo "   python rl_train_complete.py --help"
    echo ""
    echo "3. Check README.md for detailed instructions"
else
    echo "Setup failed. Please check error messages above."
    exit 1
fi

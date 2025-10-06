# Copyright (c) Microsoft Corporation.
# RL-Enhanced GraphCodeBERT Training Script
# Licensed under the MIT license.

import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import random
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import (
    AdamW, get_linear_schedule_with_warmup, 
    RobertaConfig, RobertaTokenizer, RobertaModel
)
from tqdm import tqdm
import logging
import json
from bleu import compute_bleu
from rl_enhanced_model import RLEnhancedSeq2Seq, ContextualEmbeddingPolicy

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class RLTrainer:
    """Reinforcement Learning Trainer for GraphCodeBERT"""
    
    def __init__(self, model, tokenizer, config, args):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.args = args
        
        # RL specific parameters
        self.rl_start_epoch = args.rl_start_epoch
        self.rl_update_freq = args.rl_update_freq
        self.reward_history = []
        
        # Optimizers
        self.setup_optimizers()
        
    def setup_optimizers(self):
        """Setup optimizers for different components"""
        # Main model parameters
        no_decay = ['bias', 'LayerNorm.weight']
        
        # Separate parameters for RL components
        rl_params = list(self.model.contextual_policy.parameters())
        main_params = [p for n, p in self.model.named_parameters() 
                      if not any(nd in n for nd in ['contextual_policy'])]
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay) and not any(nd in n for nd in ['contextual_policy'])],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.learning_rate
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay) and not any(nd in n for nd in ['contextual_policy'])],
                'weight_decay': 0.0,
                'lr': self.args.learning_rate
            },
            {
                'params': rl_params,
                'weight_decay': self.args.weight_decay,
                'lr': self.args.rl_learning_rate
            }
        ]
        
        self.optimizer = AdamW(optimizer_grouped_parameters, eps=self.args.adam_epsilon)
        
    def compute_codebleu_reward(self, predictions, references):
        """Compute CodeBLEU scores as rewards"""
        rewards = []
        
        for pred, ref in zip(predictions, references):
            # Convert token ids to strings
            pred_str = self.tokenizer.decode(pred, skip_special_tokens=True)
            ref_str = self.tokenizer.decode(ref, skip_special_tokens=True)
            
            # Compute BLEU score
            bleu_score = compute_bleu([ref_str.split()], pred_str.split())
            rewards.append(bleu_score)
        
        return torch.tensor(rewards, dtype=torch.float32)
    
    def train_step(self, batch, epoch):
        """Single training step with RL enhancement"""
        self.model.train()
        
        source_ids = batch['source_ids'].to(self.args.device)
        source_mask = batch['source_mask'].to(self.args.device) 
        position_idx = batch['position_idx'].to(self.args.device)
        attn_mask = batch['attn_mask'].to(self.args.device)
        target_ids = batch['target_ids'].to(self.args.device)
        target_mask = batch['target_mask'].to(self.args.device)
        
        # Enable RL training after certain epochs
        use_rl = epoch >= self.rl_start_epoch
        self.model.use_rl = use_rl
        
        if use_rl:
            # RL training mode
            outputs = self.model(
                source_ids=source_ids,
                source_mask=source_mask,
                position_idx=position_idx,
                attn_mask=attn_mask,
                target_ids=target_ids,
                target_mask=target_mask
            )
            
            if len(outputs) == 4:  # With RL info
                loss, ce_loss, active_loss, rl_info = outputs
                
                # Log RL metrics
                if rl_info:
                    self.reward_history.append(rl_info.get('avg_reward', 0))
                    
                    # Log every few steps
                    if hasattr(self, 'step') and self.step % 10 == 0:
                        logger.info(f"RL Metrics - Policy Loss: {rl_info.get('policy_loss', 0):.4f}, "
                                  f"Value Loss: {rl_info.get('value_loss', 0):.4f}, "
                                  f"Entropy: {rl_info.get('entropy', 0):.4f}, "
                                  f"Avg Reward: {rl_info.get('avg_reward', 0):.4f}")
            else:
                loss, ce_loss, active_loss = outputs
        else:
            # Standard training mode
            outputs = self.model(
                source_ids=source_ids,
                source_mask=source_mask,
                position_idx=position_idx,
                attn_mask=attn_mask,
                target_ids=target_ids,
                target_mask=target_mask
            )
            loss, ce_loss, active_loss = outputs
        
        return loss, ce_loss, active_loss
    
    def evaluate(self, eval_dataloader):
        """Evaluation with RL metrics"""
        self.model.eval()
        eval_loss = 0
        nb_eval_steps = 0
        
        all_predictions = []
        all_references = []
        
        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating"):
                source_ids = batch['source_ids'].to(self.args.device)
                source_mask = batch['source_mask'].to(self.args.device)
                position_idx = batch['position_idx'].to(self.args.device)
                attn_mask = batch['attn_mask'].to(self.args.device)
                target_ids = batch['target_ids'].to(self.args.device)
                target_mask = batch['target_mask'].to(self.args.device)
                
                # Disable RL for evaluation
                self.model.use_rl = False
                
                outputs = self.model(
                    source_ids=source_ids,
                    source_mask=source_mask,
                    position_idx=position_idx,
                    attn_mask=attn_mask,
                    target_ids=target_ids,
                    target_mask=target_mask
                )
                
                loss = outputs[0]
                eval_loss += loss.item()
                nb_eval_steps += 1
                
                # Generate predictions for BLEU calculation
                preds = self.model(
                    source_ids=source_ids,
                    source_mask=source_mask,
                    position_idx=position_idx,
                    attn_mask=attn_mask
                )
                
                all_predictions.extend(preds.cpu().numpy())
                all_references.extend(target_ids.cpu().numpy())
        
        eval_loss = eval_loss / nb_eval_steps
        
        # Compute BLEU scores
        bleu_scores = []
        for pred, ref in zip(all_predictions, all_references):
            pred_str = self.tokenizer.decode(pred[0], skip_special_tokens=True)
            ref_str = self.tokenizer.decode(ref, skip_special_tokens=True) 
            bleu_score = compute_bleu([ref_str.split()], pred_str.split())
            bleu_scores.append(bleu_score)
        
        avg_bleu = np.mean(bleu_scores)
        
        return {
            'eval_loss': eval_loss,
            'eval_bleu': avg_bleu,
            'avg_reward_history': np.mean(self.reward_history[-100:]) if self.reward_history else 0
        }

def create_small_dataset(data_path, output_path, sample_size=1000):
    """Create a small sample dataset for testing"""
    logger.info(f"Creating small dataset with {sample_size} samples...")
    
    if not os.path.exists(data_path):
        logger.error(f"Data path {data_path} does not exist!")
        return False
    
    # Read the full dataset
    with open(data_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Sample random lines
    if len(lines) > sample_size:
        sampled_lines = random.sample(lines, sample_size)
    else:
        sampled_lines = lines
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Write sampled data
    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(sampled_lines)
    
    logger.info(f"Created small dataset: {output_path} with {len(sampled_lines)} samples")
    return True

def main():
    parser = argparse.ArgumentParser()
    
    # Model arguments
    parser.add_argument("--model_name_or_path", default="microsoft/graphcodebert-base", type=str)
    parser.add_argument("--config_name", default="microsoft/graphcodebert-base", type=str)
    parser.add_argument("--tokenizer_name", default="microsoft/graphcodebert-base", type=str)
    
    # Data arguments
    parser.add_argument("--train_filename", default=None, type=str, required=True)
    parser.add_argument("--dev_filename", default=None, type=str, required=True)
    parser.add_argument("--test_filename", default=None, type=str)
    parser.add_argument("--output_dir", default="./output", type=str, required=True)
    
    # Training arguments
    parser.add_argument("--do_train", action='store_true')
    parser.add_argument("--do_eval", action='store_true')
    parser.add_argument("--do_test", action='store_true')
    parser.add_argument("--create_small_dataset", action='store_true', help="Create small dataset for testing")
    parser.add_argument("--small_dataset_size", default=1000, type=int, help="Size of small dataset")
    
    # Model parameters
    parser.add_argument("--max_source_length", default=320, type=int)
    parser.add_argument("--max_target_length", default=256, type=int)
    parser.add_argument("--beam_size", default=10, type=int)
    
    # Training parameters
    parser.add_argument("--train_batch_size", default=8, type=int)
    parser.add_argument("--eval_batch_size", default=8, type=int)
    parser.add_argument("--learning_rate", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--num_train_epochs", default=10, type=int)
    parser.add_argument("--warmup_steps", default=1000, type=int)
    parser.add_argument("--save_steps", default=1000, type=int)
    parser.add_argument("--seed", default=42, type=int)
    
    # RL-specific parameters
    parser.add_argument("--use_rl", action='store_true', help="Enable RL training")
    parser.add_argument("--rl_learning_rate", default=1e-5, type=float, help="Learning rate for RL components")
    parser.add_argument("--rl_weight", default=0.1, type=float, help="Weight for RL loss")
    parser.add_argument("--rl_start_epoch", default=3, type=int, help="Epoch to start RL training")
    parser.add_argument("--rl_update_freq", default=5, type=int, help="Frequency of RL updates")
    parser.add_argument("--entropy_weight", default=0.01, type=float, help="Entropy regularization weight")
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.n_gpu = torch.cuda.device_count()
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load tokenizer and config
    tokenizer = RobertaTokenizer.from_pretrained(args.tokenizer_name)
    config = RobertaConfig.from_pretrained(args.config_name)
    
    # Add special tokens for decoder
    special_tokens = ["<mask0>"]
    tokenizer.add_tokens(special_tokens)
    
    # Create small dataset if requested
    if args.create_small_dataset:
        train_files = args.train_filename.split(',')
        dev_files = args.dev_filename.split(',')
        
        small_train_files = []
        small_dev_files = []
        
        for i, train_file in enumerate(train_files):
            small_train_file = train_file.replace('.', f'_small_{args.small_dataset_size}.')
            if create_small_dataset(train_file, small_train_file, args.small_dataset_size):
                small_train_files.append(small_train_file)
        
        for i, dev_file in enumerate(dev_files):
            small_dev_file = dev_file.replace('.', f'_small_{args.small_dataset_size//4}.')
            if create_small_dataset(dev_file, small_dev_file, args.small_dataset_size//4):
                small_dev_files.append(small_dev_file)
        
        args.train_filename = ','.join(small_train_files)
        args.dev_filename = ','.join(small_dev_files)
        
        logger.info(f"Using small datasets: train={args.train_filename}, dev={args.dev_filename}")
    
    # Load model
    encoder = RobertaModel.from_pretrained(args.model_name_or_path, config=config)
    encoder.resize_token_embeddings(len(tokenizer))
    
    # Decoder configuration
    decoder_layer = nn.TransformerDecoderLayer(
        d_model=config.hidden_size,
        nhead=config.num_attention_heads
    )
    decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
    
    # RL configuration
    rl_config = {
        'use_rl': args.use_rl,
        'rl_weight': args.rl_weight,
        'entropy_weight': args.entropy_weight,
        'max_buffer_size': 1000
    }
    
    # Create RL-enhanced model
    model = RLEnhancedSeq2Seq(
        encoder=encoder,
        decoder=decoder,
        config=config,
        beam_size=args.beam_size,
        max_length=args.max_target_length,
        sos_id=tokenizer.cls_token_id,
        eos_id=tokenizer.sep_token_id,
        rl_config=rl_config
    )
    
    model.to(device)
    
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    
    logger.info(f"Model created with RL enhancement: {args.use_rl}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Save configuration
    config_to_save = {
        'model_config': config.to_dict(),
        'rl_config': rl_config,
        'training_args': vars(args)
    }
    
    with open(os.path.join(args.output_dir, 'training_config.json'), 'w') as f:
        json.dump(config_to_save, f, indent=2)
    
    logger.info(f"Training configuration saved to {args.output_dir}/training_config.json")
    logger.info("RL-Enhanced GraphCodeBERT setup complete!")
    
    # Here you would add the actual training loop with your dataset
    # This is a framework - you'll need to implement the specific dataset loading
    # and training loop based on your data format

if __name__ == "__main__":
    main()

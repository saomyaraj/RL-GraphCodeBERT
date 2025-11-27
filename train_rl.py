# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import argparse
import os
import sys
import re
import torch
import torch.nn as nn
import numpy as np
import random
import json
import time
import math
import warnings
import shutil
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import (
    get_linear_schedule_with_warmup, 
    RobertaConfig, RobertaTokenizer, RobertaModel
)
from torch.optim import AdamW
from tqdm import tqdm
import logging
from bleu import compute_bleu
from model import Seq2Seq
from rl_dataset import CodeRefinementDataset, create_data_loader, evaluate_predictions
from rl_trainer import Trainer, RewardComputer

# Suppress known non-critical warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='tree_sitter')
warnings.filterwarnings('ignore', category=FutureWarning, module='transformers.tokenization_utils_base')

# Logger will be configured in main() to support file logging
logger = logging.getLogger(__name__)

# =============================================================================
# CENTRALIZED HYPERPARAMETERS CONFIGURATION
# =============================================================================

class TrainingConfig:
    """Centralized configuration for all hyperparameters"""
    
    # =========================================================================
    # LEARNING RATES
    # =========================================================================
    LEARNING_RATE = 2e-5              # Main learning rate
    RL_LEARNING_RATE = 2e-5           # RL component learning rate
    WARMUP_STEPS = 500                # Warmup steps
    
    # =========================================================================
    # TRAINING PARAMETERS
    # =========================================================================
    TRAIN_BATCH_SIZE = 128            # Training batch size (maximized for GPU utilization)
    EVAL_BATCH_SIZE = 128             # Evaluation batch size
    NUM_TRAIN_EPOCHS = 15             # Total training epochs
    GRADIENT_ACCUMULATION_STEPS = 1   # Gradient accumulation steps (1 = update every step for max GPU utilization)
    MAX_GRAD_NORM = 1.0               # Gradient clipping threshold
    EARLY_STOPPING_PATIENCE = 10      # Early stopping patience
    
    # =========================================================================
    # RL PARAMETERS
    # =========================================================================
    RL_START_EPOCH = 5                # Epoch to start RL training
    RL_WEIGHT = 0.1                   # Weight for RL loss
    ENTROPY_WEIGHT = 0.01             # Entropy bonus weight
    CONTRASTIVE_WEIGHT = 0.1          # Contrastive learning weight
    
    # =========================================================================
    # PPO PARAMETERS
    # =========================================================================
    PPO_CLIP_RATIO = 0.2              # PPO clipping epsilon
    PPO_VALUE_COEF = 0.5              # Value function coefficient
    PPO_ENTROPY_COEF = 0.01           # Entropy bonus coefficient
    PPO_EPOCHS = 4                    # PPO optimization epochs
    GAE_LAMBDA = 0.95                 # GAE lambda
    GAMMA = 0.95                      # Discount factor
    
    # =========================================================================
    # REWARD WEIGHTS (Anti-Reward-Hacking)
    # CRITICAL: These weights prevent the model from copying input
    # =========================================================================
    REWARD_WEIGHT_BLEU = 0.03         # BLEU similarity
    REWARD_WEIGHT_EM = 0.60           # Exact Match
    REWARD_WEIGHT_EDIT = 0.25         # Edit distance
    REWARD_WEIGHT_ANTICOPY = 0.12     # Anti-copy penalty
    
    # Weights must sum to 1.0 for balanced rewards
    @classmethod
    def validate_reward_weights(cls):
        total = (cls.REWARD_WEIGHT_BLEU + cls.REWARD_WEIGHT_EM + 
                cls.REWARD_WEIGHT_EDIT + cls.REWARD_WEIGHT_ANTICOPY)
        assert abs(total - 1.0) < 0.01, f"Reward weights must sum to 1.0, got {total}"
    
    # =========================================================================
    # MODEL PARAMETERS
    # =========================================================================
    MAX_SOURCE_LENGTH = 320           # Max source code length
    MAX_TARGET_LENGTH = 256           # Max target code length
    DATA_FLOW_LENGTH = 64             # Data flow graph length
    BEAM_SIZE = 10                    # Beam search size
    
    # =========================================================================
    # OTHER PARAMETERS
    # =========================================================================
    SEED = 42                         # Random seed
    NUM_WORKERS = 0                   # DataLoader workers (0 for Windows - avoids multiprocessing pickle errors)
    WEIGHT_DECAY = 0.01               # Weight decay
    ADAM_EPSILON = 1e-8               # Adam epsilon
    FP16 = True                       # Mixed precision training

# Validate configuration on import
TrainingConfig.validate_reward_weights()

def setup_logging(log_file=None):
    """
    Setup logging configuration with both console and file handlers
    NO emojis - professional logging only
    """
    # Remove any existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    # Create formatters
    detailed_formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    console_formatter = logging.Formatter(
        fmt='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)
    
    # File handler (if log file is specified)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)  # More detailed logs in file
        file_handler.setFormatter(detailed_formatter)
        root_logger.addHandler(file_handler)
        
        # Write header to log file
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("="*100 + "\n")
            f.write("RL-Enhanced GraphCodeBERT Training Log\n")
            f.write(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*100 + "\n\n")
        
        logger.info(f"Logging to file: {log_file}")
    
    return root_logger

def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class RLTrainer:
    """Complete RL Trainer for GraphCodeBERT with PPO support"""
    
    def __init__(self, model, tokenizer, config, args):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.args = args
        
        # RL specific parameters
        self.rl_start_epoch = args.rl_start_epoch
        self.reward_history = []
        self.best_bleu = 0.0
        self.best_loss = float('inf')  # Track best loss
        self.patience = 0
        self.max_patience = getattr(args, 'early_stopping_patience', 5)
        
        # Setup TensorBoard writer
        self.writer = SummaryWriter(log_dir=args.output_dir) if hasattr(args, 'output_dir') else None
        logger.info(f"TensorBoard logging enabled: {self.writer is not None}")
        
        # Mixed precision training
        self.use_amp = getattr(args, 'fp16', False) and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        if self.use_amp:
            logger.info("Mixed precision (AMP) training enabled - using FP16")
        
        # Gradient accumulation
        self.gradient_accumulation_steps = getattr(args, 'gradient_accumulation_steps', 1)
        if self.gradient_accumulation_steps > 1:
            logger.info(f"Gradient accumulation enabled: {self.gradient_accumulation_steps} steps")
        
        # Setup optimizers
        self.setup_optimizers()
        
        # Setup scheduler
        self.setup_scheduler()
        
        # Initialize PPO trainer
        ppo_config = {
            'ppo_clip_ratio': getattr(args, 'ppo_clip_ratio', 0.2),
            'ppo_value_coef': getattr(args, 'ppo_value_coef', 0.5),
            'ppo_entropy_coef': getattr(args, 'ppo_entropy_coef', 0.01),
            'max_grad_norm': args.max_grad_norm,
            'ppo_epochs': getattr(args, 'ppo_epochs', 4),
            'gae_lambda': getattr(args, 'gae_lambda', 0.95),
            'gamma': getattr(args, 'gamma', 0.99),
        }
        self.ppo_trainer = Trainer(model, ppo_config)
        logger.info(f"PPO trainer initialized with config: {ppo_config}")
        
        reward_config = {
            'reward_weight_bleu': getattr(args, 'reward_weight_bleu', 0.05),
            'reward_weight_em': getattr(args, 'reward_weight_em', 0.50),
            'reward_weight_edit': getattr(args, 'reward_weight_edit', 0.30),
            'reward_weight_anticopy': getattr(args, 'reward_weight_anticopy', 0.15),
        }
        self.reward_computer = RewardComputer(tokenizer, reward_config)
        logger.info(f"Advanced reward computer initialized")
        logger.info(f"Reward weights: BLEU={reward_config['reward_weight_bleu']:.0%}, "
                   f"EM={reward_config['reward_weight_em']:.0%}, "
                   f"Edit={reward_config['reward_weight_edit']:.0%}, "
                   f"AntiCopy={reward_config['reward_weight_anticopy']:.0%}")

        
    def setup_optimizers(self):
        """Setup optimizers for different components"""
        no_decay = ['bias', 'LayerNorm.weight']
        
        # Separate RL parameters
        rl_param_names = [n for n, p in self.model.named_parameters() 
                         if 'contextual_policy' in n]
        
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if not any(nd in n for nd in no_decay) and n not in rl_param_names],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.learning_rate
            },
            {
                'params': [p for n, p in self.model.named_parameters() 
                          if any(nd in n for nd in no_decay) and n not in rl_param_names],
                'weight_decay': 0.0,
                'lr': self.args.learning_rate
            },
            {
                'params': [p for n, p in self.model.named_parameters() if n in rl_param_names],
                'weight_decay': self.args.weight_decay,
                'lr': self.args.rl_learning_rate
            }
        ]
        
        self.optimizer = AdamW(optimizer_grouped_parameters, eps=self.args.adam_epsilon)
        
    def setup_scheduler(self):
        """Setup learning rate scheduler with warmup and plateau detection"""
        # Estimate total steps
        if hasattr(self.args, 'train_dataloader'):
            t_total = len(self.args.train_dataloader) * self.args.num_train_epochs
        else:
            t_total = self.args.num_train_epochs * 1000  # Rough estimate
        
        # Primary scheduler: linear warmup
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=t_total
        )
        
        # IMPROVEMENT #1: Secondary scheduler - reduce LR on plateau
        self.plateau_scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',  # maximize BLEU
            factor=0.5,  # reduce LR by half
            patience=5,  # wait 5 epochs before reducing
            verbose=True,
            min_lr=1e-7
        )
        logger.info("Learning rate scheduler initialized with plateau detection")
    
    def compute_rewards(self, predictions, targets):
        """Compute rewards for RL training"""
        rewards = []
        
        for pred, target in zip(predictions, targets):
            # Convert tensors to strings
            if torch.is_tensor(pred):
                pred_tokens = pred.cpu().numpy()
                pred_str = self.tokenizer.decode(pred_tokens, skip_special_tokens=True)
            else:
                pred_str = str(pred)
            
            if torch.is_tensor(target):
                target_tokens = target.cpu().numpy()
                target_str = self.tokenizer.decode(target_tokens, skip_special_tokens=True)
            else:
                target_str = str(target)
            
            # Compute BLEU score as reward
            bleu_score = compute_bleu([target_str.split()], pred_str.split())
            
            # Additional rewards
            exact_match = 1.0 if pred_str.strip() == target_str.strip() else 0.0
            length_penalty = math.exp(-abs(len(pred_str.split()) - len(target_str.split())) / max(len(target_str.split()), 1))
            
            # Combined reward
            reward = bleu_score + 0.1 * exact_match + 0.05 * length_penalty
            rewards.append(reward)
        
        return torch.tensor(rewards, dtype=torch.float32, device=self.args.device)
    
    def train_step(self, batch, epoch, step):
        """Single training step with PPO-enhanced RL"""
        self.model.train()
        
        # Move batch to device
        for key in batch:
            if torch.is_tensor(batch[key]):
                batch[key] = batch[key].to(self.args.device)
        
        # Enable RL after certain epochs
        use_rl = epoch >= self.rl_start_epoch and self.args.use_rl
        
        if hasattr(self.model, 'module'):
            self.model.module.use_rl = use_rl
        else:
            self.model.use_rl = use_rl
        
        # Mixed precision forward pass
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            outputs = self.model(
                source_ids=batch['source_ids'],
                source_mask=batch['source_mask'],
                position_idx=batch['position_idx'],
                attn_mask=batch['attn_mask'],
                target_ids=batch['target_ids'],
                target_mask=batch['target_mask']
            )
            
            rl_info = {}  # Initialize rl_info
            if len(outputs) == 4:  # With RL info
                loss, ce_loss, active_loss, rl_info = outputs
                
                # Log comprehensive RL metrics (including contrastive learning)
                if rl_info and step % 10 == 0:
                    metrics_str = f"Step {step} - RL Metrics: "
                    if 'policy_loss' in rl_info:
                        metrics_str += f"Policy Loss: {rl_info['policy_loss']:.4f}, "
                    if 'value_loss' in rl_info:
                        metrics_str += f"Value Loss: {rl_info['value_loss']:.4f}, "
                    if 'entropy' in rl_info:
                        metrics_str += f"Entropy: {rl_info['entropy']:.4f}, "
                    if 'avg_reward' in rl_info:
                        metrics_str += f"Avg Reward: {rl_info['avg_reward']:.4f}, "
                    if 'contrastive_loss' in rl_info:
                        metrics_str += f"Contrastive: {rl_info['contrastive_loss']:.4f}, "
                    if 'contrastive_accuracy' in rl_info:
                        metrics_str += f"Contrast Acc: {rl_info['contrastive_accuracy']:.4f}"
                    
                    logger.info(metrics_str)
                    self.reward_history.append(rl_info.get('avg_reward', 0))
            else:
                loss, ce_loss, active_loss = outputs
            
            # Scale loss for gradient accumulation
            loss = loss / self.gradient_accumulation_steps
        
        # Check for NaN/Inf
        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f"NaN or Inf loss detected at step {step}! Skipping this batch.")
            return {
                'loss': float('nan'),
                'ce_loss': 0.0,
                'lr': self.scheduler.get_last_lr()[0],
                'use_rl': use_rl
            }
        
        # Backward pass with mixed precision
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Only update weights after accumulation steps
        if (step + 1) % self.gradient_accumulation_steps == 0:
            # Gradient clipping
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            
            # Optimizer step
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
        
        # Log to TensorBoard with comprehensive metrics
        if self.writer is not None:
            actual_loss = loss.item() * self.gradient_accumulation_steps  # Unscale for logging
            self.writer.add_scalar('Loss/train', actual_loss, step)
            self.writer.add_scalar('Loss/ce', ce_loss.item() / active_loss.item() if active_loss.item() > 0 else 0, step)
            self.writer.add_scalar('Learning_Rate/main', self.scheduler.get_last_lr()[0], step)
            
            if rl_info:
                # Standard RL metrics
                if 'policy_loss' in rl_info:
                    self.writer.add_scalar('RL/policy_loss', rl_info['policy_loss'], step)
                if 'value_loss' in rl_info:
                    self.writer.add_scalar('RL/value_loss', rl_info['value_loss'], step)
                if 'entropy' in rl_info:
                    self.writer.add_scalar('RL/entropy', rl_info['entropy'], step)
                if 'avg_reward' in rl_info:
                    self.writer.add_scalar('RL/avg_reward', rl_info['avg_reward'], step)
                
                # Contrastive learning metrics
                if 'contrastive_loss' in rl_info:
                    self.writer.add_scalar('Contrastive/loss', rl_info['contrastive_loss'], step)
                if 'contrastive_accuracy' in rl_info:
                    self.writer.add_scalar('Contrastive/accuracy', rl_info['contrastive_accuracy'], step)
                if 'avg_pred_fixed_similarity' in rl_info:
                    self.writer.add_scalar('Contrastive/pred_fixed_sim', rl_info['avg_pred_fixed_similarity'], step)
                if 'avg_pred_buggy_similarity' in rl_info:
                    self.writer.add_scalar('Contrastive/pred_buggy_sim', rl_info['avg_pred_buggy_similarity'], step)
        
        return {
            'loss': loss.item() * self.gradient_accumulation_steps,  # Return unscaled loss
            'ce_loss': ce_loss.item() / active_loss.item() if active_loss.item() > 0 else 0,
            'lr': self.scheduler.get_last_lr()[0],
            'use_rl': use_rl,
            'rl_info': rl_info
        }
    
    def evaluate(self, eval_dataloader, epoch):
        """Evaluation with comprehensive metrics
        
        Args:
            eval_dataloader: DataLoader for evaluation
            epoch: Current epoch number
        """
        self.model.eval()
        eval_loss = 0.0
        nb_eval_steps = 0
        all_predictions = []
        all_references = []
        
        logger.info(f"Starting evaluation for epoch {epoch}")
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(eval_dataloader, desc="Evaluating", leave=False, position=1)):
                # Move batch to device
                for key in batch:
                    if torch.is_tensor(batch[key]):
                        batch[key] = batch[key].to(self.args.device)
                
                # Disable RL for evaluation
                if hasattr(self.model, 'module'):
                    self.model.module.use_rl = False
                else:
                    self.model.use_rl = False
                
                # Compute loss
                outputs = self.model(
                    source_ids=batch['source_ids'],
                    source_mask=batch['source_mask'],
                    position_idx=batch['position_idx'],
                    attn_mask=batch['attn_mask'],
                    target_ids=batch['target_ids'],
                    target_mask=batch['target_mask']
                )
                
                loss = outputs[0]
                eval_loss += loss.item()
                nb_eval_steps += 1
                
                # Generate predictions
                preds = self.model(
                    source_ids=batch['source_ids'],
                    source_mask=batch['source_mask'],
                    position_idx=batch['position_idx'],
                    attn_mask=batch['attn_mask']
                )
                
                # Collect predictions and references
                for i in range(preds.size(0)):
                    pred_ids = preds[i][0].cpu().numpy()  # Take best beam
                    target_ids = batch['target_ids'][i].cpu().numpy()
                    
                    # Remove padding and special tokens
                    pred_ids = [id for id in pred_ids if id not in [
                        self.tokenizer.pad_token_id, self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
                    ]]
                    target_ids = [id for id in target_ids if id not in [
                        self.tokenizer.pad_token_id, self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
                    ]]
                    
                    all_predictions.append(pred_ids)
                    all_references.append(target_ids)
        
        # Compute metrics
        eval_loss = eval_loss / nb_eval_steps
        metrics = evaluate_predictions(all_predictions, all_references, self.tokenizer)
        
        # Enhanced metrics
        result = {
            'eval_loss': eval_loss,
            'eval_bleu': metrics['bleu'],
            'eval_exact_match': metrics['exact_match'],
            'eval_count': metrics['count'],
            'avg_reward_history': np.mean(self.reward_history[-100:]) if self.reward_history else 0.0
        }
        
        # IMPROVEMENT #2: Enhanced early stopping - check both BLEU and loss
        bleu_improved = metrics['bleu'] > self.best_bleu
        loss_improved = eval_loss < self.best_loss
        
        if bleu_improved:
            self.best_bleu = metrics['bleu']
            self.patience = 0
            result['is_best'] = True
            logger.info(f"New best BLEU: {self.best_bleu:.4f}")
        elif loss_improved:
            self.best_loss = eval_loss
            self.patience = 0
            result['is_best'] = False
            logger.info(f"New best loss: {self.best_loss:.4f} (BLEU didn't improve)")
        else:
            self.patience += 1
            result['is_best'] = False
        
        # IMPROVEMENT #1: Step the plateau scheduler
        self.plateau_scheduler.step(metrics['bleu'])
        
        # IMPROVEMENT #3: Log to TensorBoard
        if self.writer is not None:
            self.writer.add_scalar('Loss/eval', eval_loss, epoch)
            self.writer.add_scalar('BLEU/eval', metrics['bleu'], epoch)
            self.writer.add_scalar('ExactMatch/eval', metrics['exact_match'], epoch)
            self.writer.add_scalar('Patience/early_stopping', self.patience, epoch)
        
        logger.info(f"Evaluation Results - Loss: {eval_loss:.4f}, "
                   f"BLEU: {metrics['bleu']:.4f}, "
                   f"Exact Match: {metrics['exact_match']:.4f}")
        
        # Log detailed evaluation summary to file
        logger.debug("="*80)
        logger.debug(f"EVALUATION SUMMARY - Epoch {epoch}")
        logger.debug("="*80)
        logger.debug(f"Total examples evaluated: {metrics['count']}")
        logger.debug(f"Evaluation loss: {eval_loss:.6f}")
        logger.debug(f"BLEU score: {metrics['bleu']:.6f}")
        logger.debug(f"Exact match rate: {metrics['exact_match']:.6f}")
        logger.debug(f"Average reward (last 100): {result['avg_reward_history']:.6f}")
        logger.debug(f"Best BLEU so far: {self.best_bleu:.6f}")
        logger.debug(f"Best loss so far: {self.best_loss:.6f}")
        logger.debug(f"Is best model: {result['is_best']}")
        logger.debug(f"Patience counter: {self.patience}/{self.max_patience}")
        logger.debug("="*80)
        
        return result
    
    def save_model_improved(self, output_dir, epoch, is_best=False):
        """
        Save model checkpoint with improved management
        
        Improvements:
        - Keeps top-3 best checkpoints by BLEU score
        - Keeps only last 5 epoch checkpoints
        - Creates backup before overwriting
        - Validates saved checkpoint
        """
        # Create output directory
        if is_best:
            # Include BLEU score in checkpoint name
            bleu_score = self.best_bleu
            checkpoint_dir = os.path.join(
                output_dir, 
                f'checkpoint-best-bleu-{bleu_score:.4f}'
            )
            
            # Create backup of previous best if overwriting
            if os.path.exists(checkpoint_dir):
                backup_dir = checkpoint_dir + '.backup'
                if os.path.exists(backup_dir):
                    shutil.rmtree(backup_dir)
                logger.info(f"Creating backup: {backup_dir}")
                shutil.copytree(checkpoint_dir, backup_dir)
        else:
            checkpoint_dir = os.path.join(output_dir, f'checkpoint-epoch-{epoch}')
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
        model_path = os.path.join(checkpoint_dir, 'pytorch_model.bin')
        
        try:
            torch.save(model_to_save.state_dict(), model_path)
            
            # Validate saved model
            test_load = torch.load(model_path, map_location='cpu')
            logger.debug(f"Checkpoint validation: SUCCESS ({len(test_load)} keys)")
            del test_load
        except Exception as e:
            logger.error(f"Failed to save/validate checkpoint: {e}")
            raise
        
        # Save args (remove unpicklable objects)
        args_to_save = argparse.Namespace(**vars(self.args))
        for attr in ['train_dataloader', 'eval_dataloader', 'test_dataloader']:
            if hasattr(args_to_save, attr):
                delattr(args_to_save, attr)
        torch.save(args_to_save, os.path.join(checkpoint_dir, 'training_args.bin'))
        
        # Save optimizer state
        optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pt')
        torch.save(self.optimizer.state_dict(), optimizer_path)
        
        # Save scheduler state
        scheduler_path = os.path.join(checkpoint_dir, 'scheduler.pt')
        torch.save(self.scheduler.state_dict(), scheduler_path)
        
        # Save tokenizer
        self.tokenizer.save_pretrained(checkpoint_dir)
        
        # Save config
        self.config.save_pretrained(checkpoint_dir)
        
        # Get checkpoint size
        checkpoint_size = sum(
            os.path.getsize(os.path.join(checkpoint_dir, f)) 
            for f in os.listdir(checkpoint_dir) 
            if os.path.isfile(os.path.join(checkpoint_dir, f))
        ) / (1024 * 1024)  # MB
        
        logger.info(f"Model saved to {checkpoint_dir} ({checkpoint_size:.1f} MB)")
        
        # Cleanup old checkpoints
        if is_best:
            # Keep only top-3 best checkpoints
            best_checkpoints = []
            for d in os.listdir(output_dir):
                if d.startswith('checkpoint-best-bleu-') and not d.endswith('.backup'):
                    try:
                        bleu = float(d.split('-')[-1])
                        best_checkpoints.append((bleu, d))
                    except ValueError:
                        continue
            
            # Sort by BLEU (ascending)
            best_checkpoints.sort(key=lambda x: x[0])
            
            # Remove lowest BLEU checkpoints if more than 3
            while len(best_checkpoints) > 3:
                _, checkpoint_to_remove = best_checkpoints.pop(0)
                path_to_remove = os.path.join(output_dir, checkpoint_to_remove)
                logger.info(f"Removing old best checkpoint: {checkpoint_to_remove}")
                shutil.rmtree(path_to_remove)
                
                # Also remove backup if exists
                backup_path = path_to_remove + '.backup'
                if os.path.exists(backup_path):
                    shutil.rmtree(backup_path)
        else:
            # Keep only last 5 epoch checkpoints
            epoch_checkpoints = []
            for d in os.listdir(output_dir):
                if d.startswith('checkpoint-epoch-'):
                    try:
                        epoch_num = int(d.split('-')[-1])
                        epoch_checkpoints.append((epoch_num, d))
                    except ValueError:
                        continue
            
            # Sort by epoch (ascending)
            epoch_checkpoints.sort(key=lambda x: x[0])
            
            # Remove old epoch checkpoints if more than 5
            while len(epoch_checkpoints) > 5:
                _, checkpoint_to_remove = epoch_checkpoints.pop(0)
                path_to_remove = os.path.join(output_dir, checkpoint_to_remove)
                logger.info(f"Removing old epoch checkpoint: {checkpoint_to_remove}")
                shutil.rmtree(path_to_remove)
        
        return checkpoint_dir

def auto_find_latest_checkpoint(output_dir):
    """
    Automatically find the latest best checkpoint in output directory
    Returns: (checkpoint_path, start_epoch) or (None, 0) if not found
    """
    if not os.path.exists(output_dir):
        return None, 0
    
    # Try to determine the last completed epoch from training.log
    last_epoch = 0
    log_path = os.path.join(output_dir, 'training.log')
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # Look for "EPOCH X/Y" lines to find the last started epoch
                for line in reversed(lines):
                    if 'EPOCH' in line and '/' in line:
                        # Extract epoch number from "EPOCH 5/15"
                        match = re.search(r'EPOCH (\d+)/(\d+)', line)
                        if match:
                            last_epoch = int(match.group(1))
                            break
        except Exception as e:
            pass
    
    # Look for best BLEU checkpoints
    best_checkpoints = []
    for item in os.listdir(output_dir):
        if item.startswith('checkpoint-best-bleu-'):
            try:
                bleu_score = float(item.split('-')[-1])
                checkpoint_path = os.path.join(output_dir, item)
                best_checkpoints.append((bleu_score, checkpoint_path))
            except ValueError:
                continue
    
    if best_checkpoints:
        # Get the best checkpoint (highest BLEU)
        best_checkpoints.sort(key=lambda x: x[0], reverse=True)
        _, checkpoint_path = best_checkpoints[0]
        return checkpoint_path, last_epoch
    
    # Look for latest epoch checkpoint
    epoch_checkpoints = []
    for item in os.listdir(output_dir):
        if item.startswith('checkpoint-epoch-'):
            try:
                epoch_num = int(item.split('-')[-1])
                checkpoint_path = os.path.join(output_dir, item)
                epoch_checkpoints.append((epoch_num, checkpoint_path))
            except ValueError:
                continue
    
    if epoch_checkpoints:
        epoch_checkpoints.sort(key=lambda x: x[0], reverse=True)
        epoch_num, checkpoint_path = epoch_checkpoints[0]
        return checkpoint_path, epoch_num
    
    return None, 0

def main():
    parser = argparse.ArgumentParser(
        description='RL-Enhanced GraphCodeBERT Training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # ==========================================================================
    # REQUIRED ARGUMENTS
    # ==========================================================================
    parser.add_argument("--train_filename", required=True, type=str,
                       help="Path to training data file")
    parser.add_argument("--dev_filename", required=True, type=str,
                       help="Path to validation data file")
    parser.add_argument("--output_dir", required=True, type=str,
                       help="Output directory for checkpoints and logs")
    
    # ==========================================================================
    # MODEL ARGUMENTS
    # ==========================================================================
    parser.add_argument("--model_name_or_path", default="microsoft/graphcodebert-base", type=str)
    parser.add_argument("--config_name", default="microsoft/graphcodebert-base", type=str)
    parser.add_argument("--tokenizer_name", default="microsoft/graphcodebert-base", type=str)
    
    # ==========================================================================
    # DATA ARGUMENTS
    # ==========================================================================
    parser.add_argument("--test_filename", default=None, type=str)
    parser.add_argument("--language", default="java", type=str)
    parser.add_argument("--create_small_dataset", action='store_true')
    parser.add_argument("--small_dataset_size", default=1000, type=int)
    
    # ==========================================================================
    # TRAINING MODE
    # ==========================================================================
    parser.add_argument("--do_train", action='store_true')
    parser.add_argument("--do_eval", action='store_true')
    parser.add_argument("--do_test", action='store_true')
    parser.add_argument("--auto_resume", action='store_true', default=True,
                       help="Automatically resume from latest checkpoint if found")
    
    # ==========================================================================
    # HYPERPARAMETERS (from TrainingConfig - can be overridden)
    # ==========================================================================
    parser.add_argument("--learning_rate", default=TrainingConfig.LEARNING_RATE, type=float)
    parser.add_argument("--rl_learning_rate", default=TrainingConfig.RL_LEARNING_RATE, type=float)
    parser.add_argument("--train_batch_size", default=TrainingConfig.TRAIN_BATCH_SIZE, type=int)
    parser.add_argument("--eval_batch_size", default=TrainingConfig.EVAL_BATCH_SIZE, type=int)
    parser.add_argument("--num_train_epochs", default=TrainingConfig.NUM_TRAIN_EPOCHS, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=TrainingConfig.GRADIENT_ACCUMULATION_STEPS, type=int)
    parser.add_argument("--max_grad_norm", default=TrainingConfig.MAX_GRAD_NORM, type=float)
    parser.add_argument("--warmup_steps", default=TrainingConfig.WARMUP_STEPS, type=int)
    parser.add_argument("--early_stopping_patience", default=TrainingConfig.EARLY_STOPPING_PATIENCE, type=int)
    parser.add_argument("--seed", default=TrainingConfig.SEED, type=int)
    parser.add_argument("--num_workers", default=TrainingConfig.NUM_WORKERS, type=int)
    parser.add_argument("--weight_decay", default=TrainingConfig.WEIGHT_DECAY, type=float)
    parser.add_argument("--adam_epsilon", default=TrainingConfig.ADAM_EPSILON, type=float)
    
    # Model size parameters
    parser.add_argument("--max_source_length", default=TrainingConfig.MAX_SOURCE_LENGTH, type=int)
    parser.add_argument("--max_target_length", default=TrainingConfig.MAX_TARGET_LENGTH, type=int)
    parser.add_argument("--data_flow_length", default=TrainingConfig.DATA_FLOW_LENGTH, type=int)
    parser.add_argument("--beam_size", default=TrainingConfig.BEAM_SIZE, type=int)
    
    # RL parameters
    parser.add_argument("--use_rl", action='store_true', default=True)
    parser.add_argument("--use_ppo", action='store_true', default=True)
    parser.add_argument("--rl_start_epoch", default=TrainingConfig.RL_START_EPOCH, type=int)
    parser.add_argument("--rl_weight", default=TrainingConfig.RL_WEIGHT, type=float)
    parser.add_argument("--entropy_weight", default=TrainingConfig.ENTROPY_WEIGHT, type=float)
    parser.add_argument("--contrastive_weight", default=TrainingConfig.CONTRASTIVE_WEIGHT, type=float)
    
    # PPO parameters
    parser.add_argument("--ppo_clip_ratio", default=TrainingConfig.PPO_CLIP_RATIO, type=float)
    parser.add_argument("--ppo_value_coef", default=TrainingConfig.PPO_VALUE_COEF, type=float)
    parser.add_argument("--ppo_entropy_coef", default=TrainingConfig.PPO_ENTROPY_COEF, type=float)
    parser.add_argument("--ppo_epochs", default=TrainingConfig.PPO_EPOCHS, type=int)
    parser.add_argument("--gae_lambda", default=TrainingConfig.GAE_LAMBDA, type=float)
    parser.add_argument("--gamma", default=TrainingConfig.GAMMA, type=float)
    
    # Reward weights
    parser.add_argument("--reward_weight_bleu", default=TrainingConfig.REWARD_WEIGHT_BLEU, type=float)
    parser.add_argument("--reward_weight_em", default=TrainingConfig.REWARD_WEIGHT_EM, type=float)
    parser.add_argument("--reward_weight_edit", default=TrainingConfig.REWARD_WEIGHT_EDIT, type=float)
    parser.add_argument("--reward_weight_anticopy", default=TrainingConfig.REWARD_WEIGHT_ANTICOPY, type=float)
    
    # Performance
    parser.add_argument("--fp16", action='store_true', default=TrainingConfig.FP16)
    
    # Other
    parser.add_argument("--log_file", default=None, type=str)
    parser.add_argument("--save_steps", default=1000, type=int)
    parser.add_argument("--eval_steps", default=1000, type=int)
    
    # Manual resume (overrides auto_resume)
    parser.add_argument("--load_model_path", default=None, type=str,
                       help="Manually specify checkpoint path (overrides auto_resume)")
    parser.add_argument("--start_epoch", default=None, type=int,
                       help="Manually specify start epoch")
    
    args = parser.parse_args()
    
    # ==========================================================================
    # AUTO-RESUME LOGIC
    # ==========================================================================
    if args.auto_resume and args.load_model_path is None:
        checkpoint_path, inferred_epoch = auto_find_latest_checkpoint(args.output_dir)
        if checkpoint_path:
            args.load_model_path = checkpoint_path
            if args.start_epoch is None:
                # Try to determine epoch from logs or checkpoint
                # For now, prompt user or use a heuristic
                args.start_epoch = inferred_epoch
            logger_temp = logging.getLogger(__name__)
            print(f"\n{'='*80}")
            print(f"AUTO-RESUME DETECTED")
            print(f"{'='*80}")
            print(f"Found checkpoint: {os.path.basename(checkpoint_path)}")
            print(f"Resuming from epoch: {args.start_epoch}")
            print(f"To disable auto-resume, use: --auto_resume=False")
            print(f"{'='*80}\n")
    
    if args.start_epoch is None:
        args.start_epoch = 0
    
    # Setup logging FIRST - before any other operations
    if args.log_file is None and args.output_dir:
        args.log_file = os.path.join(args.output_dir, 'training.log')
    
    setup_logging(args.log_file)
    
    # Log startup information
    logger.info("="*80)
    logger.info("RL-Enhanced GraphCodeBERT Training")
    logger.info("="*80)
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.device = device
    args.n_gpu = torch.cuda.device_count()
    
    logger.info(f"Device: {device}, GPU count: {args.n_gpu}")
    logger.info(f"PyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        logger.info(f"CUDA version: {torch.version.cuda}")
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Log all arguments
    logger.info("Training Arguments:")
    for arg, value in sorted(vars(args).items()):
        if arg not in ['device', 'train_dataloader', 'eval_dataloader', 'test_dataloader']:
            logger.info(f"  {arg}: {value}")
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load tokenizer and config
    logger.info("Loading tokenizer and config...")
    tokenizer = RobertaTokenizer.from_pretrained(
        args.tokenizer_name,
        clean_up_tokenization_spaces=True  # Explicitly set to avoid warning
    )
    config = RobertaConfig.from_pretrained(args.config_name)
    
    # Add special tokens
    special_tokens = ["<mask0>"]
    tokenizer.add_tokens(special_tokens)
    
    # Load datasets
    logger.info("Loading datasets...")
    
    if args.create_small_dataset:
        from rl_dataset import create_small_dataset
        
        # Create small training dataset
        train_files = args.train_filename.split(',')
        small_train_files = []
        for train_file in train_files:
            small_train_file = train_file.replace('.', f'_small_{args.small_dataset_size}.')
            if os.path.exists(train_file):
                create_small_dataset(train_file, small_train_file, args.small_dataset_size)
                small_train_files.append(small_train_file)
        
        args.train_filename = ','.join(small_train_files)
        logger.info(f"Created small training dataset: {args.train_filename}")
    
    # Create datasets
    train_dataset = CodeRefinementDataset(
        tokenizer, args, args.train_filename, args.language, 'train'
    )
    eval_dataset = CodeRefinementDataset(
        tokenizer, args, args.dev_filename, args.language, 'eval'
    )
    
    # Create data loaders
    train_dataloader = create_data_loader(train_dataset, args, 'train')
    eval_dataloader = create_data_loader(eval_dataset, args, 'eval')
    
    logger.info(f"Training examples: {len(train_dataset)}")
    logger.info(f"Evaluation examples: {len(eval_dataset)}")
    
    # Load model (with resume capability)
    logger.info("Loading model...")
    
    if args.load_model_path:
        logger.info(f"Resuming from checkpoint: {args.load_model_path}")
        
        # Load model state
        checkpoint_path = os.path.join(args.load_model_path, 'pytorch_model.bin')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Load config and tokenizer from checkpoint
        checkpoint_config = RobertaConfig.from_pretrained(args.load_model_path)
        checkpoint_tokenizer = RobertaTokenizer.from_pretrained(args.load_model_path)
        
        # Create model with checkpoint config
        encoder = RobertaModel.from_pretrained(args.model_name_or_path, config=checkpoint_config)
        encoder.resize_token_embeddings(len(checkpoint_tokenizer))
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=checkpoint_config.hidden_size,
            nhead=checkpoint_config.num_attention_heads,
            dropout=0.1
        )
        decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
        
        rl_config = {
            'use_rl': args.use_rl,
            'use_ppo': args.use_ppo,
            'rl_weight': args.rl_weight,
            'entropy_weight': args.entropy_weight,
            'contrastive_weight': args.contrastive_weight,
            'max_buffer_size': 1000
        }
        
        model = Seq2Seq(
            encoder=encoder,
            decoder=decoder,
            config=checkpoint_config,
            beam_size=args.beam_size,
            max_length=args.max_target_length,
            sos_id=checkpoint_tokenizer.cls_token_id,
            eos_id=checkpoint_tokenizer.sep_token_id,
            pad_id=checkpoint_tokenizer.pad_token_id,
            rl_config=rl_config
        )
        
        # Load model weights
        logger.info("Loading model weights from checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint)
        logger.info("✓ Model weights loaded successfully")
        
        config = checkpoint_config
        tokenizer = checkpoint_tokenizer
        
    else:
        # Fresh training
        encoder = RobertaModel.from_pretrained(args.model_name_or_path, config=config)
        encoder.resize_token_embeddings(len(tokenizer))
        
        # Create decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_attention_heads,
            dropout=0.1
        )
        decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
        
        # RL configuration with PPO and contrastive learning
        rl_config = {
            'use_rl': args.use_rl,
            'use_ppo': args.use_ppo,
            'rl_weight': args.rl_weight,
            'entropy_weight': args.entropy_weight,
            'contrastive_weight': args.contrastive_weight,
            'max_buffer_size': 1000
        }
        
        logger.info("RL Configuration:")
        logger.info(f"  Use RL: {rl_config['use_rl']}")
        logger.info(f"  Use PPO: {rl_config['use_ppo']}")
        logger.info(f"  RL Weight: {rl_config['rl_weight']}")
        logger.info(f"  Contrastive Weight: {rl_config['contrastive_weight']}")
        
        model = Seq2Seq(
            encoder=encoder,
            decoder=decoder,
            config=config,
            beam_size=args.beam_size,
            max_length=args.max_target_length,
            sos_id=tokenizer.cls_token_id,
            eos_id=tokenizer.sep_token_id,
            pad_id=tokenizer.pad_token_id,
            rl_config=rl_config
        )
    
    model.to(device)
    
    # Enable CUDA optimizations
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # Auto-tune kernel selection
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TF32 for faster matmul
        torch.backends.cudnn.allow_tf32 = True  # Use TF32 for convolutions
        logger.info("CUDA optimizations enabled (cuDNN benchmark, TF32)")
    
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    rl_params = sum(p.numel() for p in model.contextual_policy.parameters() if hasattr(model, 'contextual_policy'))
    
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"RL parameters: {rl_params:,}")
    logger.info(f"RL enhancement enabled: {args.use_rl}")
    
    # Save configuration (convert non-serializable objects)
    args_dict = vars(args).copy()
    # Convert device to string
    if 'device' in args_dict:
        args_dict['device'] = str(args_dict['device'])
    # Remove non-serializable objects
    for key in ['train_dataloader', 'eval_dataloader', 'test_dataloader']:
        args_dict.pop(key, None)
    
    config_to_save = {
        'model_config': config.to_dict(),
        'rl_config': rl_config,
        'training_args': args_dict
    }
    
    with open(os.path.join(args.output_dir, 'training_config.json'), 'w') as f:
        json.dump(config_to_save, f, indent=2)
    
    # Training
    if args.do_train:
        logger.info("Starting training...")
        
        # Store dataloader in args for scheduler setup
        args.train_dataloader = train_dataloader
        
        # Create trainer
        trainer = RLTrainer(model, tokenizer, config, args)
        
        # Resume optimizer and scheduler state if loading from checkpoint
        start_epoch = args.start_epoch
        if args.load_model_path:
            logger.info("Attempting to resume optimizer and scheduler state...")
            optimizer_path = os.path.join(args.load_model_path, 'optimizer.pt')
            scheduler_path = os.path.join(args.load_model_path, 'scheduler.pt')
            
            if os.path.exists(optimizer_path):
                try:
                    optimizer_state = torch.load(optimizer_path, map_location='cpu')
                    trainer.optimizer.load_state_dict(optimizer_state)
                    logger.info("✓ Optimizer state loaded successfully")
                except Exception as e:
                    logger.warning(f"Could not load optimizer state: {e}")
            else:
                logger.warning("Optimizer state not found in checkpoint")
            
            if os.path.exists(scheduler_path):
                try:
                    scheduler_state = torch.load(scheduler_path, map_location='cpu')
                    trainer.scheduler.load_state_dict(scheduler_state)
                    logger.info("✓ Scheduler state loaded successfully")
                except Exception as e:
                    logger.warning(f"Could not load scheduler state: {e}")
            else:
                logger.warning("Scheduler state not found in checkpoint")
            
            logger.info(f"Resuming training from epoch {start_epoch + 1}")
        
        # Training loop
        global_step = 0
        best_checkpoint = None
        training_start_time = time.time()
        
        logger.info("="*80)
        logger.info("TRAINING CONFIGURATION")
        logger.info("="*80)
        logger.info(f"Total epochs: {args.num_train_epochs}")
        logger.info(f"Training examples: {len(train_dataset)}")
        logger.info(f"Validation examples: {len(eval_dataset)}")
        logger.info(f"Train batch size: {args.train_batch_size}")
        logger.info(f"Eval batch size: {args.eval_batch_size}")
        logger.info(f"Learning rate: {args.learning_rate}")
        logger.info(f"RL learning rate: {args.rl_learning_rate}")
        logger.info(f"RL start epoch: {args.rl_start_epoch}")
        logger.info(f"Warmup steps: {args.warmup_steps}")
        logger.info(f"Max gradient norm: {args.max_grad_norm}")
        logger.info(f"Early stopping patience: {args.early_stopping_patience}")
        logger.info("="*80)
        
        for epoch in range(start_epoch, args.num_train_epochs):
            epoch_start_time = time.time()
            logger.info("")
            logger.info("="*80)
            logger.info(f"EPOCH {epoch + 1}/{args.num_train_epochs}")
            if start_epoch > 0:
                logger.info(f"(Resumed from epoch {start_epoch})")
            logger.info("="*80)
            
            model.train()
            tr_loss = 0.0
            tr_ce_loss = 0.0
            nb_tr_steps = 0
            
            # Configure tqdm for better display
            epoch_iterator = tqdm(
                train_dataloader, 
                desc=f"Training Epoch {epoch + 1}",
                dynamic_ncols=True,
                leave=True,
                position=0
            )
            
            for step, batch in enumerate(epoch_iterator):
                step_result = trainer.train_step(batch, epoch, global_step)
                
                tr_loss += step_result['loss']
                tr_ce_loss += step_result['ce_loss']
                nb_tr_steps += 1
                global_step += 1
                
                # Update progress bar
                epoch_iterator.set_postfix({
                    'loss': f"{step_result['loss']:.4f}",
                    'lr': f"{step_result['lr']:.2e}",
                    'rl': step_result['use_rl']
                })
                
                # Evaluation during training
                if args.do_eval and global_step % args.eval_steps == 0:
                    eval_result = trainer.evaluate(eval_dataloader, epoch)
                    
                    logger.info(f"Step {global_step} Evaluation: {eval_result}")
                    
                    # Save best model
                    if eval_result['is_best']:
                        best_checkpoint = trainer.save_model_improved(args.output_dir, epoch, is_best=True)
            
            # Calculate epoch statistics
            epoch_time = time.time() - epoch_start_time
            avg_loss = tr_loss / nb_tr_steps
            avg_ce_loss = tr_ce_loss / nb_tr_steps
            
            # End of epoch evaluation
            if args.do_eval:
                eval_result = trainer.evaluate(eval_dataloader, epoch)
                
                # Log comprehensive epoch summary
                logger.info("")
                logger.info("="*80)
                logger.info(f"EPOCH {epoch + 1} SUMMARY")
                logger.info("="*80)
                logger.info(f"Training:")
                logger.info(f"  Time taken: {epoch_time/60:.2f} minutes ({epoch_time:.0f} seconds)")
                logger.info(f"  Steps: {nb_tr_steps}")
                logger.info(f"  Average loss: {avg_loss:.6f}")
                logger.info(f"  Average CE loss: {avg_ce_loss:.6f}")
                logger.info(f"Evaluation:")
                logger.info(f"  Loss: {eval_result['eval_loss']:.6f}")
                logger.info(f"  BLEU: {eval_result['eval_bleu']:.6f}")
                logger.info(f"  Exact Match: {eval_result['eval_exact_match']:.6f}")
                logger.info(f"  Best model: {'YES' if eval_result['is_best'] else 'NO'}")
                logger.info(f"  Best BLEU so far: {trainer.best_bleu:.6f}")
                logger.info("="*80)
                
                # Save checkpoint
                checkpoint_dir = trainer.save_model_improved(args.output_dir, epoch, eval_result['is_best'])
                if eval_result['is_best']:
                    best_checkpoint = checkpoint_dir
                
                # Early stopping
                if trainer.patience >= trainer.max_patience:
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    logger.info(f"No improvement for {trainer.patience} epochs")
                    break
        
        # Training complete summary
        total_training_time = time.time() - training_start_time
        logger.info("")
        logger.info("="*80)
        logger.info("TRAINING COMPLETED")
        logger.info("="*80)
        logger.info(f"Total training time: {total_training_time/3600:.2f} hours")
        logger.info(f"Total epochs completed: {epoch + 1}")
        logger.info(f"Total steps: {global_step}")
        logger.info(f"Best BLEU score: {trainer.best_bleu:.6f}")
        if best_checkpoint:
            logger.info(f"Best model saved at: {best_checkpoint}")
        logger.info("="*80)
    
    # Final evaluation
    if args.do_eval and best_checkpoint:
        logger.info("Loading best model for final evaluation...")
        # Load best model and run final evaluation
        pass

if __name__ == "__main__":
    main()

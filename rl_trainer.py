# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class Trainer:
    """PPO trainer for GraphCodeBERT"""
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        
        self.clip_ratio = config.get('ppo_clip_ratio', 0.2)
        self.value_coef = config.get('ppo_value_coef', 0.5)
        self.entropy_coef = config.get('ppo_entropy_coef', 0.01)
        self.max_grad_norm = config.get('max_grad_norm', 1.0)
        self.ppo_epochs = config.get('ppo_epochs', 4)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.gamma = config.get('gamma', 0.99)
        
        # Experience buffer
        self.clear_buffer()
        
    def clear_buffer(self):
        """Clear experience buffer"""
        self.states = []
        self.actions = []
        self.old_log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        
    def compute_gae(self, rewards, values, dones):
        """
        Compute Generalized Advantage Estimation (GAE)
        
        GAE provides a better bias-variance tradeoff than simple returns.
        It reduces variance while maintaining low bias.
        """
        advantages = []
        gae = 0
        
        # Convert to numpy for easier computation
        rewards = np.array(rewards)
        values = np.array(values)
        dones = np.array(dones)
        
        # Compute advantages backwards
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]
                
            # TD error: delta = reward + gamma * V(s_{t+1}) - V(s_t)
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            
            # GAE: A_t = delta_t + gamma * lambda * A_{t+1}
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
            
        advantages = torch.tensor(advantages, dtype=torch.float32)
        
        # Normalize advantages (critical for stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages
    
    def compute_ppo_loss(self, states, actions, old_log_probs, advantages, returns):
        """
        Compute PPO clipped surrogate loss
        
        The clipping prevents the policy from changing too much in one update,
        which is crucial for stability.
        """
        # Get current policy outputs
        policy_outputs = self.model.get_policy_outputs(states)
        
        # Compute current log probabilities
        action_log_probs = policy_outputs['action_log_probs']
        state_values = policy_outputs['state_values']
        entropy = policy_outputs['entropy']
        
        # Compute probability ratio: pi(a|s) / pi_old(a|s)
        ratio = torch.exp(action_log_probs - old_log_probs)
        
        # Compute clipped surrogate loss
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # Value function loss (MSE between predicted and actual returns)
        value_loss = F.mse_loss(state_values.squeeze(), returns)
        
        # Entropy bonus (encourages exploration)
        entropy_loss = -entropy.mean()
        
        # Combined loss
        total_loss = (
            policy_loss + 
            self.value_coef * value_loss + 
            self.entropy_coef * entropy_loss
        )
        
        # Logging info
        info = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': entropy.mean().item(),
            'ratio_mean': ratio.mean().item(),
            'ratio_max': ratio.max().item(),
            'ratio_min': ratio.min().item(),
            'advantages_mean': advantages.mean().item(),
            'advantages_std': advantages.std().item(),
        }
        
        return total_loss, info
    
    def update(self, optimizer):
        """
        Perform PPO update using collected experience
        
        This is called after collecting a batch of experience.
        We perform multiple epochs of optimization on this batch.
        """
        if len(self.rewards) == 0:
            logger.warning("No experience to update from")
            return {}
            
        # Convert lists to tensors
        states = torch.stack(self.states)
        actions = torch.stack(self.actions)
        old_log_probs = torch.stack(self.old_log_probs)
        rewards = self.rewards
        values = self.values
        dones = self.dones
        
        # Compute advantages using GAE
        advantages = self.compute_gae(rewards, values, dones)
        
        # Compute returns (advantages + values)
        returns = advantages + torch.tensor(values, dtype=torch.float32)
        
        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Perform multiple epochs of PPO updates
        total_info = {
            'policy_loss': [],
            'value_loss': [],
            'entropy': [],
            'ratio_mean': [],
            'ratio_max': [],
            'ratio_min': [],
        }
        
        for epoch in range(self.ppo_epochs):
            # Shuffle data for each epoch
            indices = torch.randperm(len(states))
            
            # Mini-batch updates
            batch_size = max(len(states) // 4, 1)
            for start_idx in range(0, len(states), batch_size):
                end_idx = min(start_idx + batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Compute loss
                loss, info = self.compute_ppo_loss(
                    batch_states, 
                    batch_actions, 
                    batch_old_log_probs, 
                    batch_advantages, 
                    batch_returns
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.max_grad_norm
                )
                
                optimizer.step()
                
                # Collect info
                for key in total_info:
                    if key in info:
                        total_info[key].append(info[key])
        
        # Average the info across all updates
        for key in total_info:
            if total_info[key]:
                total_info[key] = np.mean(total_info[key])
            else:
                total_info[key] = 0.0
        
        # Clear buffer after update
        self.clear_buffer()
        
        return total_info
    
    def store_transition(self, state, action, log_prob, reward, value, done=False):
        """Store a single transition in the buffer"""
        self.states.append(state)
        self.actions.append(action)
        self.old_log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)


class RewardComputer:
    """Reward computation with anti-hacking mechanisms"""
    
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.config = config
        
        self.weights = {
            'bleu': config.get('reward_weight_bleu', 0.05),
            'exact_match': config.get('reward_weight_em', 0.50),
            'edit_distance': config.get('reward_weight_edit', 0.30),
            'anti_copy': config.get('reward_weight_anticopy', 0.15),
        }
        
        logger.info(f"Reward weights: {self.weights}")
        
    def compute_edit_distance_reward(self, pred_str, target_str, source_str):
        """Compute edit distance based reward"""
        def levenshtein_distance(s1, s2):
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            if len(s2) == 0:
                return len(s1)
            
            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
                
            return previous_row[-1]
        
        pred_tokens = pred_str.split()
        target_tokens = target_str.split()
        source_tokens = source_str.split()
        
        dist_to_target = levenshtein_distance(pred_tokens, target_tokens)
        max_dist = max(len(pred_tokens), len(target_tokens))
        
        similarity_to_target = 1.0 - (dist_to_target / max(max_dist, 1))
        
        dist_from_source = levenshtein_distance(pred_tokens, source_tokens)
        max_dist_source = max(len(pred_tokens), len(source_tokens))
        
        difference_from_source = dist_from_source / max(max_dist_source, 1)
        
        return similarity_to_target, difference_from_source
    
    def compute_anti_copy_penalty(self, pred_str, source_str):
        """Penalize copying input"""
        pred_tokens = set(pred_str.split())
        source_tokens = set(source_str.split())
        
        if len(source_tokens) == 0:
            return 0.0
        
        intersection = len(pred_tokens & source_tokens)
        union = len(pred_tokens | source_tokens)
        
        jaccard_sim = intersection / max(union, 1)
        
        penalty = 1.0 - jaccard_sim
        
        return penalty
    
    def compute_token_change_rate(self, pred_str, source_str):
        """Compute what percentage of tokens were changed"""
        pred_tokens = pred_str.split()
        source_tokens = source_str.split()
        
        # Align sequences and count changes
        max_len = max(len(pred_tokens), len(source_tokens))
        if max_len == 0:
            return 0.0
            
        changes = 0
        for i in range(max_len):
            pred_tok = pred_tokens[i] if i < len(pred_tokens) else ""
            source_tok = source_tokens[i] if i < len(source_tokens) else ""
            
            if pred_tok != source_tok:
                changes += 1
                
        return changes / max_len
    
    def compute_rewards(self, predictions, targets, sources):
        """
        Compute multi-component rewards
        
        Args:
            predictions: List of predicted token IDs
            targets: List of target token IDs
            sources: List of source (buggy) token IDs
            
        Returns:
            rewards: Tensor of rewards for each example
            info: Dictionary with detailed metrics
        """
        from bleu import compute_bleu
        
        rewards = []
        info = {
            'bleu_scores': [],
            'exact_matches': [],
            'edit_rewards': [],
            'anti_copy_rewards': [],
            'token_change_rates': [],
        }
        
        for pred, target, source in zip(predictions, targets, sources):
            # Convert to strings
            if torch.is_tensor(pred):
                pred_str = self.tokenizer.decode(pred.cpu().numpy(), skip_special_tokens=True)
            else:
                pred_str = str(pred)
                
            if torch.is_tensor(target):
                target_str = self.tokenizer.decode(target.cpu().numpy(), skip_special_tokens=True)
            else:
                target_str = str(target)
                
            if torch.is_tensor(source):
                source_str = self.tokenizer.decode(source.cpu().numpy(), skip_special_tokens=True)
            else:
                source_str = str(source)
            
            # 1. BLEU score (reduced importance)
            try:
                bleu_score = compute_bleu(
                    [target_str.split()], 
                    pred_str.split()
                ) / 100.0  # Normalize to [0, 1]
            except:
                bleu_score = 0.0
            
            # 2. Exact match
            exact_match = 1.0 if pred_str.strip() == target_str.strip() else 0.0
            
            # 3. Edit distance rewards
            sim_to_target, diff_from_source = self.compute_edit_distance_reward(
                pred_str, target_str, source_str
            )
            
            # 4. Anti-copy penalty
            anti_copy = self.compute_anti_copy_penalty(pred_str, source_str)
            
            # 5. Token change rate (for logging)
            change_rate = self.compute_token_change_rate(pred_str, source_str)
            
            # Combined reward (weighted sum)
            reward = (
                self.weights['bleu'] * bleu_score +
                self.weights['exact_match'] * exact_match +
                self.weights['edit_distance'] * sim_to_target +
                self.weights['anti_copy'] * anti_copy
            )
            
            rewards.append(reward)
            info['bleu_scores'].append(bleu_score)
            info['exact_matches'].append(exact_match)
            info['edit_rewards'].append(sim_to_target)
            info['anti_copy_rewards'].append(anti_copy)
            info['token_change_rates'].append(change_rate)
        
        # Convert to tensor
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        
        # Aggregate info
        for key in info:
            info[key + '_mean'] = np.mean(info[key]) if info[key] else 0.0
            info[key + '_std'] = np.std(info[key]) if info[key] else 0.0
        
        return rewards_tensor, info

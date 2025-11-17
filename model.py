# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import copy
from typing import Optional, Tuple, List
import math
import logging

logger = logging.getLogger(__name__)

from rl_components import (
    ContextualPolicy, 
    ContrastiveLearningHead
)


class Seq2Seq(nn.Module):
    """GraphCodeBERT Seq2Seq with RL"""
    
    def __init__(self, encoder, decoder, config, beam_size=None, max_length=None, 
                 sos_id=None, eos_id=None, pad_id=None, rl_config=None):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.config = config
        self.register_buffer("bias", torch.tril(torch.ones(2048, 2048)))
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lsm = nn.LogSoftmax(dim=-1)
        self.tie_weights()
        
        self.beam_size = beam_size
        self.max_length = max_length
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.pad_id = pad_id if pad_id is not None else 1  # Default to 1 (common pad token)
        
        # RL components
        self.rl_config = rl_config or {}
        self.use_rl = self.rl_config.get('use_rl', True)
        self.use_ppo = self.rl_config.get('use_ppo', True)
        self.rl_weight = self.rl_config.get('rl_weight', 0.1)
        self.entropy_weight = self.rl_config.get('entropy_weight', 0.01)
        self.contrastive_weight = self.rl_config.get('contrastive_weight', 0.1)
        
        self.contextual_policy = ContextualPolicy(config)
        
        self.contrastive_head = ContrastiveLearningHead(
            hidden_size=config.hidden_size,
            projection_dim=256,
            temperature=0.07
        )
        
        # Experience buffer for RL training (used by PPO)
        self.experience_buffer = []
        self.max_buffer_size = self.rl_config.get('max_buffer_size', 1000)
        
    def _tie_or_clone_weights(self, first_module, second_module):
        if self.config.torchscript:
            first_module.weight = nn.Parameter(second_module.weight.clone())
        else:
            first_module.weight = second_module.weight
                  
    def tie_weights(self):
        self._tie_or_clone_weights(self.lm_head, self.encoder.embeddings.word_embeddings)
    
    def compute_reward(self, predictions, targets, bleu_scores=None):
        """
        Compute reward for RL training based on CodeBLEU and other metrics
        """
        if bleu_scores is not None:
            # Use provided BLEU scores
            rewards = torch.tensor(bleu_scores, device=predictions.device, dtype=torch.float32)
        else:
            # Pad predictions to match target length if needed
            batch_size = predictions.size(0)
            pred_len = predictions.size(1)
            target_len = targets.size(1)
            
            if pred_len < target_len:
                # Pad predictions with pad token
                padding = torch.full((batch_size, target_len - pred_len), 
                                    self.pad_id, 
                                    device=predictions.device, 
                                    dtype=predictions.dtype)
                predictions = torch.cat([predictions, padding], dim=1)
            elif pred_len > target_len:
                # Truncate predictions
                predictions = predictions[:, :target_len]
            
            # Simple token-level accuracy reward
            matches = (predictions == targets).float()
            token_accuracy = matches.mean(dim=-1)
            
            # Length penalty to encourage appropriate length
            actual_pred_len = pred_len
            actual_target_len = target_len
            length_diff = abs(actual_pred_len - actual_target_len)
            length_penalty = torch.exp(torch.tensor(-length_diff / max(actual_target_len, 1.0), 
                                                    device=predictions.device))
            
            rewards = token_accuracy + 0.1 * length_penalty
        
        return rewards
    
    def compute_policy_loss(self, policy_info, rewards, actions=None):
        """
        Compute policy gradient loss using REINFORCE with baseline
        """
        if not policy_info or 'state_values' not in policy_info:
            return torch.tensor(0.0, device=rewards.device)
        
        state_values = policy_info['state_values'].squeeze(-1)
        advantages = rewards - state_values.detach()
        
        # Value loss
        value_loss = F.mse_loss(state_values, rewards)
        
        # Policy loss (simplified - using attention weights as actions)
        token_attention = policy_info['token_attention']
        adaptive_weights = policy_info['adaptive_weights']
        
        # Compute entropy for exploration
        attention_entropy = -torch.sum(token_attention * torch.log(token_attention + 1e-8), dim=-1).mean()
        weights_entropy = -torch.sum(adaptive_weights * torch.log(adaptive_weights + 1e-8), dim=-1).mean()
        total_entropy = attention_entropy + weights_entropy
        
        # Policy gradient loss
        policy_loss = -advantages.mean() - self.entropy_weight * total_entropy
        
        total_loss = policy_loss + value_loss
        
        return total_loss, {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': total_entropy.item(),
            'avg_reward': rewards.mean().item()
        }
    
    def enhanced_embedding_generation(self, source_ids, position_idx, attn_mask):
        """
        Generate enhanced embeddings using RL policy
        """
        # Separate tokens and nodes based on position_idx
        nodes_mask = position_idx.eq(0)
        token_mask = position_idx.ge(2)
        
        # Get initial embeddings
        inputs_embeddings = self.encoder.embeddings.word_embeddings(source_ids)
        
        # Extract token and node embeddings
        token_embeddings = inputs_embeddings * token_mask.unsqueeze(-1).float()
        node_embeddings = inputs_embeddings * nodes_mask.unsqueeze(-1).float()
        
        if self.use_rl and self.training:
            # Use RL policy to enhance embeddings
            # Don't pass attn_mask to contextual_policy as it's for self-attention, not cross-attention
            enhanced_embeddings, policy_info = self.contextual_policy(
                token_embeddings, node_embeddings, mask=None
            )
        else:
            # Use original GraphCodeBERT approach
            nodes_to_token_mask = nodes_mask[:,:,None] & token_mask[:,None,:] & attn_mask
            nodes_to_token_mask = nodes_to_token_mask / (nodes_to_token_mask.sum(-1) + 1e-10)[:,:,None]
            avg_embeddings = torch.einsum("abc,acd->abd", nodes_to_token_mask, inputs_embeddings)
            enhanced_embeddings = inputs_embeddings * (~nodes_mask)[:,:,None] + avg_embeddings * nodes_mask[:,:,None]
            policy_info = {}
        
        return enhanced_embeddings, policy_info
    
    def forward(self, source_ids, source_mask, position_idx, attn_mask, 
                target_ids=None, target_mask=None, args=None, bleu_scores=None,
                source_embeddings=None):  # Added for contrastive learning
        
        # Generate enhanced embeddings
        inputs_embeddings, policy_info = self.enhanced_embedding_generation(
            source_ids, position_idx, attn_mask
        )
        
        # Pass through encoder
        outputs = self.encoder(
            inputs_embeds=inputs_embeddings,
            attention_mask=attn_mask,
            position_ids=position_idx
        )
        encoder_output = outputs[0].permute([1,0,2]).contiguous()
        
        if target_ids is not None:
            # Training mode
            attn_mask_decoder = -1e4 * (1 - self.bias[:target_ids.shape[1], :target_ids.shape[1]])
            tgt_embeddings = self.encoder.embeddings(target_ids).permute([1,0,2]).contiguous()
            
            out = self.decoder(
                tgt_embeddings, encoder_output, 
                tgt_mask=attn_mask_decoder,
                memory_key_padding_mask=(1-source_mask).bool()
            )
            
            hidden_states = torch.tanh(self.dense(out)).permute([1,0,2]).contiguous()
            lm_logits = self.lm_head(hidden_states)
            
            # Standard loss computation
            active_loss = target_mask[..., 1:].ne(0).view(-1) == 1
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
            ce_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1))[active_loss],
                shift_labels.view(-1)[active_loss]
            )
            
            total_loss = ce_loss
            
            # Initialize RL info dictionary
            rl_info = {}
            
            # Add RL loss if enabled
            if self.use_rl and self.training and policy_info:
                # Sample predictions for reward computation
                with torch.no_grad():
                    preds = self.generate_samples(encoder_output, source_mask)
                
                if bleu_scores is not None:
                    rewards = torch.tensor(bleu_scores, device=source_ids.device, dtype=torch.float32)
                else:
                    rewards = self.compute_reward(preds, target_ids)
                
                # Use PPO-compatible policy info
                rl_loss, rl_info = self.compute_policy_loss(policy_info, rewards)
                total_loss = total_loss + self.rl_weight * rl_loss
            
            # Add contrastive loss if enabled
            if self.training and source_embeddings is not None:
                # Get embeddings for contrastive learning
                buggy_emb = encoder_output.mean(dim=0)  # [batch_size, hidden_size]
                
                # Get target embeddings
                target_outputs = self.encoder(
                    input_ids=target_ids,
                    attention_mask=target_mask
                )
                fixed_emb = target_outputs[0].mean(dim=1)  # [batch_size, hidden_size]
                
                # Use current prediction embeddings
                pred_emb = hidden_states.mean(dim=1)  # [batch_size, hidden_size]
                
                # Compute contrastive loss
                contrastive_loss, contrastive_info = self.contrastive_head(
                    buggy_emb, fixed_emb, pred_emb
                )
                
                total_loss = total_loss + self.contrastive_weight * contrastive_loss
                
                # Merge contrastive info into rl_info
                rl_info.update(contrastive_info)
            
            # Return with RL info if available
            if rl_info:
                return total_loss, ce_loss * active_loss.sum(), active_loss.sum(), rl_info
            
            return total_loss, ce_loss * active_loss.sum(), active_loss.sum()
        
        else:
            # Inference mode - generate predictions
            return self.generate_predictions(encoder_output, source_mask)
    
    def generate_samples(self, encoder_output, source_mask, num_samples=1):
        """Generate samples for RL training"""
        # Simplified sampling - in practice, use beam search or nucleus sampling
        batch_size = encoder_output.size(1)
        samples = []
        
        for i in range(batch_size):
            context = encoder_output[:, i:i+1]
            context_mask = source_mask[i:i+1, :]
            
            # Simple greedy decoding for sampling
            input_ids = torch.tensor([[self.sos_id]], device=encoder_output.device)
            
            for _ in range(min(self.max_length, 50)):  # Limit for sampling
                attn_mask = -1e4 * (1 - self.bias[:input_ids.shape[1], :input_ids.shape[1]])
                tgt_embeddings = self.encoder.embeddings(input_ids).permute([1,0,2]).contiguous()
                
                out = self.decoder(
                    tgt_embeddings, context,
                    tgt_mask=attn_mask,
                    memory_key_padding_mask=(1-context_mask).bool()
                )
                
                hidden_states = torch.tanh(self.dense(out)).permute([1,0,2]).contiguous()[:, -1, :]
                logits = self.lm_head(hidden_states)
                
                # Sample from distribution
                probs = F.softmax(logits / 0.8, dim=-1)  # Temperature sampling
                next_token = torch.multinomial(probs, 1)
                
                if next_token.item() == self.eos_id:
                    break
                    
                input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            samples.append(input_ids)
        
        # Pad all samples to the same length
        if not samples:
            return torch.tensor([[]], device=encoder_output.device)
        
        max_len = max(s.size(1) for s in samples)
        padded_samples = []
        for sample in samples:
            if sample.size(1) < max_len:
                padding = torch.full((1, max_len - sample.size(1)), 
                                    self.pad_id, 
                                    device=sample.device, 
                                    dtype=sample.dtype)
                sample = torch.cat([sample, padding], dim=1)
            padded_samples.append(sample)
        
        return torch.cat(padded_samples, dim=0)
    
    def generate_predictions(self, encoder_output, source_mask):
        """Generate predictions using beam search (original implementation)"""
        preds = []
        zero = torch.tensor([0], dtype=torch.long, device=encoder_output.device)
        
        for i in range(encoder_output.shape[1]):
            context = encoder_output[:, i:i+1]
            context_mask = source_mask[i:i+1, :]
            beam = Beam(self.beam_size, self.sos_id, self.eos_id, device=encoder_output.device)
            input_ids = beam.getCurrentState()
            context = context.repeat(1, self.beam_size, 1)
            context_mask = context_mask.repeat(self.beam_size, 1)
            
            for _ in range(self.max_length):
                if beam.done():
                    break
                    
                attn_mask = -1e4 * (1 - self.bias[:input_ids.shape[1], :input_ids.shape[1]])
                tgt_embeddings = self.encoder.embeddings(input_ids).permute([1,0,2]).contiguous()
                
                out = self.decoder(
                    tgt_embeddings, context,
                    tgt_mask=attn_mask,
                    memory_key_padding_mask=(1-context_mask).bool()
                )
                
                out = torch.tanh(self.dense(out))
                hidden_states = out.permute([1,0,2]).contiguous()[:, -1, :]
                out = self.lsm(self.lm_head(hidden_states)).data
                beam.advance(out)
                input_ids.data.copy_(input_ids.data.index_select(0, beam.getCurrentOrigin()))
                input_ids = torch.cat((input_ids, beam.getCurrentState()), -1)
            
            hyp = beam.getHyp(beam.getFinal())
            pred = beam.buildTargetTokens(hyp)[:self.beam_size]
            pred = [torch.cat([x.view(-1) for x in p] + [zero] * (self.max_length - len(p))).view(1, -1) for p in pred]
            preds.append(torch.cat(pred, 0).unsqueeze(0))
        
        preds = torch.cat(preds, 0)
        return preds


# Import Beam class from original implementation
class Beam(object):
    def __init__(self, size, sos, eos, device='cuda'):
        self.size = size
        self.device = device
        # Use the device parameter instead of hardcoding cuda
        self.scores = torch.zeros(size, dtype=torch.float, device=self.device)
        self.prevKs = []
        self.nextYs = [torch.zeros(size, dtype=torch.long, device=self.device)]
        self.nextYs[0][0] = sos
        self._eos = eos
        self.eosTop = False
        self.finished = []

    def getCurrentState(self):
        batch = torch.tensor(self.nextYs[-1], dtype=torch.long, device=self.device).view(-1, 1)
        return batch

    def getCurrentOrigin(self):
        return self.prevKs[-1]

    def advance(self, wordLk):
        numWords = wordLk.size(1)
        if len(self.prevKs) > 0:
            beamLk = wordLk + self.scores.unsqueeze(1).expand_as(wordLk)
            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] == self._eos:
                    beamLk[i] = -1e20
        else:
            beamLk = wordLk[0]
        flatBeamLk = beamLk.view(-1)
        bestScores, bestScoresId = flatBeamLk.topk(self.size, 0, True, True)
        self.scores = bestScores
        prevK = bestScoresId // numWords
        self.prevKs.append(prevK)
        self.nextYs.append((bestScoresId - prevK * numWords))

        for i in range(self.nextYs[-1].size(0)):
            if self.nextYs[-1][i] == self._eos:
                s = self.scores[i]
                self.finished.append((s, len(self.nextYs) - 1, i))

        if self.nextYs[-1][0] == self._eos:
            self.eosTop = True

    def done(self):
        return self.eosTop and len(self.finished) >= self.size

    def getFinal(self):
        if len(self.finished) == 0:
            self.finished.append((self.scores[0], len(self.nextYs) - 1, 0))
        self.finished.sort(key=lambda a: -a[0])
        if len(self.finished) != self.size:
            unfinished = []
            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] != self._eos:
                    s = self.scores[i]
                    unfinished.append((s, len(self.nextYs) - 1, i))
            unfinished.sort(key=lambda a: -a[0])
            self.finished += unfinished[:self.size - len(self.finished)]
        return self.finished[:self.size]

    def getHyp(self, beam_res):
        hyps = []
        for _, timestep, k in beam_res:
            hyp = []
            for j in range(len(self.prevKs[:timestep]) - 1, -1, -1):
                hyp.append(self.nextYs[j+1][k])
                k = self.prevKs[j][k]
            hyps.append(hyp[::-1])
        return hyps
    
    def buildTargetTokens(self, preds):
        sentence = []
        for pred in preds:
            tokens = []
            for tok in pred:
                if tok == self._eos:
                    break
                tokens.append(tok)
            sentence.append(tokens)
        return sentence

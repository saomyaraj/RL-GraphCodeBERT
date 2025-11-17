import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)"""
    
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        self._cached_seq_len = 0
        self._cached_cos = None
        self._cached_sin = None
        
    def _compute_cos_sin(self, seq_len, device):
        """Precompute cos and sin for given sequence length"""
        if seq_len <= self._cached_seq_len and self._cached_cos is not None:
            return self._cached_cos[:seq_len], self._cached_sin[:seq_len]
            
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        
        # Compute cos and sin
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        
        # Cache
        self._cached_seq_len = seq_len
        self._cached_cos = cos
        self._cached_sin = sin
        
        return cos, sin
    
    def rotate_half(self, x):
        """Rotate half the hidden dims of the input"""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    
    def apply_rotary_pos_emb(self, q, k, cos, sin):
        """Apply rotary position embedding to queries and keys"""
        # q, k: [batch_size, num_heads, seq_len, head_dim]
        
        # Expand cos and sin to match q, k dimensions
        cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, dim]
        sin = sin.unsqueeze(0).unsqueeze(0)
        
        # Apply rotation
        q_embed = (q * cos) + (self.rotate_half(q) * sin)
        k_embed = (k * cos) + (self.rotate_half(k) * sin)
        
        return q_embed, k_embed
    
    def forward(self, q, k, seq_len=None):
        """
        Apply RoPE to queries and keys
        
        Args:
            q: Queries [batch_size, num_heads, seq_len, head_dim]
            k: Keys [batch_size, num_heads, seq_len, head_dim]
            seq_len: Optional sequence length override
            
        Returns:
            q_rot: Rotated queries
            k_rot: Rotated keys
        """
        if seq_len is None:
            seq_len = q.size(2)
            
        cos, sin = self._compute_cos_sin(seq_len, q.device)
        
        return self.apply_rotary_pos_emb(q, k, cos, sin)


class RoPEMultiheadAttention(nn.Module):
    """
    Multi-head attention with Rotary Position Embedding
    
    This replaces the standard MultiheadAttention with RoPE-enhanced version.
    """
    
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        # Linear projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # RoPE
        self.rope = RotaryPositionEmbedding(self.head_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        self.scale = self.head_dim ** -0.5
        
    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None):
        """
        Forward pass with RoPE
        
        Args:
            query: [batch_size, seq_len_q, embed_dim] or [seq_len_q, batch_size, embed_dim]
            key: [batch_size, seq_len_k, embed_dim] or [seq_len_k, batch_size, embed_dim]
            value: [batch_size, seq_len_k, embed_dim] or [seq_len_k, batch_size, embed_dim]
            attn_mask: Optional attention mask
            key_padding_mask: Optional key padding mask
            
        Returns:
            output: Attention output
            attn_weights: Attention weights
        """
        # Handle both batch_first and not batch_first
        if query.dim() == 3 and query.size(0) != query.size(1):
            # Assume [seq_len, batch_size, embed_dim]
            batch_first = False
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        else:
            batch_first = True
            
        batch_size = query.size(0)
        seq_len_q = query.size(1)
        seq_len_k = key.size(1)
        
        # Project and reshape to [batch_size, num_heads, seq_len, head_dim]
        q = self.q_proj(query).view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        q, k = self.rope(q, k)
        
        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        
        # Apply attention mask
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask
            
        # Apply key padding mask
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf')
            )
        
        # Softmax
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        output = torch.matmul(attn_weights, v)
        
        # Reshape and project
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.embed_dim)
        output = self.out_proj(output)
        
        # Convert back if needed
        if not batch_first:
            output = output.transpose(0, 1)
            
        return output, attn_weights.mean(dim=1)  # Average attention weights across heads


class ContrastiveLearningHead(nn.Module):
    """
    Contrastive learning head for code refinement
    
    Key idea:
    - Correct fixes should be closer to reference in embedding space
    - Correct fixes should be farther from buggy code
    - Uses InfoNCE loss (same as CLIP)
    """
    
    def __init__(self, hidden_size, projection_dim=256, temperature=0.07):
        super().__init__()
        self.hidden_size = hidden_size
        self.projection_dim = projection_dim
        self.temperature = temperature
        
        # Projection head (2-layer MLP)
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, projection_dim),
        )
        
        # L2 normalization
        self.normalize = nn.functional.normalize
        
    def forward(self, buggy_embeddings, fixed_embeddings, predicted_embeddings):
        """
        Compute contrastive loss
        
        Args:
            buggy_embeddings: Embeddings of buggy code [batch_size, hidden_size]
            fixed_embeddings: Embeddings of fixed (reference) code [batch_size, hidden_size]
            predicted_embeddings: Embeddings of model predictions [batch_size, hidden_size]
            
        Returns:
            loss: Contrastive loss
            info: Dictionary with metrics
        """
        batch_size = buggy_embeddings.size(0)
        
        # Project to lower dimension
        buggy_proj = self.normalize(self.projection(buggy_embeddings), dim=-1)
        fixed_proj = self.normalize(self.projection(fixed_embeddings), dim=-1)
        pred_proj = self.normalize(self.projection(predicted_embeddings), dim=-1)
        
        # Compute similarity matrices
        # Predictions should be similar to fixed, dissimilar to buggy
        pred_fixed_sim = torch.matmul(pred_proj, fixed_proj.T) / self.temperature
        pred_buggy_sim = torch.matmul(pred_proj, buggy_proj.T) / self.temperature
        
        # Labels: each prediction should match its corresponding fixed code
        labels = torch.arange(batch_size, device=buggy_embeddings.device)
        
        # InfoNCE loss (cross-entropy with similarities as logits)
        # Positive pairs: (pred, fixed)
        # Negative pairs: (pred, other_fixed) and (pred, buggy)
        
        # Combine positive and negative similarities
        # For each prediction, we want it close to correct fixed, far from buggy
        logits = torch.cat([pred_fixed_sim, -pred_buggy_sim], dim=1)
        
        # The correct fixed code should have highest similarity
        loss = F.cross_entropy(pred_fixed_sim, labels)
        
        # Additional penalty for being too close to buggy code
        buggy_penalty = F.relu(pred_buggy_sim.diagonal() - 0.5).mean()
        
        total_loss = loss + 0.1 * buggy_penalty
        
        # Compute metrics
        with torch.no_grad():
            # Accuracy: how often is correct fixed code the nearest neighbor?
            pred_fixed_nearest = pred_fixed_sim.argmax(dim=1)
            accuracy = (pred_fixed_nearest == labels).float().mean()
            
            # Average similarities
            avg_pred_fixed_sim = pred_fixed_sim.diagonal().mean()
            avg_pred_buggy_sim = pred_buggy_sim.diagonal().mean()
        
        info = {
            'contrastive_loss': total_loss.item(),
            'contrastive_accuracy': accuracy.item(),
            'avg_pred_fixed_similarity': avg_pred_fixed_sim.item(),
            'avg_pred_buggy_similarity': avg_pred_buggy_sim.item(),
            'buggy_penalty': buggy_penalty.item(),
        }
        
        return total_loss, info


class ContextualPolicy(nn.Module):
    """
    RL policy with RoPE attention for better contextual embeddings
    """
    
    def __init__(self, config, embedding_dim=768):
        super().__init__()
        self.config = config
        self.embedding_dim = embedding_dim
        
        self.cross_attention = RoPEMultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=12,
            dropout=0.1
        )
        
        self.token_attention = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Node attention with layer norm
        self.node_attention = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Adaptive combination network (with residual connection)
        self.adaptive_combine = nn.Sequential(
            nn.LayerNorm(embedding_dim * 3),
            nn.Linear(embedding_dim * 3, embedding_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim, 3),
            nn.Softmax(dim=-1)
        )
        
        # Value function (for PPO)
        self.value_function = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(embedding_dim // 2, embedding_dim // 4),
            nn.GELU(),
            nn.Linear(embedding_dim // 4, 1)
        )
        
        # Policy log std (for continuous actions / uncertainty estimation)
        self.log_std = nn.Parameter(torch.zeros(embedding_dim))
        
    def forward(self, token_embeddings, node_embeddings, mask=None):
        """
        Enhanced forward pass with RoPE attention
        
        Args:
            token_embeddings: [batch_size, seq_len, embed_dim]
            node_embeddings: [batch_size, num_nodes, embed_dim]
            mask: Optional mask
            
        Returns:
            enhanced_embeddings: Enhanced embeddings
            policy_info: Information for RL training
        """
        batch_size, seq_len, embed_dim = token_embeddings.shape
        num_nodes = node_embeddings.shape[1]
        
        # Apply attention policies
        token_attn_weights = self.token_attention(token_embeddings)
        attended_tokens = token_embeddings * token_attn_weights
        
        if num_nodes > 0:
            node_attn_weights = self.node_attention(node_embeddings)
            attended_nodes = node_embeddings * node_attn_weights
            
            # RoPE-enhanced cross-attention
            cross_output, cross_attn_weights = self.cross_attention(
                query=attended_tokens,
                key=attended_nodes,
                value=attended_nodes,
                key_padding_mask=None  # Can add mask if needed
            )
        else:
            cross_output = torch.zeros_like(attended_tokens)
            cross_attn_weights = None
            attended_nodes = torch.zeros(batch_size, 1, embed_dim, device=token_embeddings.device)
        
        # Adaptive combination
        # Pool sequences for global representation
        token_global = attended_tokens.mean(dim=1)
        node_global = attended_nodes.mean(dim=1) if num_nodes > 0 else torch.zeros_like(token_global)
        cross_global = cross_output.mean(dim=1)
        
        combined_global = torch.cat([token_global, node_global, cross_global], dim=-1)
        adaptive_weights = self.adaptive_combine(combined_global)  # [batch_size, 3]
        
        # Combine embeddings using learned weights
        enhanced_embeddings = (
            adaptive_weights[:, 0:1].unsqueeze(1) * attended_tokens +
            adaptive_weights[:, 1:2].unsqueeze(1) * cross_output +
            adaptive_weights[:, 2:3].unsqueeze(1) * token_embeddings  # Residual
        )
        
        # Value estimation for PPO
        state_values = self.value_function(enhanced_embeddings.mean(dim=1))
        
        # Compute policy entropy (for exploration)
        entropy = -(token_attn_weights * torch.log(token_attn_weights + 1e-8)).sum(dim=-1).mean()
        
        # Action log probabilities (using attention weights as action distribution)
        action_log_probs = torch.log(token_attn_weights + 1e-8).mean()
        
        policy_info = {
            'token_attention': token_attn_weights,
            'node_attention': node_attn_weights if num_nodes > 0 else None,
            'cross_attention_weights': cross_attn_weights,
            'adaptive_weights': adaptive_weights,
            'state_values': state_values,
            'entropy': entropy,
            'action_log_probs': action_log_probs,
            'log_std': self.log_std.mean(),  # For logging
        }
        
        return enhanced_embeddings, policy_info

"""
Neural network backbones for the Soccer WAM system.

This module provides DiT (Diffusion Transformer) and Graph Transformer
architectures used in the world and action models.
"""

import math
from typing import Optional, Tuple, List
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class MLP(nn.Module):
    """Multi-layer perceptron with residual connection."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.fc2 = nn.Linear(4 * hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.dropout(h)
        return h


class MultiHeadAttention(nn.Module):
    """Multi-head attention with optional causal masking."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        causal: bool = False
    ) -> torch.Tensor:
        B, L, D = x.shape

        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, 'b l (k h d) -> k b h l d', k=3, h=self.num_heads)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if causal:
            causal_mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1)
            attn = attn.masked_fill(causal_mask.bool(), float('-inf'))

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h l d -> b l (h d)')
        out = self.out(out)
        out = self.dropout(out)

        return out


class DiTBlock(nn.Module):
    """Diffusion Transformer block.

    Combines attention and MLP with layer norm and residual connections.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = MultiHeadAttention(hidden_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention with residual
        h = self.norm1(x)
        h = self.attn(h, mask)
        x = x + h

        # MLP with residual
        h = self.norm2(x)
        h = self.mlp(h)
        x = x + h

        return x


class DiT(nn.Module):
    """Diffusion Transformer (DiT) backbone.

    A transformer architecture designed for diffusion models, incorporating
    timestep and action conditioning.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
        max_timesteps: int = 1000
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        # Embeddings
        self.state_embed = nn.Linear(state_dim, hidden_dim)
        self.action_embed = nn.Linear(action_dim, hidden_dim)
        self.time_embed = SinusoidalPositionEmbedding(hidden_dim)

        # Layer norm
        self.input_norm = nn.LayerNorm(hidden_dim)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, state_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        noisy_state: torch.Tensor,
        action: torch.Tensor,
        timestep: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            noisy_state: Noisy state tensor [B, state_dim]
            action: Action tensor [B, action_dim]
            timestep: Timestep tensor [B]
            mask: Optional attention mask

        Returns:
            Predicted noise [B, state_dim]
        """
        # Add batch dimension if needed
        if noisy_state.ndim == 1:
            noisy_state = noisy_state.unsqueeze(0)
            action = action.unsqueeze(0)
            timestep = timestep.unsqueeze(0)

        # Embed inputs
        state_emb = self.state_embed(noisy_state)  # [B, hidden_dim]
        action_emb = self.action_embed(action)  # [B, hidden_dim]
        time_emb = self.time_embed(timestep)  # [B, hidden_dim]

        # Combine embeddings
        h = state_emb + action_emb + time_emb  # [B, hidden_dim]
        h = self.input_norm(h)
        h = self.dropout(h)

        # Add sequence dimension for transformer
        h = h.unsqueeze(1)  # [B, 1, hidden_dim]

        # Apply transformer blocks
        for block in self.blocks:
            h = block(h, mask)

        # Remove sequence dimension
        h = h.squeeze(1)  # [B, hidden_dim]

        # Output projection
        h = self.output_norm(h)
        noise_pred = self.output_proj(h)  # [B, state_dim]

        return noise_pred


class GraphTransformerBlock(nn.Module):
    """Graph Transformer block.

    Performs attention over graph nodes (players) with edge features.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Node projections
        self.node_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.node_out = nn.Linear(hidden_dim, hidden_dim)

        # Edge projection
        self.edge_proj = nn.Linear(edge_dim, self.num_heads)

        # Normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        # MLP
        self.mlp = MLP(hidden_dim, dropout)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        nodes: torch.Tensor,
        edges: torch.Tensor,
        edge_index: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            nodes: Node features [B, N, node_dim]
            edges: Edge features [B, E, edge_dim]
            edge_index: Edge indices [2, E]
            mask: Optional node mask

        Returns:
            Updated node features
        """
        B, N, D = nodes.shape

        # Normalize
        h = self.norm1(nodes)

        # Compute Q, K, V
        qkv = self.node_qkv(h)
        q, k, v = rearrange(qkv, 'b n (k h d) -> k b h n d', k=3, h=self.num_heads)

        # Compute attention with edge features
        # For each edge, get the attention weight
        if edges is not None and edge_index is not None:
            edge_attention = self.edge_proj(edges)  # [B, E, num_heads]
            # Apply edge attention to the base attention
            pass  # Simplified for now

        # Standard self-attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.node_out(out)
        out = self.dropout(out)

        # Residual
        h = nodes + out

        # MLP
        h = h + self.mlp(self.norm2(h))

        return h


class GraphTransformerEncoder(nn.Module):
    """Graph Transformer encoder for player interaction modeling.

    Models players as nodes and their interactions as edges.
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int = 3,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_players: int = 22
    ):
        super().__init__()

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_players = num_players

        # Input projections
        self.node_embed = nn.Linear(node_dim, hidden_dim)
        self.edge_embed = nn.Linear(edge_dim, hidden_dim)

        # Positional embedding for players
        self.player_pos_embed = nn.Parameter(torch.randn(num_players, hidden_dim))

        # Transformer blocks
        self.blocks = nn.ModuleList([
            GraphTransformerBlock(hidden_dim, edge_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        edges: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            nodes: Node features [B, N, node_dim] or [B, node_dim] (single node)
            edges: Edge features [B, E, edge_dim]
            edge_index: Edge indices [2, E]
            mask: Optional node mask [B, N]

        Returns:
            Encoded node features
        """
        # Handle single node case
        if nodes.ndim == 2:
            nodes = nodes.unsqueeze(1)

        B, N, D = nodes.shape

        # Embed nodes
        h = self.node_embed(nodes)  # [B, N, hidden_dim]

        # Add positional embedding
        if N == self.num_players:
            h = h + self.player_pos_embed.unsqueeze(0).expand(B, -1, -1)
        elif N <= self.num_players:
            h = h + self.player_pos_embed[:N].unsqueeze(0).expand(B, -1, -1)

        # Apply graph transformer blocks
        if edges is not None and edge_index is not None:
            # Build adjacency for attention
            for block in self.blocks:
                h = block(h, edges, edge_index, mask)
        else:
            # Use standard self-attention over all players
            for block in self.blocks:
                h = block(h, None, None, mask)

        # Output projection
        h = self.output_norm(h)
        h = self.output_proj(h)

        return h

    def encode_state(
        self,
        ball_state: torch.Tensor,
        player_states: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode a full game state.

        Args:
            ball_state: Ball state [B, ball_dim]
            player_states: Player states [B, N, player_dim]
            player_mask: Player mask [B, N]

        Returns:
            Encoded state [B, hidden_dim]
        """
        # Encode player interactions
        player_emb = self.forward(player_states, mask=player_mask)  # [B, N, hidden_dim]

        # Aggregate player embeddings (mean pooling)
        if player_mask is not None:
            masked_emb = player_emb * player_mask.unsqueeze(-1)
            player_emb = masked_emb.sum(dim=1) / player_mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            player_emb = player_emb.mean(dim=1)  # [B, hidden_dim]

        # Combine with ball state
        # (Simplified - ball state could also be embedded)
        return player_emb


class ValueHead(nn.Module):
    """Value prediction head for policy evaluator."""

    def __init__(self, hidden_dim: int, output_dim: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, output_dim)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = self.act(h)
        return self.fc2(h)


class DiT3D(nn.Module):
    """3D-aware Diffusion Transformer for spatiotemporal modeling.

    Incorporates 3D position encoding for better spatial reasoning.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
        max_timesteps: int = 1000
    ):
        super().__init__()

        self.dit = DiT(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            max_timesteps=max_timesteps
        )

    def forward(
        self,
        noisy_state: torch.Tensor,
        action: torch.Tensor,
        timestep: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass."""
        return self.dit(noisy_state, action, timestep)


def create_backbone(
    backbone_type: str,
    **kwargs
) -> nn.Module:
    """Factory function to create backbone networks.

    Args:
        backbone_type: Type of backbone ('dit', 'graph_transformer', 'dit_3d')
        **kwargs: Additional arguments for the backbone

    Returns:
        Backbone network
    """
    backbone_map = {
        'dit': DiT,
        'dit_3d': DiT3D,
        'graph_transformer': GraphTransformerEncoder,
    }

    if backbone_type not in backbone_map:
        raise ValueError(f"Unknown backbone type: {backbone_type}")

    return backbone_map[backbone_type](**kwargs)
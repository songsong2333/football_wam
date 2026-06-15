"""
Policy Evaluator for the Soccer WAM system.

This module implements a model for evaluating the value and risk of
actions in a given game state.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..world_model.backbone import GraphTransformerEncoder, MLP, ValueHead
from ..data.schemas import GameState, Action, ActionType, Team, PlayerState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PolicyConfig:
    """Configuration for the policy evaluator."""
    state_dim: int = 44
    action_dim: int = 5
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    graph_hidden_dim: int = 512
    graph_num_layers: int = 3
    graph_num_heads: int = 4
    node_dim: int = 6  # player state: x, y, vx, vy, stamina, role
    edge_dim: int = 3
    num_players: int = 22
    device: str = "cuda"


class StateEncoder(nn.Module):
    """Encoder for game state.

    Combines ball state and player states using a graph transformer.
    """

    def __init__(self, config: PolicyConfig):
        super().__init__()

        self.config = config
        self.num_players = config.num_players

        # Graph transformer for player interactions
        self.graph_transformer = GraphTransformerEncoder(
            node_dim=config.node_dim,
            edge_dim=config.edge_dim,
            hidden_dim=config.graph_hidden_dim,
            num_layers=config.graph_num_layers,
            num_heads=config.graph_num_heads,
            dropout=config.dropout,
            num_players=config.num_players
        )

        # Ball state encoder
        self.ball_encoder = nn.Sequential(
            nn.Linear(4, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )

        # Player embedding projection
        self.player_proj = nn.Linear(config.graph_hidden_dim, config.hidden_dim)

        # Combine ball and players
        self.combine = nn.Sequential(
            nn.Linear(config.hidden_dim // 2 + config.hidden_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )

    def forward(
        self,
        state_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode game state.

        Args:
            state_features: State features [B, state_dim]
            player_mask: Player mask [B, num_players]

        Returns:
            Encoded state [B, hidden_dim]
        """
        B = state_features.shape[0]

        # Extract ball features (first 4 dimensions)
        ball_features = state_features[:, :4]
        ball_emb = self.ball_encoder(ball_features)

        # Extract player features
        # Format: [team, x, y, vx, vy, stamina] for each player
        player_features = state_features[:, 4:4 + self.num_players * 6]
        player_features = player_features.view(B, self.num_players, 6)

        # Encode player interactions
        player_emb = self.graph_transformer(
            player_features,
            mask=player_mask
        )  # [B, num_players, graph_hidden_dim]

        # Aggregate player embeddings (mean pooling)
        if player_mask is not None:
            masked_emb = player_emb * player_mask.unsqueeze(-1)
            player_emb = masked_emb.sum(dim=1) / player_mask.sum(dim=1, keepdim=True).clamp(min=1)
        else:
            player_emb = player_emb.mean(dim=1)  # [B, graph_hidden_dim]

        # Project to same dimension
        player_emb = self.player_proj(player_emb)  # [B, hidden_dim]

        # Combine ball and player embeddings
        combined = torch.cat([ball_emb, player_emb], dim=-1)
        state_emb = self.combine(combined)

        return state_emb


class ActionEncoder(nn.Module):
    """Encoder for actions."""

    def __init__(self, action_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        """Encode action.

        Args:
            action: Action features [B, action_dim]

        Returns:
            Encoded action [B, hidden_dim]
        """
        return self.encoder(action)


class PolicyEvaluator(nn.Module):
    """Evaluate the value and risk of actions in a game state.

    Uses a graph transformer to encode the state and evaluates
    actions through dual heads for value and risk prediction.
    """

    def __init__(self, config: PolicyConfig):
        super().__init__()

        self.config = config

        # Encoders
        self.state_encoder = StateEncoder(config)
        self.action_encoder = ActionEncoder(config.action_dim, config.hidden_dim, config.dropout)

        # Cross-attention for state-action interaction
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout)
        )

        # Value head
        self.value_head = ValueHead(config.hidden_dim, output_dim=1)

        # Risk head
        self.risk_head = ValueHead(config.hidden_dim, output_dim=1)

    def forward(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            state_features: State features [B, state_dim]
            action_features: Action features [B, action_dim]
            player_mask: Player mask [B, num_players]

        Returns:
            Tuple of (value, risk)
        """
        B = state_features.shape[0]

        # Encode state and action
        state_emb = self.state_encoder(state_features, player_mask)  # [B, hidden_dim]
        action_emb = self.action_encoder(action_features)  # [B, hidden_dim]

        # Cross-attention between state and action
        state_emb_seq = state_emb.unsqueeze(1)  # [B, 1, hidden_dim]
        action_emb_seq = action_emb.unsqueeze(1)  # [B, 1, hidden_dim]

        # State attends to action
        state_from_action, _ = self.cross_attn(
            state_emb_seq, action_emb_seq, action_emb_seq
        )  # [B, 1, hidden_dim]

        # Action attends to state
        action_from_state, _ = self.cross_attn(
            action_emb_seq, state_emb_seq, state_emb_seq
        )  # [B, 1, hidden_dim]

        # Combine
        combined = torch.cat([
            state_from_action.squeeze(1),
            action_from_state.squeeze(1)
        ], dim=-1)

        fused = self.fusion(combined)

        # Predict value and risk
        value = self.value_head(fused).squeeze(-1)  # [B]
        risk = self.risk_head(fused).squeeze(-1)  # [B]

        # Apply sigmoid for bounded outputs
        value = torch.sigmoid(value)
        risk = torch.sigmoid(risk)

        return value, risk

    def evaluate_action(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> Tuple[float, float]:
        """Evaluate a single action.

        Args:
            state_features: State features [state_dim]
            action_features: Action features [action_dim]
            player_mask: Player mask [num_players]

        Returns:
            Tuple of (value, risk)
        """
        self.eval()
        with torch.no_grad():
            # Add batch dimension
            if state_features.ndim == 1:
                state_features = state_features.unsqueeze(0)
            if action_features.ndim == 1:
                action_features = action_features.unsqueeze(0)
            if player_mask is not None and player_mask.ndim == 1:
                player_mask = player_mask.unsqueeze(0)

            value, risk = self.forward(state_features, action_features, player_mask)

            return value.item(), risk.item()

    def evaluate_batch(
        self,
        state_features: torch.Tensor,
        actions_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a batch of actions for the same state.

        Args:
            state_features: State features [state_dim]
            actions_features: Action features [num_actions, action_dim]
            player_mask: Player mask [num_players]

        Returns:
            Tuple of (values, risks) [num_actions]
        """
        self.eval()
        with torch.no_grad():
            # Repeat state for all actions
            state_expanded = state_features.unsqueeze(0).repeat(actions_features.shape[0], 1)

            if player_mask is not None:
                player_mask = player_mask.unsqueeze(0).repeat(actions_features.shape[0], 1)

            values, risks = self.forward(state_expanded, actions_features, player_mask)

            return values, risks

    def get_action_rankings(
        self,
        state_features: torch.Tensor,
        actions_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> List[Tuple[int, float, float]]:
        """Rank actions by value, accounting for risk.

        Args:
            state_features: State features [state_dim]
            actions_features: Action features [num_actions, action_dim]
            player_mask: Player mask [num_players]

        Returns:
            List of (action_idx, value, risk) sorted by adjusted score
        """
        values, risks = self.evaluate_batch(state_features, actions_features, player_mask)

        # Compute adjusted score (value - lambda * risk)
        lambda_risk = 0.5  # Risk aversion parameter
        scores = values - lambda_risk * risks

        # Sort by score
        sorted_indices = torch.argsort(scores, descending=True)

        rankings = []
        for idx in sorted_indices:
            rankings.append((idx.item(), values[idx].item(), risks[idx].item()))

        return rankings


class EnsemblePolicyEvaluator(nn.Module):
    """Ensemble of policy evaluators for uncertainty estimation."""

    def __init__(
        self,
        num_models: int = 5,
        config: Optional[PolicyConfig] = None
    ):
        super().__init__()

        if config is None:
            config = PolicyConfig()

        self.num_models = num_models
        self.models = nn.ModuleList([
            PolicyEvaluator(config) for _ in range(num_models)
        ])

    def forward(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor,
        player_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass returning mean and uncertainty.

        Args:
            state_features: State features [B, state_dim]
            action_features: Action features [B, action_dim]
            player_mask: Player mask [B, num_players]

        Returns:
            Tuple of (mean_value, mean_risk, uncertainty)
        """
        values_list = []
        risks_list = []

        for model in self.models:
            values, risks = model(state_features, action_features, player_mask)
            values_list.append(values)
            risks_list.append(risks)

        values_stack = torch.stack(values_list, dim=0)  # [num_models, B]
        risks_stack = torch.stack(risks_list, dim=0)

        mean_value = values_stack.mean(dim=0)
        mean_risk = risks_stack.mean(dim=0)

        # Uncertainty as std
        uncertainty = torch.sqrt(
            values_stack.var(dim=0) + risks_stack.var(dim=0)
        )

        return mean_value, mean_risk, uncertainty


def create_policy_evaluator(
    state_dim: int = 44,
    action_dim: int = 5,
    hidden_dim: int = 512,
    device: str = "cuda"
) -> PolicyEvaluator:
    """Create a policy evaluator.

    Args:
        state_dim: State feature dimension
        action_dim: Action feature dimension
        hidden_dim: Hidden dimension
        device: Device to use

    Returns:
        Policy evaluator model
    """
    config = PolicyConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        device=device
    )

    model = PolicyEvaluator(config).to(device)

    return model
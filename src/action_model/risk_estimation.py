"""
Risk estimation for soccer actions.

This module provides methods for estimating the risk associated with
different actions in a game state.
"""

from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import logging

import numpy as np
import torch
import torch.nn as nn

from .policy_evaluator import PolicyEvaluator, EnsemblePolicyEvaluator
from ..world_model.diffusion_world import DiffusionWorldModel, EnsembleWorldModel
from ..data.schemas import GameState, ActionType, distance_to_goal, is_in_penalty_area

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RiskAnalysis:
    """Result of risk analysis for an action."""
    action_id: str
    risk_score: float  # Overall risk [0, 1]
    turnover_probability: float  # Probability of losing possession
    counter_attack_risk: float  # Risk of counter-attack
    interception_risk: float  # Risk of interception
    uncertainty: float  # Model uncertainty in risk estimate
    explanation: str


class RiskEstimator:
    """Estimate risk of soccer actions using world model uncertainty."""

    def __init__(
        self,
        world_model: DiffusionWorldModel,
        policy_evaluator: PolicyEvaluator,
        num_samples: int = 10,
        device: str = "cuda"
    ):
        """Initialize the risk estimator.

        Args:
            world_model: World model for prediction
            policy_evaluator: Policy evaluator for value estimation
            num_samples: Number of Monte Carlo samples
            device: Device to use
        """
        self.world_model = world_model
        self.policy_evaluator = policy_evaluator
        self.num_samples = num_samples
        self.device = device

    def estimate_action_risk(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor
    ) -> RiskAnalysis:
        """Estimate the risk of an action.

        Args:
            state_features: State features [state_dim]
            action_features: Action features [action_dim]

        Returns:
            Risk analysis result
        """
        self.world_model.eval()
        self.policy_evaluator.eval()

        with torch.no_grad():
            # Add batch dimension
            state_b = state_features.unsqueeze(0).to(self.device)
            action_b = action_features.unsqueeze(0).to(self.device)

            # Monte Carlo sampling for uncertainty estimation
            predictions = []
            for _ in range(self.num_samples):
                pred_next_state = self.world_model.predict_next_state(
                    state_b, action_b, num_inference_steps=20
                )
                predictions.append(pred_next_state)

            # Stack predictions
            predictions = torch.stack(predictions)  # [num_samples, 1, state_dim]
            predictions = predictions.squeeze(1)  # [num_samples, state_dim]

            # Compute statistics
            mean_pred = predictions.mean(dim=0)
            std_pred = predictions.std(dim=0)

            # Estimate turnover risk from state variance
            turnover_risk = self._estimate_turnover_risk(mean_pred, std_pred)

            # Estimate counter-attack risk
            counter_attack_risk = self._estimate_counter_attack_risk(
                state_b, mean_pred
            )

            # Estimate interception risk
            interception_risk = self._estimate_interception_risk(
                state_b, action_b, mean_pred
            )

            # Overall risk (weighted combination)
            risk_score = (
                0.4 * turnover_risk +
                0.3 * counter_attack_risk +
                0.3 * interception_risk
            )

            # Uncertainty (std of predictions)
            uncertainty = std_pred.mean().item()

            # Generate explanation
            explanation = self._generate_risk_explanation(
                turnover_risk, counter_attack_risk, interception_risk
            )

        return RiskAnalysis(
            action_id="action",
            risk_score=risk_score,
            turnover_probability=turnover_risk,
            counter_attack_risk=counter_attack_risk,
            interception_risk=interception_risk,
            uncertainty=uncertainty,
            explanation=explanation
        )

    def _estimate_turnover_risk(
        self,
        mean_pred: torch.Tensor,
        std_pred: torch.Tensor
    ) -> float:
        """Estimate probability of turnover from prediction variance.

        Args:
            mean_pred: Mean predicted state
            std_pred: Standard deviation of predictions

        Returns:
            Turnover probability [0, 1]
        """
        # Higher variance in ball position = higher turnover risk
        ball_var = std_pred[:2].norm().item()

        # Normalize
        turnover_risk = min(ball_var * 5, 1.0)

        return float(turnover_risk)

    def _estimate_counter_attack_risk(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor
    ) -> float:
        """Estimate risk of counter-attack after failed action.

        Args:
            state: Current state
            next_state: Predicted next state

        Returns:
            Counter-attack risk [0, 1]
        """
        # If ball ends up in defensive half after attacking action, higher risk
        current_ball_x = state[0, 0].item()  # Normalized [0, 1]
        next_ball_x = next_state[0, 0].item()

        # If moving backward
        if next_ball_x < current_ball_x - 0.1:
            return 0.7

        # If ball ends up deep in own half
        if next_ball_x < 0.3:
            return 0.5

        return 0.1

    def _estimate_interception_risk(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor
    ) -> float:
        """Estimate risk of interception by opponent.

        Args:
            state: Current state
            action: Action to take
            next_state: Predicted next state

        Returns:
            Interception risk [0, 1]
        """
        # Extract action type and target
        action_type = action[0, 0].item()
        target_x = action[0, 1].item() * 105  # Denormalize
        pass_length = abs(target_x - state[0, 0].item() * 105)

        # Longer passes = higher interception risk
        if pass_length > 30:
            return 0.6
        elif pass_length > 20:
            return 0.4
        else:
            return 0.1

    def _generate_risk_explanation(
        self,
        turnover_risk: float,
        counter_attack_risk: float,
        interception_risk: float
    ) -> str:
        """Generate human-readable risk explanation.

        Args:
            turnover_risk: Turnover probability
            counter_attack_risk: Counter-attack risk
            interception_risk: Interception risk

        Returns:
            Explanation string
        """
        explanations = []

        if turnover_risk > 0.5:
            explanations.append(f"High turnover risk ({turnover_risk:.1%})")

        if counter_attack_risk > 0.5:
            explanations.append(f"Vulnerable to counter-attack ({counter_attack_risk:.1%})")

        if interception_risk > 0.5:
            explanations.append(f"Likely to be intercepted ({interception_risk:.1%})")

        if not explanations:
            return "Low risk action"

        return ". ".join(explanations) + "."


class ActionRiskComparison:
    """Compare risks of multiple actions."""

    def __init__(
        self,
        risk_estimator: RiskEstimator,
        world_model: Optional[DiffusionWorldModel] = None
    ):
        self.risk_estimator = risk_estimator
        self.world_model = world_model

    def compare_actions(
        self,
        state_features: torch.Tensor,
        action_list: List[torch.Tensor],
        action_names: Optional[List[str]] = None
    ) -> List[RiskAnalysis]:
        """Compare risks of multiple actions.

        Args:
            state_features: State features
            action_list: List of action features
            action_names: Optional action names

        Returns:
            List of risk analyses sorted by increasing risk
        """
        if action_names is None:
            action_names = [f"action_{i}" for i in range(len(action_list))]

        risk_analyses = []

        for i, action in enumerate(action_list):
            analysis = self.risk_estimator.estimate_action_risk(
                state_features, action
            )
            analysis.action_id = action_names[i]
            risk_analyses.append(analysis)

        # Sort by risk score
        risk_analyses.sort(key=lambda x: x.risk_score)

        return risk_analyses

    def get_safest_action(
        self,
        state_features: torch.Tensor,
        action_list: List[torch.Tensor],
        action_names: Optional[List[str]] = None
    ) -> RiskAnalysis:
        """Get the safest action from a list.

        Args:
            state_features: State features
            action_list: List of action features
            action_names: Optional action names

        Returns:
            Risk analysis for the safest action
        """
        analyses = self.compare_actions(state_features, action_list, action_names)
        return analyses[0]


def estimate_action_uncertainty(
    model: EnsemblePolicyEvaluator,
    state_features: torch.Tensor,
    action_features: torch.Tensor
) -> float:
    """Estimate uncertainty using ensemble variance.

    Args:
        model: Ensemble policy evaluator
        state_features: State features
        action_features: Action features

    Returns:
        Uncertainty score
    """
    model.eval()

    with torch.no_grad():
        if state_features.ndim == 1:
            state_features = state_features.unsqueeze(0)
        if action_features.ndim == 1:
            action_features = action_features.unsqueeze(0)

        _, _, uncertainty = model(state_features, action_features)

        return uncertainty.item()


def compute_risk_adjusted_value(
    value: float,
    risk: float,
    uncertainty: float = 0.0,
    risk_aversion: float = 0.5,
    uncertainty_aversion: float = 0.2
) -> float:
    """Compute risk-adjusted action value.

    Args:
        value: Predicted value
        risk: Risk score [0, 1]
        uncertainty: Model uncertainty [0, 1]
        risk_aversion: Risk aversion parameter
        uncertainty_aversion: Uncertainty aversion parameter

    Returns:
        Risk-adjusted value
    """
    adjusted_value = value - risk_aversion * risk - uncertainty_aversion * uncertainty
    return max(adjusted_value, 0.0)
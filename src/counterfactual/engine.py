"""
Counterfactual Engine for the Soccer WAM system.

This module implements the core counterfactual reasoning logic to find
optimal actions and evaluate decisions.
"""

from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import logging

import numpy as np
import torch

from ..world_model.diffusion_world import DiffusionWorldModel
from ..action_model.policy_evaluator import PolicyEvaluator
from ..action_model.risk_estimation import RiskEstimator
from ..world_model.action_space import SoccerActionSpace, default_action_space
from ..data.schemas import GameState, Action, ActionType, Team, distance_to_goal

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ActionEvaluation:
    """Evaluation result for a single action."""
    action: np.ndarray
    action_type: ActionType
    value: float
    risk: float
    future_value: float
    score: float
    uncertainty: float
    explanation: str


@dataclass
class CounterfactualResult:
    """Result of counterfactual analysis."""
    state: GameState
    actual_action: Action
    optimal_action: np.ndarray
    actual_evaluation: ActionEvaluation
    optimal_evaluation: ActionEvaluation
    regret: float
    all_evaluations: List[ActionEvaluation]
    explanation: str


class CounterfactualEngine:
    """Engine for counterfactual reasoning in soccer.

    Finds optimal actions by evaluating alternatives using the world model
    and action evaluator.
    """

    def __init__(
        self,
        world_model: DiffusionWorldModel,
        action_model: PolicyEvaluator,
        action_space: Optional[SoccerActionSpace] = None,
        risk_estimator: Optional[RiskEstimator] = None,
        device: str = "cuda"
    ):
        """Initialize the counterfactual engine.

        Args:
            world_model: World model for state prediction
            action_model: Action model for value evaluation
            action_space: Action space for sampling alternatives
            risk_estimator: Risk estimator (optional)
            device: Device to use
        """
        self.world_model = world_model
        self.action_model = action_model
        self.action_space = action_space or default_action_space
        self.risk_estimator = risk_estimator
        self.device = device

        # Hyperparameters for scoring
        self.value_weight = 1.0
        self.risk_weight = 0.5
        self.future_value_weight = 0.3

    def find_optimal_action(
        self,
        state: GameState,
        possible_actions: Optional[List[np.ndarray]] = None,
        num_samples: int = 20,
        horizon: int = 5,
        player_id: Optional[str] = None
    ) -> Tuple[np.ndarray, Dict[str, ActionEvaluation]]:
        """Find the optimal action from a given state.

        Args:
            state: Current game state
            possible_actions: Optional list of possible actions
            num_samples: Number of actions to evaluate if not provided
            horizon: Planning horizon
            player_id: ID of the player making the decision

        Returns:
            Tuple of (optimal_action, evaluations_dict)
        """
        # Convert state to features
        state_features = self._game_state_to_features(state)

        # Generate possible actions if not provided
        if possible_actions is None:
            possible_actions = self._generate_possible_actions(
                state, player_id, num_samples
            )

        # Evaluate each action
        evaluations = {}

        for i, action in enumerate(possible_actions):
            action_features = torch.from_numpy(action).float().to(self.device)

            # Evaluate action
            evaluation = self._evaluate_action(
                state_features, action_features, horizon
            )
            evaluations[f"action_{i}"] = evaluation

        # Find optimal action
        optimal_key = max(evaluations, key=lambda k: evaluations[k].score)
        optimal_action = possible_actions[int(optimal_key.split('_')[1])]

        return optimal_action, evaluations

    def analyze_decision(
        self,
        state: GameState,
        actual_action: Action,
        horizon: int = 5,
        num_alternatives: int = 20
    ) -> CounterfactualResult:
        """Analyze a specific decision.

        Args:
            state: Game state
            actual_action: Actual action taken
            horizon: Planning horizon
            num_alternatives: Number of alternative actions to evaluate

        Returns:
            Counterfactual analysis result
        """
        # Convert actual action to features
        actual_action_features = self._action_to_features(actual_action)

        # Generate alternative actions
        possible_actions = self._generate_possible_actions(
            state, actual_action.actor_id, num_alternatives
        )

        # Add actual action to possibilities
        possible_actions.append(actual_action_features)

        # Find optimal action
        optimal_action, evaluations = self.find_optimal_action(
            state, possible_actions, horizon=horizon
        )

        # Get evaluations
        actual_eval = self._evaluate_action(
            self._game_state_to_features(state),
            torch.from_numpy(actual_action_features).float().to(self.device),
            horizon
        )

        optimal_eval = evaluations[
            max(evaluations, key=lambda k: evaluations[k].score)
        ]

        # Compute regret
        regret = optimal_eval.score - actual_eval.score

        # Generate explanation
        explanation = self._generate_explanation(
            actual_eval, optimal_eval, regret
        )

        return CounterfactualResult(
            state=state,
            actual_action=actual_action,
            optimal_action=optimal_action,
            actual_evaluation=actual_eval,
            optimal_evaluation=optimal_eval,
            regret=regret,
            all_evaluations=list(evaluations.values()),
            explanation=explanation
        )

    def _evaluate_action(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor,
        horizon: int
    ) -> ActionEvaluation:
        """Evaluate a single action.

        Args:
            state_features: State features
            action_features: Action features
            horizon: Planning horizon

        Returns:
            Action evaluation
        """
        self.action_model.eval()
        self.world_model.eval()

        with torch.no_grad():
            # Ensure batch dimension
            if state_features.ndim == 1:
                state_features = state_features.unsqueeze(0)
            if action_features.ndim == 1:
                action_features = action_features.unsqueeze(0)

            # Get action type
            action_type_idx = int(action_features[0, 0].item())
            action_type = self.action_space.ACTION_TYPES[action_type_idx]

            # Evaluate immediate value and risk
            value, risk = self.action_model(state_features, action_features)

            # Estimate future value via world model simulation
            future_value = self._estimate_future_value(
                state_features, action_features, horizon
            )

            # Estimate uncertainty
            uncertainty = self._estimate_uncertainty(
                state_features, action_features
            )

            # Compute combined score
            score = (
                self.value_weight * value.item() -
                self.risk_weight * risk.item() +
                self.future_value_weight * future_value
            )

            # Generate explanation
            explanation = self._generate_action_explanation(
                action_type, value.item(), risk.item(), future_value
            )

        return ActionEvaluation(
            action=action_features.cpu().numpy()[0],
            action_type=action_type,
            value=value.item(),
            risk=risk.item(),
            future_value=future_value,
            score=score,
            uncertainty=uncertainty,
            explanation=explanation
        )

    def _estimate_future_value(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor,
        horizon: int
    ) -> float:
        """Estimate future value by simulating trajectory.

        Args:
            state_features: Current state
            action_features: Action to take
            horizon: Planning horizon

        Returns:
            Estimated future value
        """
        total_value = 0.0
        discount = 0.99

        current_state = state_features.clone()

        for step in range(horizon):
            # Predict next state
            next_state = self.world_model.predict_next_state(
                current_state, action_features, num_inference_steps=10
            )

            # Get value of next state (use best possible action)
            # Simplified: assume some baseline value
            state_value = self._estimate_state_value(next_state)

            total_value += (discount ** step) * state_value

            # Sample a new action for next step
            action_features = torch.from_numpy(
                self.action_space.sample()
            ).float().to(self.device).unsqueeze(0)

            current_state = next_state

        return total_value / horizon

    def _estimate_state_value(self, state_features: torch.Tensor) -> float:
        """Estimate the value of a state.

        Args:
            state_features: State features

        Returns:
            State value
        """
        # Use ball position as proxy for state value
        # Higher x (closer to opponent goal) = higher value
        ball_x = state_features[0, 0].item()

        # Normalize to [0, 1] (assuming attacking from left to right)
        state_value = ball_x

        return state_value

    def _estimate_uncertainty(
        self,
        state_features: torch.Tensor,
        action_features: torch.Tensor
    ) -> float:
        """Estimate prediction uncertainty.

        Args:
            state_features: State features
            action_features: Action features

        Returns:
            Uncertainty score
        """
        # For ensemble models, compute variance
        if hasattr(self.action_model, 'models'):
            _, _, uncertainty = self.action_model(state_features, action_features)
            return uncertainty.item()

        # For single model, use risk as proxy for uncertainty
        value, risk = self.action_model(state_features, action_features)
        return risk.item()

    def _generate_possible_actions(
        self,
        state: GameState,
        player_id: Optional[str],
        num_samples: int
    ) -> List[np.ndarray]:
        """Generate possible actions from the current state.

        Args:
            state: Current game state
            player_id: ID of the player
            num_samples: Number of actions to generate

        Returns:
            List of action vectors
        """
        if player_id is None:
            player_id = state.active_players[0].player_id

        # Get player position
        player = state.get_player(player_id)
        if player is None:
            player = state.active_players[0]

        player_pos = player.position
        ball_pos = state.ball.position
        team_attacking = state.possession == player.team

        # Generate actions using action space
        actions = self.action_space.generate_possible_actions(
            player_pos, ball_pos, team_attacking, num_samples
        )

        # Normalize actions
        normalized_actions = [
            self.action_space.normalize(action) for action in actions
        ]

        return normalized_actions

    def _game_state_to_features(self, state: GameState) -> torch.Tensor:
        """Convert game state to feature vector.

        Args:
            state: Game state

        Returns:
            Feature tensor
        """
        features = []

        # Ball state (x, y, vx, vy) - normalized
        features.extend([
            state.ball.position[0] / 105,
            state.ball.position[1] / 68,
            state.ball.velocity[0] / 10,
            state.ball.velocity[1] / 10
        ])

        # Player states
        for player in state.active_players[:22]:
            features.extend([
                float(player.team.value == 'home'),
                player.position[0] / 105,
                player.position[1] / 68,
                player.velocity[0] / 10,
                player.velocity[1] / 10,
                player.stamina / 100
            ])

        # Pad if needed
        while len(features) < 44:
            features.append(0.0)

        return torch.tensor(features[:44], dtype=torch.float32)

    def _action_to_features(self, action: Action) -> np.ndarray:
        """Convert Action to feature vector.

        Args:
            action: Action object

        Returns:
            Feature array
        """
        action_type_idx = self.action_space.action_type_to_idx[action.action_type]

        target_pos = action.target_position or (52.5, 34.0)
        power = action.power
        angle = action.angle

        return np.array([
            float(action_type_idx),
            target_pos[0] / 105,
            target_pos[1] / 68,
            power / 100,
            angle / np.pi
        ], dtype=np.float32)

    def _generate_explanation(
        self,
        actual_eval: ActionEvaluation,
        optimal_eval: ActionEvaluation,
        regret: float
    ) -> str:
        """Generate explanation for the counterfactual analysis.

        Args:
            actual_eval: Evaluation of actual action
            optimal_eval: Evaluation of optimal action
            regret: Regret score

        Returns:
            Explanation string
        """
        if regret < 0.1:
            return "Good decision. The chosen action was close to optimal."

        explanation = (
            f"Suboptimal decision (regret: {regret:.2f}). "
            f"The actual {actual_eval.action_type.value} had value {actual_eval.value:.2f}, "
            f"while the optimal {optimal_eval.action_type.value} would have value "
            f"{optimal_eval.value:.2f}. "
        )

        if optimal_eval.risk < actual_eval.risk:
            explanation += (
                f"The optimal action also had lower risk "
                f"({optimal_eval.risk:.2f} vs {actual_eval.risk:.2f}). "
            )

        explanation += f"Consider {optimal_eval.action_type.value} in similar situations."

        return explanation

    def _generate_action_explanation(
        self,
        action_type: ActionType,
        value: float,
        risk: float,
        future_value: float
    ) -> str:
        """Generate explanation for a single action evaluation.

        Args:
            action_type: Type of action
            value: Action value
            risk: Action risk
            future_value: Future value

        Returns:
            Explanation string
        """
        explanation = f"{action_type.value}: value={value:.2f}, risk={risk:.2f}"

        if future_value > 0.5:
            explanation += ", good future prospects"
        elif future_value < -0.2:
            explanation += ", limited future potential"

        if risk > 0.5:
            explanation += ", high risk"

        return explanation
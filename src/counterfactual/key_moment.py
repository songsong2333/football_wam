"""
Key moment detection for post-match analysis.

This module identifies important decision points in a match where
counterfactual analysis is most valuable.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from datetime import datetime
import logging

import numpy as np
import torch

from .engine import CounterfactualEngine, CounterfactualResult
from ..data.schemas import GameState, MatchData, Action, Team
from ..world_model.action_space import SoccerActionSpace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class KeyMoment:
    """A key decision moment in a match."""
    timestamp: float
    frame_id: int
    state: GameState
    actual_action: Action
    optimal_action: np.ndarray
    regret: float
    value_improvement: float
    risk_difference: float
    importance_score: float
    category: str  # "turnover", "shot_opportunity", "defensive", "transition"
    explanation: str

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp,
            'frame_id': self.frame_id,
            'regret': self.regret,
            'value_improvement': self.value_improvement,
            'risk_difference': self.risk_difference,
            'importance_score': self.importance_score,
            'category': self.category,
            'explanation': self.explanation
        }


@dataclass
class MatchAnalysis:
    """Complete analysis of a match."""
    match_id: str
    key_moments: List[KeyMoment]
    total_regret: float
    average_regret: float
    num_critical_decisions: int
    player_regrets: dict
    category_counts: dict

    def get_top_key_moments(self, n: int = 10) -> List[KeyMoment]:
        """Get top n key moments by regret."""
        return sorted(self.key_moments, key=lambda x: x.regret, reverse=True)[:n]

    def get_key_moments_by_player(self, player_id: str) -> List[KeyMoment]:
        """Get key moments for a specific player."""
        return [
            km for km in self.key_moments
            if km.actual_action.actor_id == player_id
        ]

    def get_key_moments_by_category(self, category: str) -> List[KeyMoment]:
        """Get key moments by category."""
        return [
            km for km in self.key_moments
            if km.category == category
        ]


class KeyMomentDetector:
    """Detect key decision moments in a match."""

    def __init__(
        self,
        counterfactual_engine: CounterfactualEngine,
        regret_threshold: float = 0.2,
        min_time_between_moments: float = 30.0  # seconds
    ):
        """Initialize the detector.

        Args:
            counterfactual_engine: Counterfactual reasoning engine
            regret_threshold: Minimum regret to be considered a key moment
            min_time_between_moments: Minimum time between key moments
        """
        self.engine = counterfactual_engine
        self.regret_threshold = regret_threshold
        self.min_time_between_moments = min_time_between_moments

    def identify_key_moments(
        self,
        match: MatchData,
        num_actions_to_analyze: Optional[int] = None,
        horizon: int = 5
    ) -> List[KeyMoment]:
        """Identify key moments in a match.

        Args:
            match: Match data
            num_actions_to_analyze: Number of actions to analyze (None for all)
            horizon: Planning horizon for counterfactual analysis

        Returns:
            List of key moments
        """
        key_moments = []
        last_moment_time = -float('inf')

        # Get action sequence
        action_sequence = match.get_action_sequence()

        if num_actions_to_analyze is not None:
            action_sequence = action_sequence[:num_actions_to_analyze]

        for i, (state, action) in enumerate(action_sequence):
            # Skip if too soon after previous moment
            if state.timestamp - last_moment_time < self.min_time_between_moments:
                continue

            # Check if this is an important decision point
            if not self._is_important_decision(state, action):
                continue

            # Analyze the decision
            try:
                result = self.engine.analyze_decision(
                    state, action, horizon=horizon
                )
            except Exception as e:
                logger.warning(f"Failed to analyze decision at {state.timestamp}: {e}")
                continue

            # Check if regret is above threshold
            if result.regret < self.regret_threshold:
                continue

            # Categorize the moment
            category = self._categorize_moment(state, action, result)

            # Compute importance score
            importance = self._compute_importance(result, category)

            # Create key moment
            key_moment = KeyMoment(
                timestamp=state.timestamp,
                frame_id=state.frame_id,
                state=state,
                actual_action=action,
                optimal_action=result.optimal_action,
                regret=result.regret,
                value_improvement=result.optimal_evaluation.value - result.actual_evaluation.value,
                risk_difference=result.actual_evaluation.risk - result.optimal_evaluation.risk,
                importance_score=importance,
                category=category,
                explanation=result.explanation
            )

            key_moments.append(key_moment)
            last_moment_time = state.timestamp

        return key_moments

    def _is_important_decision(self, state: GameState, action: Action) -> bool:
        """Check if a decision is potentially important.

        Args:
            state: Game state
            action: Action taken

        Returns:
            Whether this is an important decision
        """
        # Actions in attacking third
        if state.ball.position[0] > 70:
            return True

        # Actions near goal
        goal_distance = abs(105 - state.ball.position[0])
        if goal_distance < 25:
            return True

        # Shooting actions
        if action.action_type.value in ['shoot', 'cross']:
            return True

        # Actions that change possession
        if action.parameters.get('outcome', {}).get('name') == 'Incomplete':
            return True

        # Actions in final 10 minutes when score is close
        if state.timestamp > 5400:  # After 90 minutes
            if abs(state.score[0] - state.score[1]) <= 1:
                return True

        return False

    def _categorize_moment(
        self,
        state: GameState,
        action: Action,
        result: CounterfactualResult
    ) -> str:
        """Categorize a key moment.

        Args:
            state: Game state
            action: Action taken
            result: Counterfactual result

        Returns:
            Category string
        """
        ball_x = state.ball.position[0]

        # Shot opportunity in attacking third
        if ball_x > 75 and action.action_type.value == 'shoot':
            return "shot_opportunity"

        # Turnover in dangerous area
        if not action.successful and ball_x > 60:
            return "dangerous_turnover"

        # Turnover in own half
        if not action.successful and ball_x < 45:
            return "turnover"

        # Defensive action in penalty area
        if ball_x < 35 and action.action_type.value in ['tackle', 'clearance']:
            return "defensive"

        # Fast break opportunity
        if ball_x > 50 and action.action_type.value == 'pass':
            return "transition"

        # Cross into box
        if action.action_type.value == 'cross' and ball_x > 85:
            return "crossing"

        # Default
        return "other"

    def _compute_importance(
        self,
        result: CounterfactualResult,
        category: str
    ) -> float:
        """Compute importance score for a key moment.

        Args:
            result: Counterfactual result
            category: Moment category

        Returns:
            Importance score
        """
        # Base importance from regret
        importance = result.regret

        # Category-based weighting
        category_weights = {
            "shot_opportunity": 1.5,
            "dangerous_turnover": 1.3,
            "turnover": 1.0,
            "defensive": 1.1,
            "transition": 0.8,
            "crossing": 0.9,
            "other": 0.5
        }

        importance *= category_weights.get(category, 1.0)

        # Time weighting (end of match more important)
        if result.state.timestamp > 5400:  # After 90 minutes
            importance *= 1.3
        elif result.state.timestamp > 2700:  # After 45 minutes
            importance *= 1.1

        return min(importance, 10.0)


def analyze_match(
    match: MatchData,
    counterfactual_engine: CounterfactualEngine,
    regret_threshold: float = 0.2
) -> MatchAnalysis:
    """Perform complete match analysis.

    Args:
        match: Match data
        counterfactual_engine: Counterfactual reasoning engine
        regret_threshold: Minimum regret for key moments

    Returns:
        Complete match analysis
    """
    detector = KeyMomentDetector(counterfactual_engine, regret_threshold)

    # Identify key moments
    key_moments = detector.identify_key_moments(match)

    # Compute statistics
    total_regret = sum(km.regret for km in key_moments)
    average_regret = total_regret / len(key_moments) if key_moments else 0.0
    num_critical = sum(1 for km in key_moments if km.regret > 0.5)

    # Player regrets
    player_regrets = {}
    for km in key_moments:
        player_id = km.actual_action.actor_id
        if player_id not in player_regrets:
            player_regrets[player_id] = []
        player_regrets[player_id].append(km.regret)

    player_regrets = {
        pid: np.mean(regrets) for pid, regrets in player_regrets.items()
    }

    # Category counts
    category_counts = {}
    for km in key_moments:
        category_counts[km.category] = category_counts.get(km.category, 0) + 1

    return MatchAnalysis(
        match_id=match.match_id,
        key_moments=key_moments,
        total_regret=total_regret,
        average_regret=average_regret,
        num_critical_decisions=num_critical,
        player_regrets=player_regrets,
        category_counts=category_counts
    )


def find_game_changing_moments(
    analysis: MatchAnalysis,
    score_impact_threshold: float = 0.8
) -> List[KeyMoment]:
    """Find moments that likely changed the game outcome.

    Args:
        analysis: Match analysis
        score_impact_threshold: Threshold for score impact

    Returns:
        List of game-changing moments
    """
    game_changing = []

    for km in analysis.key_moments:
        # High regret in critical situations
        if km.importance_score > 1.0 and km.regret > score_impact_threshold:
            game_changing.append(km)

        # Moments with high value improvement
        if km.value_improvement > 0.5:
            game_changing.append(km)

    return sorted(game_changing, key=lambda x: x.importance_score, reverse=True)
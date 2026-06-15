"""
Explanation generation for soccer decisions.

This module generates human-readable explanations for why certain
actions are recommended over others.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np

from ..data.schemas import GameState, Action, ActionType, Team, distance_to_goal
from ..counterfactual.engine import ActionEvaluation


class ExplanationGenerator:
    """Generate human-readable explanations for soccer decisions."""

    def __init__(self):
        self.action_descriptions = {
            'pass': "pass",
            'shoot': "shoot",
            'dribble': "dribble",
            'tackle': "tackle",
            'cross': "cross",
            'clearance': "clear",
            'interception': "intercept"
        }

    def generate_action_explanation(
        self,
        state: GameState,
        action: Action,
        evaluation: ActionEvaluation,
        alternative: Optional[ActionEvaluation] = None
    ) -> str:
        """Generate explanation for an action.

        Args:
            state: Current game state
            action: Action being explained
            evaluation: Action evaluation
            alternative: Alternative action evaluation (for comparison)

        Returns:
            Explanation string
        """
        parts = []

        # Action description
        action_desc = self._describe_action(state, action)
        parts.append(f"The {action_desc}")

        # Value and risk
        if evaluation.value > 0.7:
            parts.append("has high potential value.")
        elif evaluation.value > 0.4:
            parts.append("has moderate value.")
        else:
            parts.append("has low value.")

        if evaluation.risk > 0.5:
            parts.append("However, it carries significant risk.")
        elif evaluation.risk > 0.3:
            parts.append("It has moderate risk.")
        else:
            parts.append("The risk is relatively low.")

        # Future prospects
        if evaluation.future_value > 0.5:
            parts.append("This action could lead to good future opportunities.")

        # Comparison with alternative
        if alternative is not None:
            parts.append(self._compare_actions(evaluation, alternative))

        return " ".join(parts)

    def _describe_action(self, state: GameState, action: Action) -> str:
        """Describe an action.

        Args:
            state: Current state
            action: Action to describe

        Returns:
            Action description
        """
        action_type = action.action_type.value

        descriptions = []

        if action_type == 'shoot':
            dist = distance_to_goal(state.ball.position, state.possession)
            descriptions.append(f"shot from {dist:.1f}m out")

            if action.target_position:
                target_desc = self._describe_target(action.target_position)
                descriptions.append(f"aiming {target_desc}")

        elif action_type == 'pass':
            if action.target_position:
                dist = np.sqrt(
                    (action.target_position[0] - state.ball.position[0])**2 +
                    (action.target_position[1] - state.ball.position[1])**2
                )
                descriptions.append(f"{dist:.1f}m pass")

                if dist < 5:
                    descriptions.append("short")
                elif dist < 20:
                    descriptions.append("medium")
                else:
                    descriptions.append("long")

        elif action_type == 'cross':
            descriptions.append("cross into the box")

        elif action_type == 'tackle':
            descriptions.append("attempted tackle")

        elif action_type == 'dribble':
            descriptions.append("dribble")

        elif action_type == 'clearance':
            descriptions.append("clearance")

        return " ".join(descriptions)

    def _describe_target(self, position: Tuple[float, float]) -> str:
        """Describe a target position.

        Args:
            position: Target position

        Returns:
            Target description
        """
        x, y = position

        # Distance to goal
        goal_dist = np.sqrt((105 - x)**2 + (34 - y)**2)

        # Direction
        if x > 100:
            if y > 37:
                return "toward the top corner"
            elif y < 31:
                return "toward the bottom corner"
            else:
                return "toward the center of the goal"
        elif x > 80:
            return "into the penalty area"
        elif x > 60:
            return "into the final third"
        elif x > 40:
            return "toward the middle third"
        elif x > 20:
            return "in their own half"
        else:
            return "back toward defense"

    def _compare_actions(
        self,
        evaluation1: ActionEvaluation,
        evaluation2: ActionEvaluation
    ) -> str:
        """Compare two actions.

        Args:
            evaluation1: First action evaluation
            evaluation2: Second action evaluation

        Returns:
            Comparison description
        """
        value_diff = evaluation2.value - evaluation1.value
        risk_diff = evaluation1.risk - evaluation2.risk

        parts = []

        if abs(value_diff) > 0.2:
            if value_diff > 0:
                parts.append(f"The alternative is {value_diff:.1%} more valuable.")
            else:
                parts.append(f"This action is {-value_diff:.1%} more valuable.")

        if abs(risk_diff) > 0.2:
            if risk_diff > 0:
                parts.append(f"The alternative is also less risky.")
            else:
                parts.append(f"This action is less risky.")

        return " ".join(parts)

    def generate_improvement_suggestion(
        self,
        actual_action: Action,
        optimal_action: np.ndarray,
        regret: float,
        context: Dict
    ) -> str:
        """Generate suggestion for improvement.

        Args:
            actual_action: Action actually taken
            optimal_action: Optimal action
            regret: Regret score
            context: Additional context

        Returns:
            Improvement suggestion
        """
        if regret < 0.1:
            return "Good decision. Keep up the good work!"

        suggestions = []

        # Based on regret level
        if regret > 0.5:
            suggestions.append("This was a poor decision.")
        elif regret > 0.3:
            suggestions.append("This decision could have been better.")
        else:
            suggestions.append("This decision had room for improvement.")

        # Specific suggestions based on action type
        actual_type = actual_action.action_type.value

        if actual_type == 'shoot' and regret > 0.3:
            suggestions.append("Consider passing to a better-positioned teammate instead of forcing the shot.")

        elif actual_type == 'pass' and regret > 0.3:
            suggestions.append("A more progressive or safer pass option was available.")

        elif actual_type == 'dribble' and regret > 0.3:
            suggestions.append("Consider making a quick pass instead of dribbling into pressure.")

        # Context-aware suggestions
        if context.get('in_penalty_area', False):
            suggestions.append("In the penalty area, prioritize shots over passes.")
        elif context.get('under_pressure', False):
            suggestions.append("When under pressure, prioritize safety over progression.")
        elif context.get('transition', False):
            suggestions.append("During transitions, make quick decisions to exploit the advantage.")

        return " ".join(suggestions)

    def generate_situation_assessment(
        self,
        state: GameState,
        player_id: str
    ) -> str:
        """Generate assessment of current situation.

        Args:
            state: Current game state
            player_id: Player making the decision

        Returns:
            Situation assessment
        """
        parts = []

        # Ball position
        ball_x, ball_y = state.ball.position

        if ball_x < 30:
            parts.append("in the defensive third")
        elif ball_x < 60:
            parts.append("in the middle third")
        else:
            parts.append("in the attacking third")

        # Distance to goal
        dist_to_goal = distance_to_goal(state.ball.position, state.possession)

        if dist_to_goal < 15:
            parts.append("close to goal with a shooting opportunity")
        elif dist_to_goal < 30:
            parts.append("in a good attacking position")
        else:
            parts.append("building up play")

        # Team situation
        score_diff = state.score[0] - state.score[1]

        if state.possession == Team.HOME:
            if score_diff > 0:
                parts.append("with a lead")
            elif score_diff < 0:
                parts.append("trailing and need to attack")
            else:
                parts.append("in a balanced game")
        else:
            if score_diff < 0:
                parts.append("with a lead")
            elif score_diff > 0:
                parts.append("trailing and need to attack")
            else:
                parts.append("in a balanced game")

        # Time remaining
        time = state.timestamp
        if time > 5400:  # After 90 minutes
            parts.append("in stoppage time")
        elif time > 4800:
            parts.append("late in the match")
        elif time < 900:
            parts.append("early in the match")

        return " ".join(parts) + "."

    def generate_key_moment_explanation(
        self,
        state: GameState,
        actual_action: Action,
        optimal_action: np.ndarray,
        regret: float,
        category: str
    ) -> str:
        """Generate explanation for a key moment.

        Args:
            state: Game state
            actual_action: Action actually taken
            optimal_action: Optimal action
            regret: Regret score
            category: Moment category

        Returns:
            Key moment explanation
        """
        assessment = self.generate_situation_assessment(state, "")

        parts = [assessment]

        # Category-specific explanation
        if category == "shot_opportunity":
            if regret > 0.3:
                parts.append("Instead of shooting, passing to an open teammate would have created a better opportunity.")
            else:
                parts.append("The shooting decision was correct given the situation.")

        elif category == "dangerous_turnover":
            parts.append("This turnover in a dangerous area led to a high-risk situation.")
            parts.append("A safer pass or clearance would have been preferable.")

        elif category == "turnover":
            parts.append("Possession was lost unnecessarily.")
            parts.append("Better decision-making in possession is needed.")

        elif category == "defensive":
            parts.append("In this defensive situation, a clearer decision was needed.")

        elif category == "transition":
            parts.append("During this transition phase, a faster decision could have exploited the advantage.")

        # Overall impact
        if regret > 0.5:
            parts.append("This was a game-changing mistake.")
        elif regret > 0.3:
            parts.append("This decision negatively affected the team's prospects.")

        return " ".join(parts)


def generate_explanation(
    state: GameState,
    action: Action,
    evaluation: ActionEvaluation,
    alternative: Optional[ActionEvaluation] = None
) -> str:
    """Generate explanation for an action.

    Args:
        state: Game state
        action: Action taken
        evaluation: Action evaluation
        alternative: Alternative action evaluation

    Returns:
        Explanation string
    """
    generator = ExplanationGenerator()
    return generator.generate_action_explanation(state, action, evaluation, alternative)
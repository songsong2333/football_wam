"""
Metrics for soccer analysis.

This module implements various soccer-specific metrics including xG, xT,
regret, and other advanced metrics.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
import torch

from ..data.schemas import GameState, Action, Team, FIELD_WIDTH, FIELD_HEIGHT, distance_to_goal


def calculate_xg(
    shot_position: Tuple[float, float],
    shot_power: float,
    num_defenders_nearby: int = 0,
    is_header: bool = False,
    angle_to_goal: Optional[float] = None
) -> float:
    """Calculate expected goals (xG) for a shot.

    Args:
        shot_position: Shot position (x, y)
        shot_power: Shot power [0, 100]
        num_defenders_nearby: Number of defenders nearby
        is_header: Whether shot is a header
        angle_to_goal: Angle to goal center (optional)

    Returns:
        Expected goals value
    """
    x, y = shot_position

    # Distance to goal
    dist = np.sqrt((FIELD_WIDTH - x)**2 + (FIELD_HEIGHT/2 - y)**2)

    # Angle to goal (simplified)
    if angle_to_goal is None:
        # Calculate angle between posts from position
        goal_top = (FIELD_WIDTH, FIELD_HEIGHT/2 - 3.66)
        goal_bottom = (FIELD_WIDTH, FIELD_HEIGHT/2 + 3.66)
        angle = np.abs(np.arctan2(goal_top[1] - y, goal_top[0] - x) -
                      np.arctan2(goal_bottom[1] - y, goal_bottom[0] - x))
    else:
        angle = angle_to_goal

    # Base xG from distance (exponential decay)
    base_xg = 0.4 * np.exp(-dist / 25)

    # Angle factor
    angle_factor = min(angle / (2 * np.arctan(3.66 / dist)), 1.0)
    base_xg *= angle_factor

    # Power factor
    power_factor = shot_power / 100
    base_xg *= (0.5 + 0.5 * power_factor)

    # Defensive pressure
    pressure_factor = 1.0 - (num_defenders_nearby * 0.15)
    pressure_factor = max(pressure_factor, 0.1)
    base_xg *= pressure_factor

    # Header penalty
    if is_header:
        base_xg *= 0.7

    return float(np.clip(base_xg, 0.0, 1.0))


def calculate_xt(
    position: Tuple[float, float],
    destination: Tuple[float, float],
    is_progressive: bool = True
) -> float:
    """Calculate expected threat (xT) value of a position/action.

    Args:
        position: Current position
        destination: Destination position
        is_progressive: Whether action is progressive (towards goal)

    Returns:
        xT value
    """
    # Simple xT model based on position
    x, y = position

    # Base value based on field position (x-axis)
    # Closer to opponent goal = higher xT
    base_xt = x / FIELD_WIDTH

    # Add value based on distance to center
    y_dist_from_center = abs(y - FIELD_HEIGHT/2) / (FIELD_HEIGHT/2)
    base_xt *= (1 - 0.3 * y_dist_from_center)

    # Progression bonus
    if is_progressive and destination:
        dx = destination[0] - position[0]
        if dx > 0:
            base_xt += dx / FIELD_WIDTH * 0.3

    return float(np.clip(base_xt, 0.0, 1.0))


def calculate_regret(
    actual_value: float,
    optimal_value: float,
    actual_risk: float,
    optimal_risk: float,
    value_weight: float = 1.0,
    risk_weight: float = 0.5
) -> float:
    """Calculate regret for a decision.

    Args:
        actual_value: Value of actual action
        optimal_value: Value of optimal action
        actual_risk: Risk of actual action
        optimal_risk: Risk of optimal action
        value_weight: Weight for value difference
        risk_weight: Weight for risk difference

    Returns:
        Regret score
    """
    # Value regret
    value_regret = optimal_value - actual_value

    # Risk difference (negative if actual action had lower risk)
    risk_regret = actual_risk - optimal_risk

    # Total regret
    total_regret = value_weight * value_regret + risk_weight * risk_regret

    return float(max(total_regret, 0.0))


def calculate_action_value(
    state: GameState,
    action: Action,
    next_state: Optional[GameState] = None
) -> float:
    """Calculate value of an action.

    Args:
        state: Current state
        action: Action taken
        next_state: Resulting state (optional)

    Returns:
        Action value
    """
    value = 0.0

    # Progress toward goal
    ball_progress = next_state.ball.position[0] - state.ball.position[0] if next_state else 0
    value += ball_progress / FIELD_WIDTH

    # Shot value
    if action.action_type.value == 'shoot':
        if action.target_position:
            xg = calculate_xg(action.target_position, action.power)
            value += xg * 2.0

    # Pass value (progression)
    if action.action_type.value == 'pass':
        if action.target_position:
            dx = action.target_position[0] - state.ball.position[0]
            if dx > 0:
                value += dx / FIELD_WIDTH

    # Success/failure
    if not action.successful:
        value -= 0.5

    return float(np.clip(value, -1.0, 2.0))


def calculate_action_risk(
    state: GameState,
    action: Action,
    next_state: Optional[GameState] = None
) -> float:
    """Calculate risk of an action.

    Args:
        state: Current state
        action: Action taken
        next_state: Resulting state (optional)

    Returns:
        Risk score [0, 1]
    """
    risk = 0.0

    # Distance-based risk (longer actions = higher risk)
    if action.target_position:
        distance = np.sqrt(
            (action.target_position[0] - state.ball.position[0])**2 +
            (action.target_position[1] - state.ball.position[1])**2
        )
        risk += distance / 50

    # Backward action risk
    if action.target_position and action.target_position[0] < state.ball.position[0]:
        risk += 0.2

    # Action type risk
    risky_actions = ['tackle', 'cross']
    if action.action_type.value in risky_actions:
        risk += 0.3

    # Pressure risk (simplified - assume higher pressure near own goal)
    if state.ball.position[0] < 30:
        risk += 0.2

    return float(np.clip(risk, 0.0, 1.0))


def calculate_pass_success_probability(
    start_pos: Tuple[float, float],
    end_pos: Tuple[float, float],
    distance: Optional[float] = None,
    pressure: float = 0.5
) -> float:
    """Calculate pass success probability.

    Args:
        start_pos: Starting position
        end_pos: Ending position
        distance: Pass distance (optional, calculated if not provided)
        pressure: Pressure level [0, 1]

    Returns:
        Success probability
    """
    if distance is None:
        distance = np.sqrt(
            (end_pos[0] - start_pos[0])**2 +
            (end_pos[1] - start_pos[1])**2
        )

    # Base success from distance
    base_success = 1.0 - (distance / 50)

    # Pressure reduces success
    base_success *= (1 - 0.3 * pressure)

    return float(np.clip(base_success, 0.0, 1.0))


def calculate_defensive_pressure(
    player_positions: List[Tuple[float, float]],
    ball_position: Tuple[float, float],
    radius: float = 5.0
) -> float:
    """Calculate defensive pressure at ball position.

    Args:
        player_positions: Positions of defending players
        ball_position: Ball position
        radius: Radius to consider

    Returns:
        Pressure score [0, 1]
    """
    pressure = 0.0

    for pos in player_positions:
        dist = np.sqrt(
            (pos[0] - ball_position[0])**2 +
            (pos[1] - ball_position[1])**2
        )

        if dist < radius:
            # Closer players contribute more pressure
            pressure += (radius - dist) / radius

    return float(np.clip(pressure, 0.0, 1.0))


def calculate_space_creation(
    team_positions: List[Tuple[float, float]],
    ball_position: Tuple[float, float]
) -> float:
    """Calculate space created by player positioning.

    Args:
        team_positions: Positions of teammates
        ball_position: Ball position

    Returns:
        Space creation score
    """
    if len(team_positions) == 0:
        return 0.0

    # Calculate average distance to ball
    distances = [
        np.sqrt((pos[0] - ball_position[0])**2 + (pos[1] - ball_position[1])**2)
        for pos in team_positions
    ]

    avg_distance = np.mean(distances)
    std_distance = np.std(distances)

    # High average distance + high spread = good space creation
    space_score = (avg_distance / 30) * (std_distance / 15)

    return float(np.clip(space_score, 0.0, 1.0))


def calculate_line_breaking(
    start_pos: Tuple[float, float],
    end_pos: Tuple[float, float],
    opponent_positions: List[Tuple[float, float]],
    line_x: float = 52.5
) -> bool:
    """Check if a pass breaks the defensive line.

    Args:
        start_pos: Pass start position
        end_pos: Pass end position
        opponent_positions: Positions of defenders
        line_x: X-coordinate of defensive line

    Returns:
        Whether pass breaks the line
    """
    # Check if pass starts before line and ends after line
    starts_behind = start_pos[0] < line_x
    ends_ahead = end_pos[0] >= line_x

    if not (starts_behind and ends_ahead):
        return False

    # Check if passes between defenders
    # Sort defenders by y-position
    defenders_y = sorted([pos[1] for pos in opponent_positions])

    # Find gap (simplified)
    pass_y = end_pos[1]

    for i in range(len(defenders_y) - 1):
        if defenders_y[i] < pass_y < defenders_y[i + 1]:
            # Found a gap
            return True

    return False


def calculate_through_ball_rating(
    start_pos: Tuple[float, float],
    end_pos: Tuple[float, float],
    receiver_position: Tuple[float, float],
    opponent_positions: List[Tuple[float, float]]
) -> float:
    """Calculate rating of a through ball.

    Args:
        start_pos: Pass start position
        end_pos: Pass end position
        receiver_position: Position of receiving player
        opponent_positions: Positions of defenders

    Returns:
        Through ball rating [0, 1]
    """
    rating = 0.0

    # Progression
    dx = end_pos[0] - start_pos[0]
    rating += min(dx / 40, 1.0) * 0.4

    # Distance behind last defender
    defender_xs = [pos[0] for pos in opponent_positions]
    last_defender_x = max(defender_xs) if defender_xs else 50.0

    if end_pos[0] > last_defender_x:
        rating += 0.3

    # Receiver in good position
    if receiver_position[0] > 75:
        rating += 0.2

    # Angle to goal
    dx_to_goal = 105 - end_pos[0]
    dy_to_goal = abs(34 - end_pos[1])
    angle_rating = 1.0 - (dy_to_goal / (dx_to_goal + 1))
    rating += angle_rating * 0.1

    return float(np.clip(rating, 0.0, 1.0))


class AdvancedMetrics:
    """Container for advanced soccer metrics."""

    @staticmethod
    def calculate_all(
        state: GameState,
        action: Action,
        next_state: Optional[GameState] = None
    ) -> Dict[str, float]:
        """Calculate all available metrics for an action.

        Args:
            state: Current state
            action: Action taken
            next_state: Resulting state

        Returns:
            Dictionary of all metrics
        """
        metrics = {}

        metrics['action_value'] = calculate_action_value(state, action, next_state)
        metrics['action_risk'] = calculate_action_risk(state, action, next_state)
        metrics['xt'] = calculate_xt(state.ball.position, action.target_position or state.ball.position)

        if action.action_type.value == 'shoot' and action.target_position:
            metrics['xg'] = calculate_xg(action.target_position, action.power)

        if action.action_type.value == 'pass' and action.target_position:
            metrics['pass_success_prob'] = calculate_pass_success_probability(
                state.ball.position, action.target_position
            )

        # Get opponent positions for pressure calculation
        opponent_team = Team.AWAY if state.possession == Team.HOME else Team.HOME
        opponent_positions = [p.position for p in state.opponents("home_player_0")]
        metrics['pressure'] = calculate_defensive_pressure(opponent_positions, state.ball.position)

        return metrics
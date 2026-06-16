"""
Action comparison visualization.

This module provides visual comparisons between actual and optimal actions.
"""

from typing import List, Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure

from ..data.schemas import GameState, Action, Team, FIELD_WIDTH, FIELD_HEIGHT
from .minimap import draw_field, draw_minimap


def draw_action_comparison(
    state: GameState,
    actual_action: Action,
    optimal_action_array: np.ndarray,
    title: str = "Action Comparison"
) -> Figure:
    """Draw comparison between actual and optimal actions.

    Args:
        state: Current game state
        actual_action: Actual action taken
        optimal_action_array: Optimal action (as array)
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    # Draw field on both axes
    for ax in axes:
        draw_field(ax)
        ax.set_facecolor('#2d5a27')

    # Draw actual state on both
    for player in state.active_players:
        color = 'red' if player.team == Team.HOME else 'blue'
        edgecolor = 'darkred' if player.team == Team.HOME else 'darkblue'
        for ax in axes:
            ax.scatter(player.position[0], player.position[1], s=80, c=color,
                      edgecolors=edgecolor, linewidth=1)
            ax.annotate(str(player.jersey_number), player.position, ha='center', va='center',
                       color='white', fontsize=6, fontweight='bold')

    # Draw ball on both
    ball_pos = state.ball.position
    for ax in axes:
        ax.scatter(ball_pos[0], ball_pos[1], s=150, c='yellow', edgecolors='black', linewidth=2, zorder=10)

    # Parse optimal action
    # Format: [type, target_x, target_y, power, angle]
    optimal_target = (
        optimal_action_array[1] * FIELD_WIDTH,
        optimal_action_array[2] * FIELD_HEIGHT
    )

    # Draw actual action on left
    if actual_action.target_position:
        axes[0].annotate('', xy=actual_action.target_position, xytext=ball_pos,
                        arrowprops=dict(arrowstyle='->', color='white', lw=2, alpha=0.8))
        axes[0].scatter(actual_action.target_position[0], actual_action.target_position[1],
                       s=100, c='red', marker='x', linewidth=3)

    axes[0].set_title(f"Actual: {actual_action.action_type.value.upper()}", color='white', fontsize=12)

    # Draw optimal action on right
    axes[1].annotate('', xy=optimal_target, xytext=ball_pos,
                    arrowprops=dict(arrowstyle='->', color='lime', lw=2, alpha=0.8))
    axes[1].scatter(optimal_target[0], optimal_target[1],
                   s=100, c='lime', marker='*', linewidth=3)

    axes[1].set_title("Optimal Action", color='white', fontsize=12)

    # Style
    for ax in axes:
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.tick_params(colors='white')
        ax.set_xlim(0, FIELD_WIDTH)
        ax.set_ylim(0, FIELD_HEIGHT)

    fig.suptitle(title, color='white', fontsize=14, fontweight='bold')
    fig.patch.set_facecolor('#1a1a1a')

    return fig


def draw_action_values(
    action_evaluations: List[Dict],
    title: str = "Action Value Comparison"
) -> Figure:
    """Draw bar chart comparing action values.

    Args:
        action_evaluations: List of action evaluations
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    actions = [e['name'] for e in action_evaluations]
    values = [e['value'] for e in action_evaluations]
    risks = [e['risk'] for e in action_evaluations]

    # Set up bar positions
    x = np.arange(len(actions))
    width = 0.35

    # Draw bars
    bars1 = ax.bar(x - width/2, values, width, label='Value', color='green', alpha=0.7)
    bars2 = ax.bar(x + width/2, risks, width, label='Risk', color='red', alpha=0.7)

    # Highlight optimal action
    optimal_idx = np.argmax([v - r for v, r in zip(values, risks)])
    bars1[optimal_idx].set_color('lime')
    bars1[optimal_idx].set_alpha(1.0)

    ax.set_ylabel('Score', color='white')
    ax.set_title(title, color='white', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(actions, rotation=45, ha='right')
    ax.legend(facecolor='black', labelcolor='white')

    # Style
    ax.tick_params(colors='white')
    ax.set_facecolor('#2a2a2a')
    fig.patch.set_facecolor('#1a1a1a')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')

    return fig


def draw_regret_timeline(
    regrets: List[Tuple[float, float, str]],
    title: str = "Decision Regret Over Time"
) -> Figure:
    """Draw timeline of decision regret.

    Args:
        regrets: List of (timestamp, regret, action_type) tuples
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 5))

    timestamps = [r[0] / 60 for r in regrets]  # Convert to minutes
    regret_values = [r[1] for r in regrets]
    action_types = [r[2] for r in regrets]

    # Color by action type
    colors = {
        'pass': 'blue',
        'shoot': 'red',
        'dribble': 'green',
        'tackle': 'orange',
        'cross': 'purple',
        'clearance': 'yellow'
    }

    # Scatter plot
    for i, (x, y, action_type) in enumerate(zip(timestamps, regret_values, action_types)):
        color = colors.get(action_type, 'gray')
        ax.scatter(x, y, c=color, s=100, alpha=0.7, edgecolors='white', linewidth=1)

        # Add action type label for high regret
        if y > 0.3:
            ax.annotate(action_type, (x, y), textcoords="offset points", xytext=(0, 10),
                       ha='center', color='white', fontsize=8)

    # Add reference line
    ax.axhline(y=0.3, color='yellow', linestyle='--', alpha=0.5, label='High Regret Threshold')

    ax.set_xlabel('Time (minutes)', color='white')
    ax.set_ylabel('Regret', color='white')
    ax.set_title(title, color='white', fontweight='bold')
    ax.legend(facecolor='black', labelcolor='white')

    # Style
    ax.tick_params(colors='white')
    ax.set_facecolor('#2a2a2a')
    fig.patch.set_facecolor('#1a1a1a')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')

    # Set y-axis limits
    ax.set_ylim(0, max(regret_values) * 1.1 + 0.1)

    return fig


def draw_trajectory_comparison(
    actual_trajectory: List[tuple],
    predicted_trajectory: List[tuple],
    title: str = "Trajectory Comparison"
) -> Figure:
    """Draw comparison of actual and predicted ball trajectories.

    Args:
        actual_trajectory: List of (x, y) tuples for actual trajectory
        predicted_trajectory: List of (x, y) tuples for predicted trajectory
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))

    draw_field(ax)
    ax.set_facecolor('#2d5a27')

    # Draw actual trajectory
    if actual_trajectory:
        actual_x = [p[0] for p in actual_trajectory]
        actual_y = [p[1] for p in actual_trajectory]
        ax.plot(actual_x, actual_y, color='white', linewidth=2, label='Actual', alpha=0.8)
        ax.scatter(actual_x[0], actual_y[0], s=100, c='white', marker='o', zorder=10)
        ax.scatter(actual_x[-1], actual_y[-1], s=100, c='red', marker='x', linewidth=3, zorder=10)

    # Draw predicted trajectory
    if predicted_trajectory:
        pred_x = [p[0] for p in predicted_trajectory]
        pred_y = [p[1] for p in predicted_trajectory]
        ax.plot(pred_x, pred_y, color='cyan', linewidth=2, linestyle='--', label='Predicted', alpha=0.8)
        ax.scatter(pred_x[0], pred_y[0], s=100, c='cyan', marker='o', zorder=10)
        ax.scatter(pred_x[-1], pred_y[-1], s=100, c='lime', marker='*', linewidth=3, zorder=10)

    ax.legend(facecolor='black', labelcolor='white', loc='upper right')
    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.tick_params(colors='white')
    fig.patch.set_facecolor('#1a1a1a')

    return fig


def draw_risk_value_scatter(
    action_evaluations: List[Dict],
    title: str = "Risk vs Value Trade-off"
) -> Figure:
    """Draw scatter plot of risk vs value for actions.

    Args:
        action_evaluations: List of action evaluations
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    values = [e['value'] for e in action_evaluations]
    risks = [e['risk'] for e in action_evaluations]
    names = [e['name'] for e in action_evaluations]

    # Draw points
    scatter = ax.scatter(risks, values, s=200, alpha=0.7, c=values, cmap='RdYlGn')

    # Add labels
    for i, (name, x, y) in enumerate(zip(names, risks, values)):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(0, 5),
                   ha='center', color='white', fontsize=9)

    # Add quadrants labels
    ax.text(0.15, 0.85, "High Value\nLow Risk\n(Sweet Spot)",
           ha='center', va='center', color='white', fontsize=10,
           bbox=dict(facecolor='green', alpha=0.3))
    ax.text(0.85, 0.15, "Low Value\nHigh Risk\n(Avoid)",
           ha='center', va='center', color='white', fontsize=10,
           bbox=dict(facecolor='red', alpha=0.3))

    ax.set_xlabel('Risk', color='white')
    ax.set_ylabel('Value', color='white')
    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.tick_params(colors='white')
    ax.set_facecolor('#2a2a2a')
    fig.patch.set_facecolor('#1a1a1a')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')

    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.ax.yaxis.set_tick_params(color='white')
    cbar.ax.yaxis.label.set_color('white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    return fig
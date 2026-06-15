"""
Minimap visualization for soccer matches.

This module provides visualization of player positions, ball trajectory,
and match states on a field minimap.
"""

from typing import List, Optional, Tuple, Dict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.figure import Figure

from ..data.schemas import GameState, PlayerState, Team, FIELD_WIDTH, FIELD_HEIGHT, GOAL_WIDTH


def draw_field(ax: plt.Axes, field_width: float = FIELD_WIDTH, field_height: float = FIELD_HEIGHT):
    """Draw a soccer field.

    Args:
        ax: Matplotlib axis
        field_width: Field width in meters
        field_height: Field height in meters
    """
    ax.set_xlim(0, field_width)
    ax.set_ylim(0, field_height)
    ax.set_aspect('equal')

    # Field outline
    ax.add_patch(patches.Rectangle((0, 0), field_width, field_height,
                                   edgecolor='white', facecolor='green', linewidth=2))

    # Center line
    ax.axvline(field_width/2, color='white', linewidth=2)

    # Center circle
    center_circle = patches.Circle((field_width/2, field_height/2), 9.15,
                                   edgecolor='white', facecolor='none', linewidth=2)
    ax.add_patch(center_circle)

    # Center spot
    ax.add_patch(patches.Circle((field_width/2, field_height/2), 0.5,
                                facecolor='white'))

    # Penalty areas
    penalty_width = 40.3
    penalty_height = 16.5

    # Left penalty area
    ax.add_patch(patches.Rectangle((0, (field_height - penalty_width)/2),
                                   penalty_height, penalty_width,
                                   edgecolor='white', facecolor='none', linewidth=2))
    # Left penalty arc
    penalty_arc = patches.Arc((11, field_height/2), 9.15, 9.15,
                              theta1=130, theta2=230,
                              edgecolor='white', facecolor='none', linewidth=2)
    ax.add_patch(penalty_arc)

    # Right penalty area
    ax.add_patch(patches.Rectangle((field_width - penalty_height, (field_height - penalty_width)/2),
                                   penalty_height, penalty_width,
                                   edgecolor='white', facecolor='none', linewidth=2))
    # Right penalty arc
    penalty_arc = patches.Arc((field_width - 11, field_height/2), 9.15, 9.15,
                              theta1=-50, theta2=50,
                              edgecolor='white', facecolor='none', linewidth=2)
    ax.add_patch(penalty_arc)

    # Goals
    goal_depth = 2
    goal_height = 7.32

    # Left goal
    ax.add_patch(patches.Rectangle((-goal_depth, (field_height - goal_height)/2),
                                   goal_depth, goal_height,
                                   edgecolor='white', facecolor='gray', linewidth=2))
    # Right goal
    ax.add_patch(patches.Rectangle((field_width, (field_height - goal_height)/2),
                                   goal_depth, goal_height,
                                   edgecolor='white', facecolor='gray', linewidth=2))

    # Goal areas
    goal_area_width = 18.32
    goal_area_height = 5.5

    ax.add_patch(patches.Rectangle((0, (field_height - goal_area_width)/2),
                                   goal_area_height, goal_area_width,
                                   edgecolor='white', facecolor='none', linewidth=2))
    ax.add_patch(patches.Rectangle((field_width - goal_area_height, (field_height - goal_area_width)/2),
                                   goal_area_height, goal_area_width,
                                   edgecolor='white', facecolor='none', linewidth=2))

    # Corner arcs
    corner_radius = 1
    for corner_x, corner_y, theta1, theta2 in [
        (0, 0, 0, 90),
        (0, field_height, 270, 360),
        (field_width, 0, 90, 180),
        (field_width, field_height, 180, 270)
    ]:
        ax.add_patch(patches.Arc((corner_x, corner_y), corner_radius, corner_radius,
                                theta1=theta1, theta2=theta2,
                                edgecolor='white', facecolor='none', linewidth=2))


def draw_minimap(
    state: GameState,
    ax: Optional[plt.Axes] = None,
    show_field: bool = True,
    show_player_numbers: bool = True,
    highlight_player_id: Optional[str] = None,
    title: str = "Match State"
) -> Figure:
    """Draw a minimap of the current game state.

    Args:
        state: Game state to visualize
        ax: Optional axis to draw on
        show_field: Whether to draw field markings
        show_player_numbers: Whether to show jersey numbers
        highlight_player_id: Player to highlight
        title: Plot title

    Returns:
        Matplotlib figure
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6.5))
    else:
        fig = ax.figure

    # Draw field
    if show_field:
        draw_field(ax)
        ax.set_facecolor('#2d5a27')
    else:
        ax.set_xlim(0, FIELD_WIDTH)
        ax.set_ylim(0, FIELD_HEIGHT)
        ax.set_aspect('equal')

    # Draw players
    for player in state.active_players:
        x, y = player.position

        # Color based on team
        if player.team == Team.HOME:
            color = 'red'
            edgecolor = 'darkred'
        else:
            color = 'blue'
            edgecolor = 'darkblue'

        # Highlight selected player
        if player.player_id == highlight_player_id:
            ax.add_patch(patches.Circle((x, y), 2, edgecolor='yellow', facecolor='none', linewidth=3))

        # Draw player
        marker = 'o' if player.player_id != highlight_player_id else 'D'
        size = 150 if player.player_id == highlight_player_id else 100
        ax.scatter(x, y, s=size, c=color, edgecolors=edgecolor, marker=marker, linewidth=1)

        # Draw jersey number
        if show_player_numbers:
            ax.annotate(str(player.jersey_number), (x, y), ha='center', va='center',
                       color='white', fontsize=8, fontweight='bold')

    # Draw ball
    ball_x, ball_y = state.ball.position
    ax.scatter(ball_x, ball_y, s=200, c='yellow', edgecolors='black', marker='o', linewidth=2, zorder=10)

    # Indicate possession
    possession_text = f"Possession: {state.possession.value.title()}"
    if state.possession == Team.HOME:
        possession_color = 'red'
    else:
        possession_color = 'blue'

    ax.text(2, 2, possession_text, color=possession_color, fontsize=12,
           bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

    # Score
    score_text = f"Score: {state.home_team} {state.score[0]} - {state.score[1]} {state.away_team}"
    ax.text(FIELD_WIDTH - 2, 2, score_text, color='white', fontsize=12,
           bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'), ha='right')

    ax.set_title(title, color='white')
    ax.tick_params(colors='white')

    # Remove axis labels
    ax.set_xlabel('')
    ax.set_ylabel('')

    fig.patch.set_facecolor('#1a1a1a')

    return fig


def draw_trajectory(
    ax: plt.Axes,
    trajectory: List[GameState],
    show_field: bool = True,
    show_players: bool = False,
    color: str = 'yellow',
    linewidth: int = 2
) -> Figure:
    """Draw ball trajectory over time.

    Args:
        ax: Matplotlib axis
        trajectory: List of game states
        show_field: Whether to show field markings
        show_players: Whether to show players
        color: Trajectory color
        linewidth: Line width

    Returns:
        Matplotlib figure
    """
    fig = ax.figure

    if show_field:
        draw_field(ax)

    # Extract ball positions
    ball_positions = [(s.ball.position[0], s.ball.position[1]) for s in trajectory]
    ball_x = [p[0] for p in ball_positions]
    ball_y = [p[1] for p in ball_positions]

    # Draw trajectory
    ax.plot(ball_x, ball_y, color=color, linewidth=linewidth, alpha=0.8)

    # Draw markers at intervals
    interval = max(1, len(trajectory) // 20)
    for i, (x, y) in enumerate(ball_positions[::interval]):
        ax.scatter(x, y, s=50, c=color, marker='o', alpha=0.6)

    # Show final position
    ax.scatter(ball_x[-1], ball_y[-1], s=200, c='red', marker='x', linewidth=3)

    # Show players if requested
    if show_players and trajectory:
        state = trajectory[-1]
        for player in state.active_players:
            if player.team == Team.HOME:
                color = 'red'
            else:
                color = 'blue'
            ax.scatter(player.position[0], player.position[1], s=30, c=color, marker='o', alpha=0.5)

    ax.set_facecolor('#2d5a27')
    fig.patch.set_facecolor('#1a1a1a')
    ax.tick_params(colors='white')

    return fig


def draw_action_arrows(
    ax: plt.Axes,
    state: GameState,
    action,
    show_field: bool = True,
    arrow_color: str = 'cyan'
) -> Figure:
    """Draw action as an arrow on the field.

    Args:
        ax: Matplotlib axis
        state: Current game state
        action: Action to visualize
        show_field: Whether to show field markings
        arrow_color: Arrow color

    Returns:
        Matplotlib figure
    """
    fig = ax.figure

    if show_field:
        draw_field(ax)

    # Draw current state
    draw_minimap(state, ax=ax, show_field=False, show_player_numbers=False, title="")

    # Draw action arrow
    start_pos = state.ball.position
    end_pos = action.target_position if action.target_position else state.ball.position

    # Calculate arrow properties based on action type
    if action.action_type.value == 'shoot':
        arrow_color = 'red'
        arrow_width = 3
    elif action.action_type.value == 'pass':
        arrow_color = 'cyan'
        arrow_width = 2
    elif action.action_type.value == 'cross':
        arrow_color = 'orange'
        arrow_width = 2
    elif action.action_type.value == 'dribble':
        arrow_color = 'green'
        arrow_width = 1
    else:
        arrow_width = 1.5

    # Draw arrow
    ax.annotate('', xy=end_pos, xytext=start_pos,
               arrowprops=dict(arrowstyle='->', color=arrow_color, lw=arrow_width))

    # Draw action type label
    ax.text((start_pos[0] + end_pos[0])/2, (start_pos[1] + end_pos[1])/2 + 2,
           action.action_type.value.upper(), ha='center', color='white',
           fontweight='bold', fontsize=10,
           bbox=dict(facecolor='black', alpha=0.5, edgecolor='none'))

    fig.patch.set_facecolor('#1a1a1a')

    return fig


def draw_comparison_minimap(
    state1: GameState,
    state2: GameState,
    title1: str = "Actual",
    title2: str = "Predicted"
) -> Figure:
    """Draw side-by-side comparison of two states.

    Args:
        state1: First state
        state2: Second state
        title1: Title for first state
        title2: Title for second state

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(20, 6.5))

    draw_minimap(state1, ax=axes[0], show_field=True, title=title1)
    draw_minimap(state2, ax=axes[1], show_field=True, title=title2)

    return fig


def save_minimap(fig: Figure, output_path: str, dpi: int = 150):
    """Save minimap to file.

    Args:
        fig: Matplotlib figure
        output_path: Output file path
        dpi: DPI for output
    """
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='#1a1a1a')
    plt.close(fig)
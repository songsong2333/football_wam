"""
Decision quality heatmap visualization.

This module provides heatmaps showing decision quality across the field.
"""

from typing import List, Dict, Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from ..data.schemas import GameState, Team, FIELD_WIDTH, FIELD_HEIGHT
from .minimap import draw_field


def draw_decision_heatmap(
    state_evaluations: List[Dict],
    title: str = "Decision Quality Heatmap",
    cmap: str = 'RdYlGn'
) -> Figure:
    """Draw heatmap of decision quality across the field.

    Args:
        state_evaluations: List of (position, quality) evaluations
        title: Plot title
        cmap: Colormap name

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw field
    draw_field(ax)

    # Create grid for heatmap
    grid_size = 5  # meters
    x_bins = np.arange(0, FIELD_WIDTH + grid_size, grid_size)
    y_bins = np.arange(0, FIELD_HEIGHT + grid_size, grid_size)

    # Create heatmap data
    heatmap_data = np.zeros((len(y_bins) - 1, len(x_bins) - 1))
    counts = np.zeros_like(heatmap_data)

    # Bin the data
    for eval in state_evaluations:
        pos = eval['position']
        quality = eval['quality']

        x_idx = np.digitize(pos[0], x_bins) - 1
        y_idx = np.digitize(pos[1], y_bins) - 1

        if 0 <= x_idx < len(x_bins) - 1 and 0 <= y_idx < len(y_bins) - 1:
            heatmap_data[y_idx, x_idx] += quality
            counts[y_idx, x_idx] += 1

    # Average the data
    mask = counts > 0
    heatmap_data[mask] /= counts[mask]

    # Mask cells with no data
    heatmap_data[~mask] = np.nan

    # Create extent for imshow
    extent = [0, FIELD_WIDTH, 0, FIELD_HEIGHT]

    # Draw heatmap
    im = ax.imshow(heatmap_data, extent=extent, origin='lower', cmap=cmap,
                   alpha=0.7, vmin=0, vmax=1, interpolation='bilinear')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Decision Quality', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.set_facecolor('#2a5a27')
    fig.patch.set_facecolor('#1a1a1a')
    ax.tick_params(colors='white')

    return fig


def draw_regret_heatmap(
    regret_evaluations: List[Dict],
    title: str = "Decision Regret Heatmap",
    cmap: str = 'RdYlBu_r'
) -> Figure:
    """Draw heatmap of decision regret across the field.

    Args:
        regret_evaluations: List of (position, regret) evaluations
        title: Plot title
        cmap: Colormap name (red = high regret, blue = low regret)

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw field
    draw_field(ax)

    # Create grid for heatmap
    grid_size = 5  # meters
    x_bins = np.arange(0, FIELD_WIDTH + grid_size, grid_size)
    y_bins = np.arange(0, FIELD_HEIGHT + grid_size, grid_size)

    # Create heatmap data
    heatmap_data = np.zeros((len(y_bins) - 1, len(x_bins) - 1))
    counts = np.zeros_like(heatmap_data)

    # Bin the data
    for eval in regret_evaluations:
        pos = eval['position']
        regret = eval['regret']

        x_idx = np.digitize(pos[0], x_bins) - 1
        y_idx = np.digitize(pos[1], y_bins) - 1

        if 0 <= x_idx < len(x_bins) - 1 and 0 <= y_idx < len(y_bins) - 1:
            heatmap_data[y_idx, x_idx] += regret
            counts[y_idx, x_idx] += 1

    # Average the data
    mask = counts > 0
    heatmap_data[mask] /= counts[mask]

    # Mask cells with no data
    heatmap_data[~mask] = np.nan

    # Create extent for imshow
    extent = [0, FIELD_WIDTH, 0, FIELD_HEIGHT]

    # Draw heatmap (higher regret = red)
    im = ax.imshow(heatmap_data, extent=extent, origin='lower', cmap=cmap,
                   alpha=0.7, vmin=0, vmax=1, interpolation='bilinear')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Regret', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.set_facecolor('#2a5a27')
    fig.patch.set_facecolor('#1a1a1a')
    ax.tick_params(colors='white')

    return fig


def draw_pass_success_heatmap(
    pass_data: List[Dict],
    title: str = "Pass Success Rate Heatmap"
) -> Figure:
    """Draw heatmap of pass success rates.

    Args:
        pass_data: List of pass records with start_pos, end_pos, success
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw field
    draw_field(ax)

    # Create grid for heatmap
    grid_size = 5  # meters
    x_bins = np.arange(0, FIELD_WIDTH + grid_size, grid_size)
    y_bins = np.arange(0, FIELD_HEIGHT + grid_size, grid_size)

    # Create heatmap data
    success_data = np.zeros((len(y_bins) - 1, len(x_bins) - 1))
    total_data = np.zeros_like(success_data)

    # Bin the data
    for pass_rec in pass_data:
        start_pos = pass_rec['start_pos']
        success = pass_rec['success']

        x_idx = np.digitize(start_pos[0], x_bins) - 1
        y_idx = np.digitize(start_pos[1], y_bins) - 1

        if 0 <= x_idx < len(x_bins) - 1 and 0 <= y_idx < len(y_bins) - 1:
            total_data[y_idx, x_idx] += 1
            if success:
                success_data[y_idx, x_idx] += 1

    # Calculate success rate
    mask = total_data > 0
    heatmap_data = np.zeros_like(success_data)
    heatmap_data[mask] = success_data[mask] / total_data[mask]

    # Mask cells with no data
    heatmap_data[~mask] = np.nan

    # Create extent for imshow
    extent = [0, FIELD_WIDTH, 0, FIELD_HEIGHT]

    # Draw heatmap (higher success = green)
    im = ax.imshow(heatmap_data, extent=extent, origin='lower', cmap='RdYlGn',
                   alpha=0.7, vmin=0, vmax=1, interpolation='bilinear')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Success Rate', color='white')
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.set_facecolor('#2a5a27')
    fig.patch.set_facecolor('#1a1a1a')
    ax.tick_params(colors='white')

    return fig


def draw_action_type_distribution(
    action_counts: Dict[str, int],
    title: str = "Action Type Distribution"
) -> Figure:
    """Draw pie chart of action type distribution.

    Args:
        action_counts: Dictionary of action_type -> count
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    labels = list(action_counts.keys())
    sizes = list(action_counts.values())

    # Color scheme
    colors = {
        'pass': '#3498db',
        'shoot': '#e74c3c',
        'dribble': '#2ecc71',
        'tackle': '#f39c12',
        'cross': '#9b59b6',
        'clearance': '#95a5a6'
    }

    pie_colors = [colors.get(label, '#7f8c8d') for label in labels]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, autopct='%1.1f%%',
        colors=pie_colors, startangle=90,
        textprops={'color': 'white'}
    )

    # Make percentage text bold
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    ax.set_title(title, color='white', fontweight='bold', fontsize=14)

    # Style
    fig.patch.set_facecolor('#1a1a1a')

    return fig


def draw_regret_by_zone(
    regret_data: List[Dict],
    title: str = "Average Regret by Field Zone"
) -> Figure:
    """Draw bar chart of average regret by field zone.

    Args:
        regret_data: List of (zone, regret) evaluations
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Group by zone
    zone_regrets = {}
    zone_counts = {}

    for data in regret_data:
        zone = data['zone']
        regret = data['regret']

        if zone not in zone_regrets:
            zone_regrets[zone] = 0.0
            zone_counts[zone] = 0

        zone_regrets[zone] += regret
        zone_counts[zone] += 1

    # Calculate averages
    zones = ['Own Box', 'Defensive Third', 'Middle Third', 'Attacking Third', 'Opponent Box']
    avg_regrets = []

    for zone in zones:
        if zone in zone_regrets:
            avg_regrets.append(zone_regrets[zone] / zone_counts[zone])
        else:
            avg_regrets.append(0.0)

    # Color based on regret level
    colors = ['green' if r < 0.3 else 'yellow' if r < 0.5 else 'red' for r in avg_regrets]

    bars = ax.bar(zones, avg_regrets, color=colors, alpha=0.7)

    # Add value labels
    for bar, value in zip(bars, avg_regrets):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
               f'{value:.2f}', ha='center', color='white', fontweight='bold')

    ax.set_ylabel('Average Regret', color='white')
    ax.set_title(title, color='white', fontweight='bold')

    # Style
    ax.tick_params(colors='white')
    ax.set_facecolor('#2a2a2a')
    fig.patch.set_facecolor('#1a1a1a')
    ax.spines['bottom'].set_color('white')
    ax.spines['top'].set_color('white')
    ax.spines['left'].set_color('white')
    ax.spines['right'].set_color('white')

    # Rotate x labels
    plt.xticks(rotation=45, ha='right')

    return fig
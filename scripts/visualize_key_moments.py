#!/usr/bin/env python3
"""
Visualize key moments from match analysis.

This script creates visualizations for the key moments in a match.
"""

import argparse
import logging
import json
from pathlib import Path

import matplotlib.pyplot as plt

from src.data import load_soccernet_match, GameState, Team
from src.visualization import (
    draw_minimap,
    draw_action_comparison,
    draw_regret_timeline,
    draw_decision_heatmap
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Visualize key moments")
    parser.add_argument("--match-report", type=str, required=True,
                       help="Path to match report JSON file")
    parser.add_argument("--data-dir", type=str, default="data/raw/soccernet",
                       help="Directory containing match data")
    parser.add_argument("--output-dir", type=str, default="visualizations",
                       help="Output directory for visualizations")
    parser.add_argument("--max-moments", type=int, default=10,
                       help="Maximum number of moments to visualize")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load report
    with open(args.match_report, 'r') as f:
        report = json.load(f)

    match_id = report['match_id']
    logger.info(f"Visualizing key moments for match {match_id}")

    # Load match data
    match = load_soccernet_match(match_id, args.data_dir)

    if match is None:
        logger.warning(f"Match {match_id} not found, using data from report only")

    # Generate regret timeline
    logger.info("Creating regret timeline...")
    regrets = []
    for km in report['key_decisions']:
        regrets.append((km['timestamp'], km['regret'], 'unknown'))

    if regrets:
        fig = draw_regret_timeline(regrets, title=f"Regret Timeline - Match {match_id}")
        fig.savefig(output_dir / f"{match_id}_regret_timeline.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Generate action comparisons for top moments
    logger.info("Creating action comparisons...")

    top_moments = sorted(report['key_decisions'], key=lambda x: x['regret'], reverse=True)
    top_moments = top_moments[:args.max_moments]

    for i, moment in enumerate(top_moments):
        # Create state from moment data (simplified)
        state = GameState(
            timestamp=moment['timestamp'],
            ball=...,
            players=[],
            possession=Team.HOME,
            score=(0, 0)
        )

        # Draw minimap with state
        fig = draw_minimap(state, title=f"Key Moment {i+1} - {moment['category']}")
        fig.savefig(output_dir / f"{match_id}_moment_{i+1}.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Draw action comparison (if data available)
        if match:
            # Find closest state
            closest_state = match.get_state_at(moment['timestamp'])
            if closest_state:
                # Draw comparison
                # (This would use actual action data)
                pass

    # Generate decision heatmap
    logger.info("Creating decision heatmap...")

    heatmap_data = []
    for km in report['key_decisions']:
        heatmap_data.append({
            'position': (52.5, 34.0),  # Placeholder
            'quality': 1.0 - km['regret']
        })

    if heatmap_data:
        fig = draw_decision_heatmap(heatmap_data, title=f"Decision Quality - Match {match_id}")
        fig.savefig(output_dir / f"{match_id}_decision_heatmap.png", dpi=150, bbox_inches='tight')
        plt.close(fig)

    logger.info(f"Visualizations saved to {output_dir}")


if __name__ == "__main__":
    main()
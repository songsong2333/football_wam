#!/usr/bin/env python3
"""
Analyze a match using trained models.

This script loads a match, analyzes decisions, and generates a report.
"""

import argparse
import logging
import json
from pathlib import Path

import torch
import numpy as np

from src.data import load_soccernet_match
from src.world_model import DiffusionWorldModel, WorldModelConfig
from src.action_model import PolicyEvaluator, PolicyConfig
from src.counterfactual import CounterfactualEngine, analyze_match
from src.analysis import generate_post_match_report
from src.world_model.action_space import SoccerActionSpace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Analyze a match")
    parser.add_argument("--match-id", type=str, required=True,
                       help="Match ID to analyze")
    parser.add_argument("--world-model", type=str, required=True,
                       help="Path to world model checkpoint")
    parser.add_argument("--action-model", type=str, required=True,
                       help="Path to action model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/raw/soccernet",
                       help="Directory containing match data")
    parser.add_argument("--output", type=str, default="reports",
                       help="Output directory for reports")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    parser.add_argument("--generate-visualizations", action="store_true",
                       help="Generate visualizations")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Analyzing match {args.match_id}")

    # Load match data
    match = load_soccernet_match(args.match_id, args.data_dir)

    if match is None:
        # Generate synthetic match for demo
        logger.warning(f"Match {args.match_id} not found, generating synthetic data")
        from src.data.soccer_net_downloader import SoccerNetLoader
        loader = SoccerNetLoader(args.data_dir)
        match = loader._generate_synthetic_match(args.match_id)

    logger.info(f"Match loaded: {match.home_team} vs {match.away_team}")

    # Load world model
    logger.info(f"Loading world model from {args.world_model}")
    world_model_config = WorldModelConfig(device=args.device)
    world_model = DiffusionWorldModel(world_model_config)
    checkpoint = torch.load(args.world_model, map_location=args.device)
    world_model.load_state_dict(checkpoint['model_state_dict'])
    world_model.eval()

    # Load action model
    logger.info(f"Loading action model from {args.action_model}")
    action_model_config = PolicyConfig(device=args.device)
    action_model = PolicyEvaluator(action_model_config)
    checkpoint = torch.load(args.action_model, map_location=args.device)
    action_model.load_state_dict(checkpoint)
    action_model.eval()

    # Create action space
    action_space = SoccerActionSpace()

    # Create counterfactual engine
    engine = CounterfactualEngine(
        world_model=world_model,
        action_model=action_model,
        action_space=action_space,
        device=args.device
    )

    # Analyze match
    logger.info("Running counterfactual analysis...")
    analysis = analyze_match(match, engine, regret_threshold=0.2)

    logger.info(f"Found {len(analysis.key_moments)} key moments")
    logger.info(f"Average regret: {analysis.average_regret:.3f}")
    logger.info(f"Total regret: {analysis.total_regret:.3f}")

    # Generate report
    logger.info("Generating match report...")
    report = generate_post_match_report(match, analysis)

    # Save report
    report_path = output_dir / f"match_{args.match_id}_report.json"
    report.save(str(report_path))
    logger.info(f"Report saved to {report_path}")

    # Save key moments
    key_moments_path = output_dir / f"match_{args.match_id}_key_moments.json"
    with open(key_moments_path, 'w') as f:
        json.dump([km.to_dict() for km in analysis.key_moments], f, indent=2)
    logger.info(f"Key moments saved to {key_moments_path}")

    # Generate visualizations if requested
    if args.generate_visualizations:
        logger.info("Generating visualizations...")

        from src.visualization import draw_minimap, draw_regret_timeline

        viz_dir = output_dir / f"match_{args.match_id}_viz"
        viz_dir.mkdir(exist_ok=True)

        # Visualize key moments
        for i, moment in enumerate(analysis.key_moments[:5]):
            fig = draw_minimap(moment.state, title=f"Key Moment {i+1}: {moment.category}")
            fig.savefig(viz_dir / f"moment_{i+1}.png", dpi=150, bbox_inches='tight')

        # Regret timeline
        regrets = [(m.timestamp, m.regret, m.actual_action.action_type.value)
                   for m in analysis.key_moments]
        fig = draw_regret_timeline(regrets, title="Decision Regret Timeline")
        fig.savefig(viz_dir / "regret_timeline.png", dpi=150, bbox_inches='tight')

        logger.info(f"Visualizations saved to {viz_dir}")

    # Print summary
    print("\n" + "="*50)
    print("MATCH ANALYSIS SUMMARY")
    print("="*50)
    print(f"Match: {match.home_team} vs {match.away_team}")
    print(f"Score: {match.final_score[0]} - {match.final_score[1]}")
    print(f"Key moments: {len(analysis.key_moments)}")
    print(f"Average regret: {analysis.average_regret:.3f}")
    print(f"Critical mistakes: {analysis.num_critical_decisions}")
    print("="*50)

    print("\nTop 5 Key Moments:")
    for i, km in enumerate(analysis.get_top_key_moments(5), 1):
        print(f"{i}. {km.timestamp:.0f}s - {km.category} (regret: {km.regret:.3f})")
        print(f"   {km.explanation[:80]}...")

    print("\nTop Player Regrets:")
    sorted_players = sorted(analysis.player_regrets.items(), key=lambda x: x[1], reverse=True)
    for i, (player_id, regret) in enumerate(sorted_players[:5], 1):
        print(f"{i}. {player_id}: {regret:.3f}")

    print("="*50 + "\n")


if __name__ == "__main__":
    main()
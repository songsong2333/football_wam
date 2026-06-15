#!/usr/bin/env python3
"""
Train the action model (policy evaluator).

This script trains the policy evaluator on preprocessed soccer data.
"""

import argparse
import logging
from pathlib import Path
import yaml

import torch
import numpy as np

from src.action_model import (
    PolicyEvaluator,
    PolicyConfig,
    ReplayBuffer,
    CounterfactualDataset,
    train_policy_evaluator,
    evaluate_policy_evaluator,
    create_policy_evaluator
)
from src.world_model import DiffusionWorldModel, WorldModelConfig
from src.world_model.action_space import SoccerActionSpace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train action model")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to action model config file")
    parser.add_argument("--world-model", type=str, required=True,
                       help="Path to trained world model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing processed data")
    parser.add_argument("--output-dir", type=str, default="checkpoints/action_model",
                       help="Directory to save checkpoints")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    parser.add_argument("--num-epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Load world model
    logger.info(f"Loading world model from {args.world_model}")

    world_model_config = WorldModelConfig(device=args.device)
    world_model = DiffusionWorldModel(world_model_config)
    checkpoint = torch.load(args.world_model, map_location=args.device)
    world_model.load_state_dict(checkpoint['model_state_dict'])
    world_model.eval()

    logger.info("World model loaded")

    # Create action model config
    action_model_config = PolicyConfig(
        state_dim=config.get('model', {}).get('hidden_dim', 512),  # Use hidden dim as state dim
        action_dim=5,  # Default action dim
        hidden_dim=config.get('model', {}).get('hidden_dim', 512),
        num_layers=config.get('model', {}).get('num_layers', 4),
        num_heads=config.get('model', {}).get('num_heads', 8),
        dropout=config.get('model', {}).get('dropout', 0.1),
        device=args.device
    )

    # Create action model
    model = PolicyEvaluator(action_model_config)

    logger.info("Action model created")

    # Load data
    data_path = Path(args.data_dir) / "training_data.npy"

    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        return

    data = np.load(data_path, allow_pickle=True).item()

    states = data['states'][:10000]  # Use subset for faster training
    actions = data['actions'][:10000]
    next_states = data['next_states'][:10000]
    rewards = data['rewards'][:10000]

    logger.info(f"Loaded {len(states)} samples")

    # Create replay buffer
    replay_buffer = ReplayBuffer(capacity=10000, state_dim=states.shape[1], action_dim=actions.shape[1])

    for i in range(len(states)):
        replay_buffer.add(
            states[i],
            actions[i],
            next_states[i],
            rewards[i],
            done=False
        )

    # Create action space
    action_space = SoccerActionSpace()

    # Get training parameters
    training_params = config.get('training', {})
    value_params = config.get('value_learning', {})

    logger.info("Starting training...")
    history = train_policy_evaluator(
        model=model,
        world_model=world_model,
        replay_buffer=replay_buffer,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=training_params.get('learning_rate', 5e-5),
        gamma=0.99,
        contrastive_margin=training_params.get('contrastive_margin', 0.5),
        use_counterfactual=value_params.get('use_counterfactual', True),
        num_alternatives=value_params.get('num_alternatives', 5),
        action_space=action_space,
        device=args.device
    )

    logger.info("Training complete!")

    # Save model
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    save_path = output_path / "policy_evaluator.pt"
    torch.save(model.state_dict(), str(save_path))
    logger.info(f"Model saved to {save_path}")

    # Final loss
    final_loss = history['loss'][-1]
    logger.info(f"Final loss: {final_loss:.6f}")


if __name__ == "__main__":
    main()
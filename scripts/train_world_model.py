#!/usr/bin/env python3
"""
Train the diffusion world model.

This script trains the world model on preprocessed soccer data.
"""

import argparse
import logging
from pathlib import Path
import yaml

import torch

from src.world_model import (
    DiffusionWorldModel,
    WorldModelConfig,
    WorldModelTrainer,
    TrainingConfig,
    create_dataloader
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to config file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train world model")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to world model config file")
    parser.add_argument("--training-config", type=str, default=None,
                       help="Path to training config file")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing processed data")
    parser.add_argument("--output-dir", type=str, default="checkpoints/world_model",
                       help="Directory to save checkpoints")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Create world model config
    world_model_config = WorldModelConfig(
        state_dim=config.get('data', {}).get('state_dim', 44),
        action_dim=config.get('data', {}).get('action_dim', 5),
        hidden_dim=config.get('model', {}).get('hidden_dim', 512),
        num_heads=config.get('model', {}).get('num_heads', 8),
        num_layers=config.get('model', {}).get('num_layers', 6),
        dropout=config.get('model', {}).get('dropout', 0.1),
        diffusion_steps=config.get('diffusion', {}).get('num_steps', 1000),
        beta_schedule=config.get('diffusion', {}).get('beta_schedule', 'cosine'),
        beta_start=config.get('diffusion', {}).get('beta_start', 1e-4),
        beta_end=config.get('diffusion', {}).get('beta_end', 2e-2),
        device=args.device
    )

    # Create training config
    if args.training_config:
        training_config_dict = load_config(args.training_config)
    else:
        training_config_dict = config.get('training', {})

    training_config = TrainingConfig(
        batch_size=training_config_dict.get('batch_size', 64),
        learning_rate=training_config_dict.get('learning_rate', 1e-4),
        weight_decay=training_config_dict.get('weight_decay', 1e-5),
        num_epochs=training_config_dict.get('num_epochs', 100),
        warmup_steps=training_config_dict.get('warmup_steps', 1000),
        gradient_clip=training_config_dict.get('gradient_clip', 1.0),
        save_every_n_steps=training_config_dict.get('save_every_n_steps', 5000),
        log_every_n_steps=training_config_dict.get('log_every_n_steps', 100),
        validate_every_n_steps=training_config_dict.get('validate_every_n_steps', 1000),
        device=args.device,
        mixed_precision=training_config_dict.get('mixed_precision', True),
        output_dir=args.output_dir,
        resume_from=args.resume
    )

    logger.info("World Model Configuration:")
    logger.info(f"  State dim: {world_model_config.state_dim}")
    logger.info(f"  Action dim: {world_model_config.action_dim}")
    logger.info(f"  Hidden dim: {world_model_config.hidden_dim}")
    logger.info(f"  Num layers: {world_model_config.num_layers}")
    logger.info(f"  Diffusion steps: {world_model_config.diffusion_steps}")

    # Create model
    model = DiffusionWorldModel(world_model_config)

    if args.resume:
        logger.info(f"Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Checkpoint loaded")

    # Load data
    data_path = Path(args.data_dir) / "training_data.npy"

    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        logger.info("Run download_data.py first to generate training data")
        return

    logger.info(f"Loading data from {data_path}")
    train_loader, stats = create_dataloader(str(data_path), batch_size=training_config.batch_size)

    # Update model stats
    model.state_mean = stats['state_mean'].to(args.device)
    model.state_std = stats['state_std'].to(args.device)

    # Create trainer
    trainer = WorldModelTrainer(model, training_config, train_loader)

    # Train
    logger.info("Starting training...")
    metrics = trainer.train()

    logger.info("Training complete!")
    logger.info(f"Final loss: {metrics['final_loss']:.6f}")
    logger.info(f"Best validation loss: {metrics['best_val_loss']:.6f}")


if __name__ == "__main__":
    main()
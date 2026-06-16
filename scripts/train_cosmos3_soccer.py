#!/usr/bin/env python3
"""
Fine-tune Cosmos3-Nano-Policy-DROID for soccer state prediction.

Usage (on A100 machine):
    python scripts/train_cosmos3_soccer.py \
        --model-path data/raw/models/Cosmos3-Nano-Policy-DROID \
        --data-path data/processed/training_data.npy \
        --output-dir checkpoints/cosmos3_soccer

Prerequisites:
    1. Download model: python scripts/download_cosmos3.py
    2. Generate data:  python scripts/download_data.py --dataset synthetic
    3. Install deps:   pip install peft diffusers transformers accelerate
"""

import argparse
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.cosmos3_adapter.config import Cosmos3AdapterConfig
from src.cosmos3_adapter.state_encoder import SoccerCosmos3Model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SoccerStateDataset(Dataset):
    """Dataset for soccer state prediction."""

    def __init__(self, data_path: str, max_samples: int = 500000):
        data = np.load(data_path, allow_pickle=True).item()
        self.states = torch.from_numpy(data['states'][:max_samples]).float()
        self.actions = torch.from_numpy(data['actions'][:max_samples]).float()
        self.next_states = torch.from_numpy(data['next_states'][:max_samples]).float()
        self.rewards = torch.from_numpy(data['rewards'][:max_samples]).float()
        logger.info(f"Loaded {len(self.states)} samples")

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return {
            'state': self.states[idx],
            'action': self.actions[idx],
            'next_state': self.next_states[idx],
            'reward': self.rewards[idx],
        }


def train(args):
    # Config
    config = Cosmos3AdapterConfig(
        model_path=args.model_path,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.lr,
        adapter_learning_rate=args.adapter_lr,
    )

    # Create model
    model = SoccerCosmos3Model(config)

    # Load pretrained Cosmos3 weights (requires GPU)
    logger.info(f"Loading Cosmos3 from {config.model_path}")
    model.load_pretrained(config.model_path)
    model = model.to(config.device)

    # Setup LoRA
    logger.info("Setting up LoRA adapters")
    model.setup_lora()
    model.freeze_backbone()

    # Parameter counts
    counts = model.count_parameters()
    logger.info(f"New adapter params: {counts['new_params_total']:,}")
    logger.info(f"LoRA trainable params: {counts.get('transformer_trainable', 0):,}")
    logger.info(f"Transformer total: {counts.get('transformer_total', 0):,}")

    # Dataset
    dataset = SoccerStateDataset(args.data_path, max_samples=args.max_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # Optimizer with separate learning rates
    param_groups = model.get_trainable_params()
    optimizer = AdamW(param_groups, weight_decay=config.weight_decay)

    # Scheduler
    total_steps = len(dataloader) * config.num_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # Output dir
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    global_step = 0
    best_loss = float('inf')

    for epoch in range(config.num_epochs):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config.num_epochs}")

        for batch in pbar:
            state = batch['state'].to(config.device)
            action = batch['action'].to(config.device)
            next_state = batch['next_state'].to(config.device)

            optimizer.zero_grad()

            losses = model.compute_loss(state, action, next_state)
            loss = losses['total_loss']

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for pg in param_groups for p in pg['params']],
                config.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'state': f"{losses['state_loss'].item():.4f}",
            })

        avg_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")

        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = output_dir / "best.pt"
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'loss': avg_loss,
                'state_encoder': model.state_encoder.state_dict(),
                'state_decoder': model.state_decoder.state_dict(),
                'action_adapter': model.action_adapter.state_dict(),
                'optimizer': optimizer.state_dict(),
            }, save_path)
            logger.info(f"Saved best model to {save_path}")

        # Save last
        save_path = output_dir / "last.pt"
        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'loss': avg_loss,
            'state_encoder': model.state_encoder.state_dict(),
            'state_decoder': model.state_decoder.state_dict(),
            'action_adapter': model.action_adapter.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, save_path)

    logger.info(f"Training complete! Best loss: {best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train Cosmos3 soccer adapter")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--data-path", type=str, default="data/processed/training_data.npy")
    parser.add_argument("--output-dir", type=str, default="checkpoints/cosmos3_soccer")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--adapter-lr", type=float, default=1e-3)
    parser.add_argument("--max-samples", type=int, default=500000)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

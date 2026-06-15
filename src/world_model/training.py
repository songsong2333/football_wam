"""
Training utilities for the World Model.

This module provides training loops, data generation, and evaluation
functions for the diffusion world model.
"""

import os
from typing import Optional, Dict, List, Tuple
from pathlib import Path
from dataclasses import dataclass
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .diffusion_world import DiffusionWorldModel, WorldModelConfig
from ..data.schemas import MatchData, GameState

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100
    warmup_steps: int = 1000
    gradient_clip: float = 1.0
    save_every_n_steps: int = 5000
    log_every_n_steps: int = 100
    validate_every_n_steps: int = 1000
    device: str = "cuda"
    mixed_precision: bool = True
    output_dir: str = "checkpoints/world_model"
    resume_from: Optional[str] = None


class WorldModelDataset(Dataset):
    """Dataset for training the world model."""

    def __init__(
        self,
        data_path: str,
        sequence_length: int = 1,
        normalize: bool = True
    ):
        """Initialize the dataset.

        Args:
            data_path: Path to preprocessed data (.npy file)
            sequence_length: Length of sequences (for temporal modeling)
            normalize: Whether to normalize states
        """
        self.data = np.load(data_path, allow_pickle=True).item()
        self.states = torch.from_numpy(self.data['states']).float()
        self.actions = torch.from_numpy(self.data['actions']).float()
        self.next_states = torch.from_numpy(self.data['next_states']).float()

        # Compute normalization statistics
        if normalize:
            self.state_mean = self.states.mean(dim=0)
            self.state_std = self.states.std(dim=0).clamp(min=1e-8)
            self.action_mean = self.actions.mean(dim=0)
            self.action_std = self.actions.std(dim=0).clamp(min=1e-8)
        else:
            self.state_mean = torch.zeros_like(self.states[0])
            self.state_std = torch.ones_like(self.states[0])
            self.action_mean = torch.zeros_like(self.actions[0])
            self.action_std = torch.ones_like(self.actions[0])

        self.normalize = normalize
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a training sample.

        Returns:
            Dictionary with state, action, next_state
        """
        state = self.states[idx]
        action = self.actions[idx]
        next_state = self.next_states[idx]

        if self.normalize:
            state = (state - self.state_mean) / self.state_std
            action = (action - self.action_mean) / self.action_std
            next_state = (next_state - self.state_mean) / self.state_std

        return {
            'state': state,
            'action': action,
            'next_state': next_state
        }

    def get_normalization_stats(self) -> Dict[str, torch.Tensor]:
        """Get normalization statistics."""
        return {
            'state_mean': self.state_mean,
            'state_std': self.state_std,
            'action_mean': self.action_mean,
            'action_std': self.action_std,
        }


def create_dataloader(
    data_path: str,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4
) -> Tuple[DataLoader, Dict[str, torch.Tensor]]:
    """Create a dataloader for training.

    Args:
        data_path: Path to preprocessed data
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of worker processes

    Returns:
        Dataloader and normalization stats
    """
    dataset = WorldModelDataset(data_path)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    stats = dataset.get_normalization_stats()

    return dataloader, stats


def generate_training_samples_from_matches(
    matches: List[MatchData],
    num_samples: int = 10000,
    sequence_length: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate training samples from match data.

    Args:
        matches: List of match data
        num_samples: Number of samples to generate
        sequence_length: Length of sequences

    Returns:
        Tuple of (states, actions, next_states)
    """
    states = []
    actions = []
    next_states = []

    for match in matches:
        for i in range(len(match.states) - 1):
            state = match.states[i]
            next_state = match.states[i + 1]

            # Convert to features (simplified)
            state_feat = _state_to_array(state)
            next_state_feat = _state_to_array(next_state)

            # Infer action
            action = _infer_action(state, next_state)

            states.append(state_feat)
            actions.append(action)
            next_states.append(next_state_feat)

            if len(states) >= num_samples:
                break

        if len(states) >= num_samples:
            break

    return np.array(states), np.array(actions), np.array(next_states)


def _state_to_array(state: GameState) -> np.ndarray:
    """Convert GameState to numpy array.

    Args:
        state: Game state

    Returns:
        Feature array
    """
    features = []

    # Ball (x, y, vx, vy)
    features.extend([
        state.ball.position[0] / 105,
        state.ball.position[1] / 68,
        state.ball.velocity[0] / 10,
        state.ball.velocity[1] / 10
    ])

    # Players (max 22)
    for player in state.active_players[:22]:
        features.extend([
            float(player.team.value == 'home'),
            player.position[0] / 105,
            player.position[1] / 68,
            player.velocity[0] / 10,
            player.velocity[1] / 10,
            player.stamina / 100
        ])

    # Pad if fewer players
    while len(features) < 44:  # 4 + 22 * 6 = 136, but we use 44 as default
        features.append(0.0)

    return np.array(features[:44], dtype=np.float32)


def _infer_action(state: GameState, next_state: GameState) -> np.ndarray:
    """Infer action from state transition.

    Args:
        state: Current state
        next_state: Next state

    Returns:
        Action array [type, target_x, target_y, power, angle]
    """
    # Calculate ball movement
    dx = next_state.ball.position[0] - state.ball.position[0]
    dy = next_state.ball.position[1] - state.ball.position[1]

    # Determine action type (simplified)
    dist = np.sqrt(dx**2 + dy**2)
    if dist > 20:
        action_type = 1  # Shoot
    elif dist > 10:
        action_type = 0  # Pass
    elif dist > 2:
        action_type = 2  # Dribble
    else:
        action_type = 0  # Short pass

    # Target position
    target_x = next_state.ball.position[0] / 105
    target_y = next_state.ball.position[1] / 68

    # Power and angle
    power = min(dist * 5, 100) / 100
    angle = np.arctan2(dy, dx) / np.pi

    return np.array([action_type, target_x, target_y, power, angle], dtype=np.float32)


class WorldModelTrainer:
    """Trainer for the diffusion world model."""

    def __init__(
        self,
        model: DiffusionWorldModel,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Setup optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Setup scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=len(train_loader) * config.num_epochs
        )

        # Setup mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if config.mixed_precision else None

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')

        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = logger

    def train(self) -> Dict[str, float]:
        """Main training loop.

        Returns:
            Training metrics
        """
        self.logger.info(f"Starting training for {self.config.num_epochs} epochs")
        self.logger.info(f"Device: {self.config.device}")
        self.logger.info(f"Batches per epoch: {len(self.train_loader)}")

        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch
            epoch_loss = self._train_epoch()

            self.logger.info(f"Epoch {epoch}: loss = {epoch_loss:.6f}")

            # Validate
            if self.val_loader is not None and self.global_step % self.config.validate_every_n_steps < len(self.train_loader):
                val_loss = self.validate()
                self.logger.info(f"Validation loss: {val_loss:.6f}")

                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best.pt")

        return {"final_loss": epoch_loss, "best_val_loss": self.best_val_loss}

    def _train_epoch(self) -> float:
        """Train for one epoch.

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")

        for batch in pbar:
            loss = self._train_step(batch)
            total_loss += loss.item()

            pbar.set_postfix({"loss": f"{loss.item():.6f}"})

            self.global_step += 1

            # Log
            if self.global_step % self.config.log_every_n_steps == 0:
                self.logger.info(f"Step {self.global_step}: loss = {loss.item():.6f}")

            # Save checkpoint
            if self.global_step % self.config.save_every_n_steps == 0:
                self.save_checkpoint(f"checkpoint_{self.global_step}.pt")

            # Validate
            if self.val_loader is not None and self.global_step % self.config.validate_every_n_steps == 0:
                val_loss = self.validate()
                self.logger.info(f"Validation loss: {val_loss:.6f}")

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best.pt")

        avg_loss = total_loss / len(self.train_loader)
        return avg_loss

    def _train_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Perform one training step.

        Args:
            batch: Batch of data

        Returns:
            Loss value
        """
        state = batch['state'].to(self.config.device)
        action = batch['action'].to(self.config.device)
        next_state = batch['next_state'].to(self.config.device)

        self.optimizer.zero_grad()

        if self.scaler is not None:
            with torch.cuda.amp.autocast():
                loss = self.model.compute_loss(state, next_state, action)

            self.scaler.scale(loss).backward()

            if self.config.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss = self.model.compute_loss(state, next_state, action)
            loss.backward()

            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )

            self.optimizer.step()

        self.scheduler.step()

        return loss

    def validate(self) -> float:
        """Validate the model.

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                state = batch['state'].to(self.config.device)
                action = batch['action'].to(self.config.device)
                next_state = batch['next_state'].to(self.config.device)

                loss = self.model.compute_loss(state, next_state, action)
                total_loss += loss.item()

        avg_loss = total_loss / len(self.val_loader)
        return avg_loss

    def save_checkpoint(self, filename: str):
        """Save a checkpoint.

        Args:
            filename: Checkpoint filename
        """
        checkpoint_path = self.output_dir / filename

        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }

        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.config.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.global_step = checkpoint['global_step']
        self.current_epoch = checkpoint['current_epoch']
        self.best_val_loss = checkpoint['best_val_loss']

        self.logger.info(f"Loaded checkpoint from {checkpoint_path}")


def train_world_model(
    config: TrainingConfig,
    world_model_config: Optional[WorldModelConfig] = None,
    train_data_path: Optional[str] = None,
    train_matches: Optional[List[MatchData]] = None,
    val_matches: Optional[List[MatchData]] = None
) -> DiffusionWorldModel:
    """Train a world model.

    Args:
        config: Training configuration
        world_model_config: World model configuration
        train_data_path: Path to training data (optional)
        train_matches: Training matches (used if train_data_path is None)
        val_matches: Validation matches

    Returns:
        Trained world model
    """
    # Create model config if not provided
    if world_model_config is None:
        world_model_config = WorldModelConfig(device=config.device)

    # Create model
    model = DiffusionWorldModel(world_model_config).to(config.device)

    # Create dataloaders
    if train_data_path is not None:
        train_loader, stats = create_dataloader(
            train_data_path,
            batch_size=config.batch_size,
            num_workers=4
        )
    else:
        # Generate data from matches
        states, actions, next_states = generate_training_samples_from_matches(
            train_matches
        )
        # Create dataset from arrays
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(states),
            torch.from_numpy(actions),
            torch.from_numpy(next_states)
        )
        train_loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
        stats = {}

    # Create validation loader if matches provided
    val_loader = None
    if val_matches is not None:
        val_states, val_actions, val_next_states = generate_training_samples_from_matches(
            val_matches, num_samples=1000
        )
        val_dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(val_states),
            torch.from_numpy(val_actions),
            torch.from_numpy(val_next_states)
        )
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

    # Update model stats
    if 'state_mean' in stats:
        model.state_mean = stats['state_mean'].to(config.device)
        model.state_std = stats['state_std'].to(config.device)

    # Resume from checkpoint if specified
    if config.resume_from is not None:
        model.load_state_dict(torch.load(config.resume_from, map_location=config.device))

    # Create trainer
    trainer = WorldModelTrainer(model, config, train_loader, val_loader)

    # Train
    trainer.train()

    return model


def evaluate_world_model(
    model: DiffusionWorldModel,
    test_data_path: str,
    batch_size: int = 64,
    device: str = "cuda"
) -> Dict[str, float]:
    """Evaluate a trained world model.

    Args:
        model: Trained world model
        test_data_path: Path to test data
        batch_size: Batch size
        device: Device to use

    Returns:
        Evaluation metrics
    """
    model.eval()
    model = model.to(device)

    test_loader, _ = create_dataloader(test_data_path, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    state_errors = []
    ball_errors = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            state = batch['state'].to(device)
            action = batch['action'].to(device)
            next_state = batch['next_state'].to(device)

            loss = model.compute_loss(state, next_state, action)
            total_loss += loss.item()

            # Predict next state
            pred_next_state = model.predict_next_state(state, action, num_inference_steps=20)

            # Calculate errors
            state_error = (pred_next_state - next_state).pow(2).mean().item()
            state_errors.append(state_error)

            # Ball position error (first 2 dimensions)
            ball_error = (pred_next_state[:, :2] - next_state[:, :2]).pow(2).mean().item()
            ball_errors.append(ball_error)

    metrics = {
        'loss': total_loss / len(test_loader),
        'state_mse': np.mean(state_errors),
        'ball_position_mse': np.mean(ball_errors)
    }

    return metrics
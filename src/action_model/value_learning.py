"""
Value learning with counterfactual training for the action model.

This module implements temporal difference learning with counterfactual
action sampling to improve the policy evaluator.
"""

import random
from typing import Optional, Tuple, List, Dict
import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .policy_evaluator import PolicyEvaluator, PolicyConfig
from ..world_model.diffusion_world import DiffusionWorldModel
from ..world_model.action_space import SoccerActionSpace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReplayBuffer:
    """Experience replay buffer for TD learning."""

    def __init__(
        self,
        capacity: int = 100000,
        state_dim: int = 44,
        action_dim: int = 5
    ):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.idx = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        reward: float,
        done: bool = False
    ):
        """Add a transition to the buffer.

        Args:
            state: Current state
            action: Action taken
            next_state: Next state
            reward: Reward received
            done: Whether episode ended
        """
        self.states[self.idx] = state
        self.actions[self.idx] = action
        self.next_states[self.idx] = next_state
        self.rewards[self.idx] = reward
        self.dones[self.idx] = float(done)

        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions.

        Args:
            batch_size: Batch size

        Returns:
            Batch of transitions
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        return {
            'states': torch.from_numpy(self.states[indices]),
            'actions': torch.from_numpy(self.actions[indices]),
            'next_states': torch.from_numpy(self.next_states[indices]),
            'rewards': torch.from_numpy(self.rewards[indices]),
            'dones': torch.from_numpy(self.dones[indices])
        }

    def __len__(self) -> int:
        return self.size


class CounterfactualDataset(Dataset):
    """Dataset for counterfactual learning.

    Contains states, actions, and counterfactual alternatives.
    """

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        next_states: np.ndarray,
        rewards: np.ndarray,
        num_alternatives: int = 5
    ):
        """
        Args:
            states: States array [N, state_dim]
            actions: Actions array [N, action_dim]
            next_states: Next states array [N, state_dim]
            rewards: Rewards array [N]
            num_alternatives: Number of counterfactual actions per sample
        """
        self.states = torch.from_numpy(states).float()
        self.actions = torch.from_numpy(actions).float()
        self.next_states = torch.from_numpy(next_states).float()
        self.rewards = torch.from_numpy(rewards).float()
        self.num_alternatives = num_alternatives

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a training sample with counterfactuals.

        Returns:
            Dictionary with state, action, next_state, reward, alternative_actions
        """
        return {
            'state': self.states[idx],
            'action': self.actions[idx],
            'next_state': self.next_states[idx],
            'reward': self.rewards[idx],
            'alternative_actions': self._sample_alternatives(idx)
        }

    def _sample_alternatives(self, idx: int) -> torch.Tensor:
        """Sample alternative actions from the dataset.

        Args:
            idx: Sample index

        Returns:
            Alternative actions [num_alternatives, action_dim]
        """
        # Sample random indices (excluding current)
        alt_indices = np.random.choice(
            len(self.actions),
            size=self.num_alternatives,
            replace=True
        )

        return self.actions[alt_indices]


def sample_alternative_actions(
    state: np.ndarray,
    action: np.ndarray,
    action_space: SoccerActionSpace,
    num_samples: int = 5
) -> np.ndarray:
    """Sample alternative actions from the action space.

    Args:
        state: Current state
        action: Actual action taken
        action_space: Action space
        num_samples: Number of alternatives to sample

    Returns:
        Alternative actions [num_samples, action_dim]
    """
    alternatives = []

    for _ in range(num_samples):
        # Sample random action
        alt_action = action_space.sample()

        # Small perturbation around actual action
        perturbation = np.random.normal(0, 0.1, size=action.shape)
        alt_action = action + perturbation
        alt_action = np.clip(alt_action, 0, 1)

        alternatives.append(alt_action)

    return np.array(alternatives)


def compute_target_value(
    next_state: torch.Tensor,
    reward: torch.Tensor,
    done: torch.Tensor,
    target_model: nn.Module,
    world_model: Optional[DiffusionWorldModel] = None,
    gamma: float = 0.99,
    action_space: Optional[SoccerActionSpace] = None
) -> torch.Tensor:
    """Compute TD target value.

    Args:
        next_state: Next state [B, state_dim]
        reward: Reward [B]
        done: Done flag [B]
        target_model: Target network for value estimation
        world_model: World model for state prediction
        gamma: Discount factor
        action_space: Action space for action sampling

    Returns:
        Target value [B]
    """
    if target_model is None:
        # Use reward only
        return reward

    B = next_state.shape[0]

    # For done states, just use reward
    target_value = reward.clone()

    # For non-done states, estimate future value
    not_done = ~done.bool()

    if not_done.any():
        if world_model is not None and action_space is not None:
            # Sample best action using world model predictions
            # This is a simplified version
            best_next_value = target_model(
                next_state[not_done].unsqueeze(0),
                torch.zeros(1, 5).to(next_state.device)
            )[0]
        else:
            # Use current state value estimate
            best_next_value, _ = target_model(
                next_state[not_done].unsqueeze(0),
                torch.zeros(1, 5).to(next_state.device)
            )

        target_value[not_done] += gamma * best_next_value

    return target_value


def train_policy_evaluator(
    model: PolicyEvaluator,
    world_model: DiffusionWorldModel,
    replay_buffer: ReplayBuffer,
    num_epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 5e-5,
    gamma: float = 0.99,
    contrastive_margin: float = 0.5,
    use_counterfactual: bool = True,
    num_alternatives: int = 5,
    action_space: Optional[SoccerActionSpace] = None,
    device: str = "cuda"
) -> Dict[str, List[float]]:
    """Train the policy evaluator with TD learning and counterfactuals.

    Args:
        model: Policy evaluator to train
        world_model: World model for counterfactual predictions
        replay_buffer: Experience replay buffer
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        gamma: Discount factor
        contrastive_margin: Margin for contrastive loss
        use_counterfactual: Whether to use counterfactual learning
        num_alternatives: Number of alternative actions
        action_space: Action space for sampling alternatives
        device: Device to use

    Returns:
        Training history
    """
    if action_space is None:
        action_space = SoccerActionSpace()

    model = model.to(device)
    world_model = world_model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    history = {
        'loss': [],
        'value_loss': [],
        'contrastive_loss': []
    }

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_value_loss = 0.0
        epoch_contrastive_loss = 0.0

        num_batches = len(replay_buffer) // batch_size

        for batch_idx in range(num_batches):
            # Sample batch
            batch = replay_buffer.sample(batch_size)

            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            next_states = batch['next_states'].to(device)
            rewards = batch['rewards'].to(device)
            dones = batch['dones'].to(device)

            optimizer.zero_grad()

            # Compute value prediction for actual action
            value_pred, risk_pred = model(states, actions)

            # Compute target value
            with torch.no_grad():
                value_target = compute_target_value(
                    next_states, rewards, dones, model, world_model, gamma, action_space
                )

            # Value loss (TD error)
            value_loss = F.mse_loss(value_pred, value_target)

            # Contrastive loss with counterfactuals
            contrastive_loss = 0.0

            if use_counterfactual and num_alternatives > 0:
                # Sample alternative actions
                alt_actions = []

                for i in range(batch_size):
                    state_np = states[i].cpu().numpy()
                    action_np = actions[i].cpu().numpy()

                    alternatives = sample_alternative_actions(
                        state_np, action_np, action_space, num_alternatives
                    )
                    alt_actions.append(alternatives)

                alt_actions = np.array(alt_actions)  # [B, num_alternatives, action_dim]
                alt_actions = torch.from_numpy(alt_actions).float().to(device)

                # Evaluate alternative actions
                for alt_idx in range(num_alternatives):
                    alt_action = alt_actions[:, alt_idx, :]

                    # Predict alternative value
                    with torch.no_grad():
                        alt_value, alt_risk = model(states, alt_action)
                        alt_next_states = world_model.predict_next_state(states, alt_action, num_inference_steps=10)
                        alt_reward = compute_immediate_reward(states, alt_action, alt_next_states)
                        alt_target = compute_target_value(
                            alt_next_states, alt_reward, dones, model, world_model, gamma, action_space
                        )

                    # Contrastive loss: actual action should be better than alternatives
                    contrastive_loss += F.relu(
                        alt_value - value_pred + contrastive_margin
                    ).mean()

                contrastive_loss /= num_alternatives

            # Total loss
            loss = value_loss + 0.5 * contrastive_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_value_loss += value_loss.item()
            epoch_contrastive_loss += contrastive_loss.item()

        # Average losses
        avg_loss = epoch_loss / num_batches
        avg_value_loss = epoch_value_loss / num_batches
        avg_contrastive_loss = epoch_contrastive_loss / num_batches

        history['loss'].append(avg_loss)
        history['value_loss'].append(avg_value_loss)
        history['contrastive_loss'].append(avg_contrastive_loss)

        if epoch % 5 == 0:
            logger.info(
                f"Epoch {epoch}: loss={avg_loss:.4f}, "
                f"value_loss={avg_value_loss:.4f}, "
                f"contrastive_loss={avg_contrastive_loss:.4f}"
            )

    return history


def compute_immediate_reward(
    state: torch.Tensor,
    action: torch.Tensor,
    next_state: torch.Tensor,
    field_width: float = 105.0,
    field_height: float = 68.0
) -> torch.Tensor:
    """Compute immediate reward for state-action-next-state transition.

    Args:
        state: Current state [B, state_dim]
        action: Action [B, action_dim]
        next_state: Next state [B, state_dim]
        field_width: Field width
        field_height: Field height

    Returns:
        Reward [B]
    """
    B = state.shape[0]

    # Denormalize ball positions
    ball_pos = state[:, :2] * torch.tensor([field_width, field_height]).to(state.device)
    next_ball_pos = next_state[:, :2] * torch.tensor([field_width, field_height]).to(state.device)

    # Progress toward opponent goal (assume attacking from left to right)
    ball_progress = next_ball_pos[:, 0] - ball_pos[:, 0]
    progress_reward = ball_progress / field_width

    # Penalty for going backward
    progress_reward = torch.clamp(progress_reward, -1, 1)

    # Shot reward (if action type is shoot)
    action_type = action[:, 0].round().long()
    is_shot = (action_type == 1).float()

    # Distance to goal (assuming goal at right side)
    goal_x = field_width
    goal_y = field_height / 2
    dist_to_goal = torch.sqrt(
        (next_ball_pos[:, 0] - goal_x)**2 +
        (next_ball_pos[:, 1] - goal_y)**2
    )

    # Closer to goal = higher reward
    goal_reward = (field_width - dist_to_goal) / field_width * is_shot

    return progress_reward + goal_reward


def evaluate_policy_evaluator(
    model: PolicyEvaluator,
    test_dataset: CounterfactualDataset,
    device: str = "cuda"
) -> Dict[str, float]:
    """Evaluate the policy evaluator.

    Args:
        model: Trained policy evaluator
        test_dataset: Test dataset
        device: Device to use

    Returns:
        Evaluation metrics
    """
    model.eval()
    model = model.to(device)

    dataloader = DataLoader(test_dataset, batch_size=32)

    value_errors = []
    risk_errors = []
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            states = batch['state'].to(device)
            actions = batch['action'].to(device)
            rewards = batch['reward'].to(device)

            # Evaluate action
            value_pred, risk_pred = model(states, actions)

            # Use reward as proxy for value
            value_errors.append(F.mse_loss(value_pred, rewards).item())

            total_loss += value_errors[-1]

    metrics = {
        'loss': total_loss / len(dataloader),
        'value_mse': np.mean(value_errors),
    }

    return metrics
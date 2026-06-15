"""
Tests for the world model.
"""

import pytest
import torch
import numpy as np

from src.world_model import (
    DiffusionWorldModel,
    WorldModelConfig,
    GaussianDiffusion,
    SoccerActionSpace
)


def test_diffusion_model_creation():
    """Test that the diffusion model can be created."""
    config = WorldModelConfig(device="cpu")
    model = DiffusionWorldModel(config)

    assert model is not None
    assert model.config.state_dim == 44
    assert model.config.action_dim == 5


def test_diffusion_forward():
    """Test forward pass of diffusion model."""
    config = WorldModelConfig(device="cpu")
    model = DiffusionWorldModel(config)
    model.eval()

    state = torch.randn(1, 44)
    action = torch.randn(1, 5)
    timestep = torch.tensor([500])

    noise_pred = model(state, action, timestep)

    assert noise_pred.shape == (1, 44)


def test_next_state_prediction():
    """Test next state prediction."""
    config = WorldModelConfig(device="cpu")
    model = DiffusionWorldModel(config)
    model.eval()

    state = torch.randn(1, 44)
    action = torch.randn(1, 5)

    next_state = model.predict_next_state(state, action, num_inference_steps=10)

    assert next_state.shape == (1, 44)


def test_action_space():
    """Test action space sampling."""
    action_space = SoccerActionSpace()

    action = action_space.sample()
    assert action.shape == (6,)  # [type, target_x, target_y, power, angle, height]
    assert action_space.action_space.action_dim == 6


def test_trajectory_sampling():
    """Test trajectory sampling."""
    config = WorldModelConfig(device="cpu")
    model = DiffusionWorldModel(config)
    model.eval()

    initial_state = torch.randn(44)
    actions = [torch.randn(5) for _ in range(5)]

    trajectory = model.sample_trajectory(initial_state, actions, horizon=5)

    assert len(trajectory) == 6  # Initial + 5 steps
    assert all(state.shape == (44,) for state in trajectory)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
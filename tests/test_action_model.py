"""
Tests for the action model.
"""

import pytest
import torch

from src.action_model import (
    PolicyEvaluator,
    PolicyConfig,
    ReplayBuffer,
    CounterfactualDataset
)


def test_policy_evaluator_creation():
    """Test that the policy evaluator can be created."""
    config = PolicyConfig(device="cpu")
    model = PolicyEvaluator(config)

    assert model is not None


def test_policy_evaluator_forward():
    """Test forward pass of policy evaluator."""
    config = PolicyConfig(device="cpu")
    model = PolicyEvaluator(config)
    model.eval()

    state = torch.randn(1, 44)
    action = torch.randn(1, 5)

    value, risk = model(state, action)

    assert value.shape == (1,)
    assert risk.shape == (1,)
    assert value.item() >= 0 and value.item() <= 1
    assert risk.item() >= 0 and risk.item() <= 1


def test_replay_buffer():
    """Test replay buffer."""
    buffer = ReplayBuffer(capacity=100, state_dim=44, action_dim=5)

    state = torch.randn(44).numpy()
    action = torch.randn(5).numpy()
    next_state = torch.randn(44).numpy()

    buffer.add(state, action, next_state, reward=1.0, done=False)

    assert buffer.size == 1

    batch = buffer.sample(batch_size=1)

    assert 'states' in batch
    assert 'actions' in batch
    assert 'next_states' in batch


def test_action_ranking():
    """Test action ranking."""
    config = PolicyConfig(device="cpu")
    model = PolicyEvaluator(config)
    model.eval()

    state = torch.randn(44)
    actions = torch.randn(10, 5)

    rankings = model.get_action_rankings(state, actions)

    assert len(rankings) == 10
    assert all(r[0] >= 0 for r in rankings)  # values >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
"""
World model module for the Soccer WAM system.

Provides diffusion-based world modeling for predicting game state transitions.
"""

from .diffusion_world import (
    DiffusionWorldModel,
    WorldModelConfig,
    GaussianDiffusion,
    EnsembleWorldModel
)
from .action_space import (
    SoccerActionSpace,
    ActionRange,
    ActionDimension,
    default_action_space,
    sample_action
)
from .backbone import (
    DiT,
    DiT3D,
    GraphTransformerEncoder,
    ValueHead,
    MultiHeadAttention,
    MLP,
    create_backbone
)
from .training import (
    WorldModelDataset,
    WorldModelTrainer,
    TrainingConfig,
    train_world_model,
    evaluate_world_model,
    create_dataloader
)

__all__ = [
    # Diffusion world model
    'DiffusionWorldModel',
    'WorldModelConfig',
    'GaussianDiffusion',
    'EnsembleWorldModel',

    # Action space
    'SoccerActionSpace',
    'ActionRange',
    'ActionDimension',
    'default_action_space',
    'sample_action',

    # Backbones
    'DiT',
    'DiT3D',
    'GraphTransformerEncoder',
    'ValueHead',
    'MultiHeadAttention',
    'MLP',
    'create_backbone',

    # Training
    'WorldModelDataset',
    'WorldModelTrainer',
    'TrainingConfig',
    'train_world_model',
    'evaluate_world_model',
    'create_dataloader',
]
"""
Soccer WAM - World-Action Model for Soccer Analysis.

A system for post-match soccer analysis using diffusion-based world models
and counterfactual reasoning.
"""

__version__ = "0.1.0"

from .data import *
from .world_model import *
from .action_model import *
from .counterfactual import *
from .analysis import *
from .visualization import *

__all__ = [
    # Data
    'GameState', 'PlayerState', 'BallState', 'Team', 'MatchData',
    'Action', 'ActionType', 'PlayerRole',

    # World Model
    'DiffusionWorldModel', 'WorldModelConfig',

    # Action Model
    'PolicyEvaluator', 'PolicyConfig',

    # Counterfactual
    'CounterfactualEngine', 'MatchAnalysis', 'KeyMoment',

    # Analysis
    'MatchReport', 'generate_post_match_report',

    # Visualization
    'draw_minimap', 'draw_action_comparison',
]
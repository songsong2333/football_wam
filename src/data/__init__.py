"""
Data module for the Soccer WAM system.

Provides unified access to data loading and preprocessing functionality.
"""

from .schemas import (
    GameState, PlayerState, BallState, Team, MatchData,
    Action, ActionType, PlayerRole,
    FIELD_WIDTH, FIELD_HEIGHT, GOAL_WIDTH, GOAL_HEIGHT,
    is_in_goal_area, is_in_penalty_area,
    distance_to_goal, angle_to_goal,
    normalize_position, denormalize_position
)
from .soccer_net_downloader import SoccerNetDownloader, SoccerNetLoader, load_soccernet_match, load_soccernet_batch
from .statsbomb_loader import StatsBombLoader, load_statsbomb_match
from .preprocessor import DataPreprocessor, create_training_samples

__all__ = [
    # Schemas
    'GameState', 'PlayerState', 'BallState', 'Team', 'MatchData',
    'Action', 'ActionType', 'PlayerRole',
    'FIELD_WIDTH', 'FIELD_HEIGHT', 'GOAL_WIDTH', 'GOAL_HEIGHT',
    'is_in_goal_area', 'is_in_penalty_area',
    'distance_to_goal', 'angle_to_goal',
    'normalize_position', 'denormalize_position',

    # Loaders
    'SoccerNetDownloader', 'SoccerNetLoader', 'load_soccernet_match', 'load_soccernet_batch',
    'StatsBombLoader', 'load_statsbomb_match',

    # Preprocessor
    'DataPreprocessor', 'create_training_samples',
]
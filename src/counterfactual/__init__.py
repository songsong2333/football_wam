"""
Counterfactual reasoning module for the Soccer WAM system.

Provides counterfactual analysis, key moment detection, and search algorithms.
"""

from .engine import (
    CounterfactualEngine,
    ActionEvaluation,
    CounterfactualResult
)
from .key_moment import (
    KeyMoment,
    KeyMomentDetector,
    MatchAnalysis,
    identify_key_moments,
    analyze_match,
    find_game_changing_moments
)
from .search import (
    SearchNode,
    MCTS,
    BeamSearch,
    estimate_future_value_with_search
)

__all__ = [
    # Engine
    'CounterfactualEngine',
    'ActionEvaluation',
    'CounterfactualResult',

    # Key moment detection
    'KeyMoment',
    'KeyMomentDetector',
    'MatchAnalysis',
    'identify_key_moments',
    'analyze_match',
    'find_game_changing_moments',

    # Search algorithms
    'SearchNode',
    'MCTS',
    'BeamSearch',
    'estimate_future_value_with_search',
]
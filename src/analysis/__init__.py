"""
Analysis module for the Soccer WAM system.

Provides report generation, metrics calculation, and explanation generation.
"""

from .report import (
    MatchReport,
    PlayerEvaluation,
    TacticalInsight,
    xGAnalysis,
    generate_post_match_report,
    summarize_match,
    analyze_possession,
    analyze_momentum,
    evaluate_players,
    generate_tactical_insights,
    compute_xg_analysis
)
from .metrics import (
    calculate_xg,
    calculate_xt,
    calculate_regret,
    calculate_action_value,
    calculate_action_risk,
    calculate_pass_success_probability,
    calculate_defensive_pressure,
    calculate_space_creation,
    calculate_line_breaking,
    calculate_through_ball_rating,
    AdvancedMetrics
)
from .explanation import (
    ExplanationGenerator,
    generate_explanation
)

__all__ = [
    # Report
    'MatchReport',
    'PlayerEvaluation',
    'TacticalInsight',
    'xGAnalysis',
    'generate_post_match_report',
    'summarize_match',
    'analyze_possession',
    'analyze_momentum',
    'evaluate_players',
    'generate_tactical_insights',
    'compute_xg_analysis',

    # Metrics
    'calculate_xg',
    'calculate_xt',
    'calculate_regret',
    'calculate_action_value',
    'calculate_action_risk',
    'calculate_pass_success_probability',
    'calculate_defensive_pressure',
    'calculate_space_creation',
    'calculate_line_breaking',
    'calculate_through_ball_rating',
    'AdvancedMetrics',

    # Explanation
    'ExplanationGenerator',
    'generate_explanation',
]
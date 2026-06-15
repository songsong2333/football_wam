"""
Action model module for the Soccer WAM system.

Provides policy evaluation, value learning, and risk estimation.
"""

from .policy_evaluator import (
    PolicyEvaluator,
    EnsemblePolicyEvaluator,
    StateEncoder,
    ActionEncoder,
    PolicyConfig,
    create_policy_evaluator
)
from .value_learning import (
    ReplayBuffer,
    CounterfactualDataset,
    train_policy_evaluator,
    compute_target_value,
    compute_immediate_reward,
    evaluate_policy_evaluator,
    sample_alternative_actions
)
from .risk_estimation import (
    RiskAnalysis,
    RiskEstimator,
    ActionRiskComparison,
    estimate_action_uncertainty,
    compute_risk_adjusted_value
)

__all__ = [
    # Policy evaluator
    'PolicyEvaluator',
    'EnsemblePolicyEvaluator',
    'StateEncoder',
    'ActionEncoder',
    'PolicyConfig',
    'create_policy_evaluator',

    # Value learning
    'ReplayBuffer',
    'CounterfactualDataset',
    'train_policy_evaluator',
    'compute_target_value',
    'compute_immediate_reward',
    'evaluate_policy_evaluator',
    'sample_alternative_actions',

    # Risk estimation
    'RiskAnalysis',
    'RiskEstimator',
    'ActionRiskComparison',
    'estimate_action_uncertainty',
    'compute_risk_adjusted_value',
]
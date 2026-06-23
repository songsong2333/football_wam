"""
Soccer WAM - World-Action Model for Soccer Analysis.

A system for post-match soccer analysis using diffusion-based world models
and counterfactual reasoning.
"""

__version__ = "0.1.0"

# Lazy imports (PEP 562): submodules are only imported when their names are
# actually accessed. This keeps `import src.data.cosmos_fd_exporter` from
# dragging in torch / diffusers / the whole world_model + cosmos3_adapter stack.
# Eager `from .X import *` below previously forced the entire heavy dependency
# chain on any submodule import.

# Map each public name -> the submodule that defines it.
_SUBMODULES = {
    # Data
    "GameState": "src.data",
    "PlayerState": "src.data",
    "BallState": "src.data",
    "Team": "src.data",
    "MatchData": "src.data",
    "Action": "src.data",
    "ActionType": "src.data",
    "PlayerRole": "src.data",
    # World Model
    "DiffusionWorldModel": "src.world_model",
    "WorldModelConfig": "src.world_model",
    # Action Model
    "PolicyEvaluator": "src.action_model",
    "PolicyConfig": "src.action_model",
    # Counterfactual
    "CounterfactualEngine": "src.counterfactual",
    "MatchAnalysis": "src.counterfactual",
    "KeyMoment": "src.counterfactual",
    # Analysis
    "MatchReport": "src.analysis",
    "generate_post_match_report": "src.analysis",
    # Visualization
    "draw_minimap": "src.visualization",
    "draw_action_comparison": "src.visualization",
}

__all__ = list(_SUBMODULES.keys())


def __getattr__(name):
    if name in _SUBMODULES:
        import importlib
        mod = importlib.import_module(_SUBMODULES[name])
        value = getattr(mod, name)
        globals()[name] = value  # cache for subsequent access
        return value
    raise AttributeError(f"module 'src' has no attribute {name!r}")

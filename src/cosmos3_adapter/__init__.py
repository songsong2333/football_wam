"""
Cosmos3 adapter module for the Soccer WAM system.

Adapts the pre-trained Cosmos3-Nano-Policy-DROID model for soccer
state prediction by replacing visual inputs with numerical state tokens.
"""

from .state_encoder import StateEncoder, StateDecoder, ActionAdapter, SoccerCosmos3Model
from .config import Cosmos3AdapterConfig

__all__ = [
    'StateEncoder',
    'StateDecoder',
    'ActionAdapter',
    'SoccerCosmos3Model',
    'Cosmos3AdapterConfig',
]

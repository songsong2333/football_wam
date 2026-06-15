"""
Action space definitions for the Soccer WAM system.

This module defines the action space for soccer players, including
action types, parameter ranges, and sampling utilities.
"""

from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional, Callable
from enum import Enum
import numpy as np
import torch

from ..data.schemas import ActionType, FIELD_WIDTH, FIELD_HEIGHT


class ActionSpaceType(Enum):
    """Types of action spaces."""
    DISCRETE = "discrete"
    CONTINUOUS = "continuous"
    HYBRID = "hybrid"


@dataclass
class ActionRange:
    """Defines valid range for an action parameter."""
    min: float
    max: float
    dtype: type = float

    def __post_init__(self):
        if self.min >= self.max:
            raise ValueError(f"Invalid range: min ({self.min}) must be less than max ({self.max})")

    @property
    def size(self) -> float:
        return self.max - self.min

    def sample(self) -> float:
        """Sample a value uniformly from this range."""
        return np.random.uniform(self.min, self.max)

    def normalize(self, value: float) -> float:
        """Normalize a value to [0, 1]."""
        return (value - self.min) / self.size

    def denormalize(self, value: float) -> float:
        """Denormalize a value from [0, 1] to range."""
        return value * self.size + self.min

    def clip(self, value: float) -> float:
        """Clip value to range."""
        return np.clip(value, self.min, self.max)


@dataclass
class ActionDimension:
    """A single dimension of an action."""
    name: str
    range: ActionRange
    size: int = 1  # For vector dimensions


class SoccerActionSpace:
    """Action space for soccer players.

    Supports continuous action spaces suitable for diffusion models.
    """

    # Standard action types
    ACTION_TYPES = [
        ActionType.PASS,
        ActionType.SHOOT,
        ActionType.DRIBBLE,
        ActionType.TACKLE,
        ActionType.CROSS,
        ActionType.CLEARANCE,
    ]

    def __init__(self, field_width: float = FIELD_WIDTH, field_height: float = FIELD_HEIGHT):
        """Initialize the action space.

        Args:
            field_width: Field width in meters
            field_height: Field height in meters
        """
        self.field_width = field_width
        self.field_height = field_height

        # Define action dimensions
        self.dimensions = self._define_dimensions()

        # Calculate total dimension
        self.dim = sum(d.size for d in self.dimensions)

        # Action type to index mapping
        self.action_type_to_idx = {at: i for i, at in enumerate(self.ACTION_TYPES)}

    def _define_dimensions(self) -> List[ActionDimension]:
        """Define the dimensions of the action space.

        Returns:
            List of action dimensions
        """
        return [
            # Action type (one-hot encoded)
            ActionDimension('type', ActionRange(0, len(self.ACTION_TYPES) - 1, int)),

            # Target position (x, y)
            ActionDimension('target_x', ActionRange(0, self.field_width)),
            ActionDimension('target_y', ActionRange(0, self.field_height)),

            # Parameters
            ActionDimension('power', ActionRange(0, 100)),
            ActionDimension('angle', ActionRange(-np.pi, np.pi)),
            ActionDimension('height', ActionRange(0, 10)),
        ]

    def sample(self, action_type: Optional[ActionType] = None) -> np.ndarray:
        """Sample a random action from the space.

        Args:
            action_type: Specific action type to sample, or None for random

        Returns:
            Action vector
        """
        action = np.zeros(self.dim)

        # Sample action type
        if action_type is None:
            type_idx = np.random.randint(0, len(self.ACTION_TYPES))
        else:
            type_idx = self.action_type_to_idx[action_type]

        action[0] = type_idx

        # Sample other dimensions
        idx = 1
        for dim in self.dimensions[1:]:
            action[idx] = dim.range.sample()
            idx += dim.size

        return action

    def encode(self, action_type: ActionType, target_pos: Tuple[float, float],
               power: float = 50.0, angle: float = 0.0, height: float = 0.0) -> np.ndarray:
        """Encode action parameters to vector.

        Args:
            action_type: Type of action
            target_pos: Target position (x, y)
            power: Action power [0, 100]
            angle: Action angle in radians
            height: Height parameter for aerial balls

        Returns:
            Action vector
        """
        action = np.zeros(self.dim)
        action[0] = self.action_type_to_idx[action_type]
        action[1] = target_pos[0]
        action[2] = target_pos[1]
        action[3] = power
        action[4] = angle
        action[5] = height
        return action

    def decode(self, action: np.ndarray) -> Dict:
        """Decode action vector to parameters.

        Args:
            action: Action vector

        Returns:
            Dictionary of action parameters
        """
        type_idx = int(np.clip(action[0], 0, len(self.ACTION_TYPES) - 1))
        action_type = self.ACTION_TYPES[type_idx]

        target_pos = (
            np.clip(action[1], 0, self.field_width),
            np.clip(action[2], 0, self.field_height)
        )
        power = np.clip(action[3], 0, 100)
        angle = np.clip(action[4], -np.pi, np.pi)
        height = np.clip(action[5], 0, 10)

        return {
            'type': action_type,
            'target_position': target_pos,
            'power': power,
            'angle': angle,
            'height': height
        }

    def generate_possible_actions(
        self,
        player_position: Tuple[float, float],
        ball_position: Tuple[float, float],
        team_attacking: bool,
        num_samples: int = 20
    ) -> np.ndarray:
        """Generate possible actions from a given state.

        Args:
            player_position: Current player position
            ball_position: Current ball position
            team_attacking: Whether the player's team is attacking
            num_samples: Number of actions to generate

        Returns:
            Array of possible action vectors
        """
        actions = []

        for _ in range(num_samples):
            # Choose action type based on context
            if team_attacking:
                weights = [0.5, 0.2, 0.2, 0.05, 0.05]  # More passes, fewer tackles
                action_types = [ActionType.PASS, ActionType.SHOOT, ActionType.DRIBBLE,
                               ActionType.CROSS, ActionType.CLEARANCE]
            else:
                weights = [0.3, 0.05, 0.1, 0.4, 0.15]  # More tackles when defending
                action_types = [ActionType.PASS, ActionType.SHOOT, ActionType.DRIBBLE,
                               ActionType.TACKLE, ActionType.CLEARANCE]

            action_type = np.random.choice(action_types, p=weights)

            # Generate target position based on action type
            if action_type == ActionType.SHOOT:
                # Shoot towards goal
                target_pos = self._sample_shot_target(player_position)
            elif action_type == ActionType.PASS:
                # Pass to teammate area
                target_pos = self._sample_pass_target(player_position)
            elif action_type == ActionType.CROSS:
                # Cross into penalty area
                target_pos = self._sample_cross_target(player_position)
            else:
                # Random nearby position
                target_pos = self._sample_nearby_target(player_position)

            # Generate other parameters
            power = np.random.uniform(30, 90)
            angle = np.arctan2(
                target_pos[1] - player_position[1],
                target_pos[0] - player_position[0]
            )
            height = np.random.choice([0, np.random.uniform(1, 5)],
                                      p=[0.7, 0.3]) if action_type in [ActionType.PASS, ActionType.SHOOT] else 0

            action = self.encode(action_type, target_pos, power, angle, height)
            actions.append(action)

        return np.array(actions)

    def _sample_shot_target(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """Sample a target position for shooting.

        Args:
            position: Player position

        Returns:
            Target position in goal area
        """
        # Goal position at field end
        goal_x = self.field_width
        goal_y = self.field_height / 2
        goal_width = 7.32

        # Add some randomness for aiming
        target_x = goal_x
        target_y = goal_y + np.random.normal(0, goal_width / 4)
        target_y = np.clip(target_y, goal_y - goal_width, goal_y + goal_width)

        return (target_x, target_y)

    def _sample_pass_target(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """Sample a target position for passing.

        Args:
            position: Player position

        Returns:
            Target position
        """
        # Pass forward and slightly lateral
        forward_distance = np.random.uniform(5, 25)
        lateral_distance = np.random.uniform(-15, 15)

        target_x = position[0] + forward_distance
        target_y = position[1] + lateral_distance

        target_x = np.clip(target_x, 0, self.field_width)
        target_y = np.clip(target_y, 0, self.field_height)

        return (target_x, target_y)

    def _sample_cross_target(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """Sample a target position for crossing.

        Args:
            position: Player position

        Returns:
            Target position in penalty area
        """
        # Cross into penalty area
        target_x = np.random.uniform(self.field_width - 20, self.field_width)
        target_y = np.random.uniform(
            self.field_height / 2 - 15,
            self.field_height / 2 + 15
        )

        return (target_x, target_y)

    def _sample_nearby_target(self, position: Tuple[float, float]) -> Tuple[float, float]:
        """Sample a nearby target position (for dribbling, tackling).

        Args:
            position: Player position

        Returns:
            Nearby target position
        """
        distance = np.random.uniform(1, 5)
        angle = np.random.uniform(0, 2 * np.pi)

        target_x = position[0] + distance * np.cos(angle)
        target_y = position[1] + distance * np.sin(angle)

        target_x = np.clip(target_x, 0, self.field_width)
        target_y = np.clip(target_y, 0, self.field_height)

        return (target_x, target_y)

    def normalize(self, action: np.ndarray) -> np.ndarray:
        """Normalize action to [0, 1] range.

        Args:
            action: Action vector

        Returns:
            Normalized action vector
        """
        normalized = np.zeros_like(action)

        idx = 0
        for dim in self.dimensions:
            if dim.name == 'type':
                # Keep type as is (or one-hot)
                normalized[idx] = action[idx]
            else:
                normalized[idx] = dim.range.normalize(action[idx])
            idx += dim.size

        return normalized

    def denormalize(self, action: np.ndarray) -> np.ndarray:
        """Denormalize action from [0, 1] range.

        Args:
            action: Normalized action vector

        Returns:
            Denormalized action vector
        """
        denormalized = np.zeros_like(action)

        idx = 0
        for dim in self.dimensions:
            if dim.name != 'type':
                denormalized[idx] = dim.range.denormalize(action[idx])
            else:
                denormalized[idx] = action[idx]
            idx += dim.size

        return denormalized

    def get_action_mask(self, state: Dict, player_id: str) -> torch.Tensor:
        """Get action mask for invalid actions.

        Args:
            state: Current game state
            player_id: Player ID

        Returns:
            Boolean mask (True = valid action)
        """
        # This would be implemented based on game rules
        # For now, return all True (all actions valid)
        return torch.ones(self.dim, dtype=torch.bool)


# Global action space instance
default_action_space = SoccerActionSpace()


def sample_action(state: Dict, player_id: str, action_space: Optional[SoccerActionSpace] = None) -> np.ndarray:
    """Sample a valid action for a player in a given state.

    Args:
        state: Current game state
        player_id: Player ID
        action_space: Action space to use

    Returns:
        Action vector
    """
    if action_space is None:
        action_space = default_action_space

    # Extract player position and other context
    # This would be expanded with actual state parsing
    player_pos = state.get('player_position', (52.5, 34.0))
    ball_pos = state.get('ball_position', (52.5, 34.0))
    team_attacking = state.get('team_attacking', True)

    # Generate possible actions
    possible_actions = action_space.generate_possible_actions(
        player_pos, ball_pos, team_attacking, num_samples=1
    )

    return possible_actions[0]
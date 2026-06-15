"""
Data schemas for the Soccer WAM system.

Defines the core data structures used throughout the system:
- GameState: Complete match state at a timestamp
- PlayerState: Individual player state
- Action: Action definitions
- MatchData: Container for match information
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime
import numpy as np


class Team(Enum):
    """Team enumeration."""
    HOME = "home"
    AWAY = "away"
    NEUTRAL = "neutral"


class ActionType(Enum):
    """Action types in soccer."""
    PASS = "pass"
    SHOOT = "shoot"
    DRIBBLE = "dribble"
    TACKLE = "tackle"
    CROSS = "cross"
    INTERCEPTION = "interception"
    CLEARANCE = "clearance"
    SAVE = "save"
    FOUL = "foul"
    CARD = "card"
    SUBSTITUTION = "substitution"


class PlayerRole(Enum):
    """Player position roles."""
    GK = "goalkeeper"      # Goalkeeper
    CB = "center_back"     # Center Back
    LB = "left_back"       # Left Back
    RB = "right_back"      # Right Back
    CDM = "center_defensive_mid"  # CDM
    CM = "center_mid"      # Center Midfielder
    LM = "left_mid"        # Left Midfielder
    RM = "right_mid"       # Right Midfielder
    LW = "left_wing"       # Left Winger
    RW = "right_wing"      # Right Winger
    ST = "striker"         # Striker
    CF = "center_forward"  # Center Forward
    CAM = "center_attacking_mid"  # CAM


@dataclass
class PlayerState:
    """State of a single player at a timestamp.

    Attributes:
        player_id: Unique identifier for the player
        team: Which team the player belongs to
        position: (x, y) coordinates in meters, range [0, 105] × [0, 68]
        velocity: (vx, vy) velocity vector in m/s
        stamina: Stamina level [0, 100]
        role: Player's tactical role
        jersey_number: Jersey number
        is_on_field: Whether player is currently on the field
    """
    player_id: str
    team: Team
    position: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    stamina: float = 100.0
    role: Optional[PlayerRole] = None
    jersey_number: int = 0
    is_on_field: bool = True

    @property
    def speed(self) -> float:
        """Get the speed of the player (magnitude of velocity)."""
        return np.sqrt(self.velocity[0]**2 + self.velocity[1]**2)

    @property
    def position_array(self) -> np.ndarray:
        """Position as numpy array."""
        return np.array(self.position)

    @property
    def velocity_array(self) -> np.ndarray:
        """Velocity as numpy array."""
        return np.array(self.velocity)


@dataclass
class BallState:
    """State of the ball at a timestamp.

    Attributes:
        position: (x, y) coordinates in meters
        velocity: (vx, vy) velocity vector in m/s
        z: Height in meters (optional, for aerial balls)
        vz: Vertical velocity (optional)
        is_in_play: Whether ball is in active play
    """
    position: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    z: float = 0.0
    vz: float = 0.0
    is_in_play: bool = True

    @property
    def speed(self) -> float:
        """Get the speed of the ball."""
        return np.sqrt(self.velocity[0]**2 + self.velocity[1]**2)

    @property
    def is_aerial(self) -> bool:
        """Check if ball is in the air."""
        return self.z > 0.5


@dataclass
class Action:
    """Action definition.

    Attributes:
        action_type: Type of action (PASS, SHOOT, etc.)
        actor_id: ID of the player performing the action
        target_position: Target position on the field
        target_player_id: ID of target player (for passes)
        parameters: Additional parameters (power, angle, etc.)
        start_time: Timestamp when action started
        end_time: Timestamp when action ended
        successful: Whether the action was successful
    """
    action_type: ActionType
    actor_id: str
    target_position: Optional[Tuple[float, float]] = None
    target_player_id: Optional[str] = None
    parameters: Dict = field(default_factory=dict)
    start_time: float = 0.0
    end_time: float = 0.0
    successful: bool = True

    def __post_init__(self):
        """Validate action parameters."""
        if self.action_type == ActionType.PASS and self.target_player_id is None and self.target_position is None:
            raise ValueError("PASS action must have either target_player_id or target_position")

    @property
    def power(self) -> float:
        """Get action power if available."""
        return self.parameters.get("power", 50.0)

    @property
    def angle(self) -> float:
        """Get action angle if available."""
        return self.parameters.get("angle", 0.0)

    @property
    def duration(self) -> float:
        """Get action duration."""
        return self.end_time - self.start_time


@dataclass
class GameState:
    """Complete game state at a timestamp.

    Attributes:
        timestamp: Match timestamp in seconds
        ball: Ball state
        players: List of all player states
        possession: Team currently in possession
        period: Match period (1st half, 2nd half, etc.)
        score: Current score (home, away)
        frame_id: Frame identifier for reference
    """
    timestamp: float
    ball: BallState
    players: List[PlayerState]
    possession: Team
    period: int = 1
    score: Tuple[int, int] = (0, 0)
    frame_id: int = 0

    @property
    def home_players(self) -> List[PlayerState]:
        """Get home team players."""
        return [p for p in self.players if p.team == Team.HOME and p.is_on_field]

    @property
    def away_players(self) -> List[PlayerState]:
        """Get away team players."""
        return [p for p in self.players if p.team == Team.AWAY and p.is_on_field]

    @property
    def active_players(self) -> List[PlayerState]:
        """Get all active (on-field) players."""
        return [p for p in self.players if p.is_on_field]

    def get_player(self, player_id: str) -> Optional[PlayerState]:
        """Get player by ID."""
        for player in self.players:
            if player.player_id == player_id:
                return player
        return None

    def get_teammates(self, player_id: str) -> List[PlayerState]:
        """Get teammates of a player."""
        player = self.get_player(player_id)
        if player is None:
            return []
        return [p for p in self.players if p.team == player.team and p.player_id != player_id and p.is_on_field]

    def get_opponents(self, player_id: str) -> List[PlayerState]:
        """Get opponents of a player."""
        player = self.get_player(player_id)
        if player is None:
            return []
        return [p for p in self.players if p.team != player.team and p.is_on_field]

    @property
    def player_positions(self) -> Dict[str, np.ndarray]:
        """Dictionary of player ID to positions."""
        return {p.player_id: p.position_array for p in self.active_players}

    @property
    def ball_position(self) -> np.ndarray:
        """Ball position as numpy array."""
        return np.array(self.ball.position)


@dataclass
class MatchData:
    """Container for match data.

    Attributes:
        match_id: Unique match identifier
        date: Match date
        home_team: Home team name
        away_team: Away team name
        final_score: Final score (home, away)
        states: List of game states over time
        actions: List of actions performed
        events: Raw event data
        metadata: Additional match metadata
    """
    match_id: str
    date: datetime
    home_team: str
    away_team: str
    final_score: Tuple[int, int]
    states: List[GameState] = field(default_factory=list)
    actions: List[Action] = field(default_factory=list)
    events: List[Dict] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """Get match duration in seconds."""
        if self.states:
            return self.states[-1].timestamp - self.states[0].timestamp
        return 0.0

    @property
    def num_frames(self) -> int:
        """Get number of frames."""
        return len(self.states)

    def get_state_at(self, timestamp: float) -> Optional[GameState]:
        """Get state closest to given timestamp."""
        if not self.states:
            return None
        return min(self.states, key=lambda s: abs(s.timestamp - timestamp))

    def get_action_sequence(self) -> List[Tuple[GameState, Action]]:
        """Get sequence of (state, action) pairs."""
        sequence = []
        for action in self.actions:
            state = self.get_state_at(action.start_time)
            if state:
                sequence.append((state, action))
        return sequence


# Field dimensions
FIELD_WIDTH = 105.0  # meters
FIELD_HEIGHT = 68.0  # meters
GOAL_WIDTH = 7.32   # meters
GOAL_HEIGHT = 2.44  # meters

# Goal positions
GOAL_HOME_POSITION = (0, FIELD_HEIGHT / 2)
GOAL_AWAY_POSITION = (FIELD_WIDTH, FIELD_HEIGHT / 2)

# Penalty area dimensions
PENALTY_AREA_WIDTH = 16.5
PENALTY_AREA_HEIGHT = 40.3


def is_in_goal_area(position: Tuple[float, float], team: Team) -> bool:
    """Check if position is in the goal area."""
    x, y = position
    if team == Team.HOME:
        return 0 <= x <= 5.5 and (FIELD_HEIGHT/2 - 9.16) <= y <= (FIELD_HEIGHT/2 + 9.16)
    else:
        return (FIELD_WIDTH - 5.5) <= x <= FIELD_WIDTH and (FIELD_HEIGHT/2 - 9.16) <= y <= (FIELD_HEIGHT/2 + 9.16)


def is_in_penalty_area(position: Tuple[float, float], team: Team) -> bool:
    """Check if position is in the penalty area."""
    x, y = position
    if team == Team.HOME:
        return 0 <= x <= PENALTY_AREA_WIDTH and (FIELD_HEIGHT/2 - PENALTY_AREA_HEIGHT/2) <= y <= (FIELD_HEIGHT/2 + PENALTY_AREA_HEIGHT/2)
    else:
        return (FIELD_WIDTH - PENALTY_AREA_WIDTH) <= x <= FIELD_WIDTH and (FIELD_HEIGHT/2 - PENALTY_AREA_HEIGHT/2) <= y <= (FIELD_HEIGHT/2 + PENALTY_AREA_HEIGHT/2)


def distance_to_goal(position: Tuple[float, float], team: Team) -> float:
    """Calculate distance from position to goal."""
    goal_pos = GOAL_HOME_POSITION if team == Team.AWAY else GOAL_AWAY_POSITION
    return np.sqrt((position[0] - goal_pos[0])**2 + (position[1] - goal_pos[1])**2)


def angle_to_goal(position: Tuple[float, float], team: Team) -> float:
    """Calculate angle to goal center."""
    goal_pos = GOAL_HOME_POSITION if team == Team.AWAY else GOAL_AWAY_POSITION
    dx = goal_pos[0] - position[0]
    dy = goal_pos[1] - position[1]
    return np.arctan2(dy, dx)


def normalize_position(position: Tuple[float, float]) -> Tuple[float, float]:
    """Normalize position to [0, 1] range."""
    return (position[0] / FIELD_WIDTH, position[1] / FIELD_HEIGHT)


def denormalize_position(position: Tuple[float, float]) -> Tuple[float, float]:
    """Denormalize position from [0, 1] to field coordinates."""
    return (position[0] * FIELD_WIDTH, position[1] * FIELD_HEIGHT)
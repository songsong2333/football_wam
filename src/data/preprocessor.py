"""
Data preprocessor for the Soccer WAM system.

This module handles preprocessing of tracking and event data into formats
suitable for training the world model and action model.
"""

import logging
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import numpy as np
import pickle
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from .schemas import (
    GameState, PlayerState, BallState, Team, PlayerRole,
    MatchData, FIELD_WIDTH, FIELD_HEIGHT
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocessor for soccer tracking and event data."""

    def __init__(self, cache_dir: str = "data/cache"):
        """Initialize the preprocessor.

        Args:
            cache_dir: Directory for caching preprocessed data
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def preprocess_match(
        self,
        match: MatchData,
        normalize: bool = True,
        augment: bool = False,
        num_augmentations: int = 0
    ) -> List[Dict]:
        """Preprocess a single match into training samples.

        Args:
            match: Match data to preprocess
            normalize: Whether to normalize coordinates to [0, 1]
            augment: Whether to apply data augmentation
            num_augmentations: Number of augmented versions to create

        Returns:
            List of training samples (state, action, next_state, reward)
        """
        samples = []

        if not match.states:
            logger.warning(f"Match {match.match_id} has no states")
            return samples

        # Create (state, next_state) pairs
        for i in range(len(match.states) - 1):
            state = match.states[i]
            next_state = match.states[i + 1]

            # Extract features
            sample = self._extract_sample(state, next_state, normalize)

            if sample is not None:
                samples.append(sample)

        # Apply augmentation if requested
        if augment and num_augmentations > 0:
            augmented = self._augment_samples(samples, num_augmentations)
            samples.extend(augmented)

        return samples

    def _extract_sample(
        self,
        state: GameState,
        next_state: GameState,
        normalize: bool
    ) -> Optional[Dict]:
        """Extract a training sample from two consecutive states.

        Args:
            state: Current state
            next_state: Next state
            normalize: Whether to normalize coordinates

        Returns:
            Dictionary with sample data or None
        """
        # Convert state to tensor format
        state_features = self._state_to_features(state, normalize)
        next_state_features = self._state_to_features(next_state, normalize)

        # Infer action from state transition
        action = self._infer_action(state, next_state)
        action_features = self._action_to_features(action, normalize)

        # Calculate reward
        reward = self._calculate_reward(state, action, next_state)

        return {
            'state': state_features,
            'action': action_features,
            'next_state': next_state_features,
            'reward': reward,
            'done': False,
            'timestamp': state.timestamp,
            'possession': state.possession.value,
            'match_id': None  # Will be set by caller
        }

    def _state_to_features(self, state: GameState, normalize: bool) -> np.ndarray:
        """Convert game state to feature vector.

        Args:
            state: Game state
            normalize: Whether to normalize coordinates

        Returns:
            Feature vector of shape (state_dim,)
        """
        features = []

        # Ball state (x, y, vx, vy, z, vz)
        ball_pos = state.ball.position
        ball_vel = state.ball.velocity

        if normalize:
            ball_pos = (ball_pos[0] / FIELD_WIDTH, ball_pos[1] / FIELD_HEIGHT)
            ball_vel = (ball_vel[0] / 20, ball_vel[1] / 20)

        features.extend([
            ball_pos[0], ball_pos[1],
            ball_vel[0], ball_vel[1],
            state.ball.z / 10, state.ball.vz / 10
        ])

        # Player states (sorted by team)
        # Format: team, x, y, vx, vy, stamina, role_one_hot
        players = sorted(state.active_players, key=lambda p: (p.team.value, p.player_id))

        for player in players:
            pos_x, pos_y = player.position
            vel_x, vel_y = player.velocity

            if normalize:
                pos_x /= FIELD_WIDTH
                pos_y /= FIELD_HEIGHT
                vel_x /= 10
                vel_y /= 10

            # Team indicator (0 for home, 1 for away)
            team_indicator = 0 if player.team == Team.HOME else 1

            features.extend([
                team_indicator,
                pos_x, pos_y,
                vel_x, vel_y,
                player.stamina / 100
            ])

            # One-hot encode role
            role_one_hot = self._role_to_one_hot(player.role)
            features.extend(role_one_hot)

        return np.array(features, dtype=np.float32)

    def _action_to_features(self, action: Dict, normalize: bool) -> np.ndarray:
        """Convert action to feature vector.

        Args:
            action: Action dictionary
            normalize: Whether to normalize coordinates

        Returns:
            Feature vector of shape (action_dim,)
        """
        # Action features: type, target_x, target_y, power, angle
        action_type = action.get('type', 0)
        target_pos = action.get('target_position', (52.5, 34.0))
        power = action.get('power', 50.0)
        angle = action.get('angle', 0.0)

        if normalize:
            target_pos = (target_pos[0] / FIELD_WIDTH, target_pos[1] / FIELD_HEIGHT)
            power /= 100
            angle /= np.pi

        return np.array([
            float(action_type),
            target_pos[0], target_pos[1],
            power, angle
        ], dtype=np.float32)

    def _infer_action(self, state: GameState, next_state: GameState) -> Dict:
        """Infer action from state transition.

        Args:
            state: Current state
            next_state: Next state

        Returns:
            Action dictionary
        """
        # Calculate ball movement
        ball_dx = next_state.ball.position[0] - state.ball.position[0]
        ball_dy = next_state.ball.position[1] - state.ball.position[1]
        ball_distance = np.sqrt(ball_dx**2 + ball_dy**2)

        # Determine closest player to ball in next state
        ball_pos_next = np.array(next_state.ball.position)
        closest_player = min(
            next_state.active_players,
            key=lambda p: np.linalg.norm(p.position_array - ball_pos_next)
        )

        # Find previous ball holder
        ball_pos_current = np.array(state.ball.position)
        previous_holder = min(
            state.active_players,
            key=lambda p: np.linalg.norm(p.position_array - ball_pos_current)
        )

        # Determine action type
        action_type = 0  # Default: pass

        if previous_holder.player_id != closest_player.player_id:
            # Ball changed possession - likely a pass or tackle
            if previous_holder.team != closest_player.team:
                action_type = 3  # Tackle
            else:
                action_type = 0  # Pass
        elif ball_distance > 5:
            action_type = 2  # Dribble
        elif ball_distance > 2:
            action_type = 0  # Short pass

        # Calculate action parameters
        power = min(ball_distance * 5, 100)
        angle = np.arctan2(ball_dy, ball_dx)

        return {
            'type': action_type,
            'actor_id': previous_holder.player_id,
            'target_position': next_state.ball.position,
            'target_player_id': closest_player.player_id if previous_holder.player_id != closest_player.player_id else None,
            'power': power,
            'angle': angle
        }

    def _calculate_reward(self, state: GameState, action: Dict, next_state: GameState) -> float:
        """Calculate reward for a state-action-next-state transition.

        Args:
            state: Current state
            action: Action taken
            next_state: Resulting state

        Returns:
            Reward value
        """
        reward = 0.0

        # Progress toward opponent goal
        ball_progress = 0
        if state.possession == Team.HOME:
            ball_progress = next_state.ball.position[0] - state.ball.position[0]
        else:
            ball_progress = state.ball.position[0] - next_state.ball.position[0]

        reward += ball_progress / FIELD_WIDTH  # Normalize to [-1, 1]

        # Shot reward
        if action.get('type') == 4:  # Shoot
            ball_y = next_state.ball.position[1]
            goal_y = FIELD_HEIGHT / 2
            goal_width = 7.32

            # Check if shot was on target
            if abs(ball_y - goal_y) < goal_width / 2:
                if next_state.score != state.score:
                    reward += 10.0  # Goal
                else:
                    reward += 1.0  # Shot on target
            else:
                reward -= 0.5  # Shot off target

        # Tackle reward
        if action.get('type') == 3:  # Tackle
            if state.possession != next_state.possession:
                reward += 2.0  # Successful tackle
            else:
                reward -= 1.0  # Failed tackle

        return float(reward)

    def _role_to_one_hot(self, role: Optional[PlayerRole]) -> List[float]:
        """Convert role to one-hot encoding.

        Args:
            role: Player role

        Returns:
            One-hot vector
        """
        roles = list(PlayerRole)
        if role is None:
            return [0.0] * len(roles)

        one_hot = [0.0] * len(roles)
        try:
            one_hot[roles.index(role)] = 1.0
        except (ValueError, IndexError):
            pass

        return one_hot

    def _augment_samples(self, samples: List[Dict], num_augmentations: int) -> List[Dict]:
        """Apply data augmentation to samples.

        Args:
            samples: Original samples
            num_augmentations: Number of augmented versions

        Returns:
            Augmented samples
        """
        augmented = []

        for sample in samples:
            for _ in range(num_augmentations):
                aug_sample = self._augment_sample(sample)
                augmented.append(aug_sample)

        return augmented

    def _augment_sample(self, sample: Dict) -> Dict:
        """Apply augmentation to a single sample.

        Args:
            sample: Original sample

        Returns:
            Augmented sample
        """
        aug_sample = sample.copy()

        # Add small noise to positions
        state = aug_sample['state'].copy()
        next_state = aug_sample['next_state'].copy()

        # Noise parameters
        position_noise = 0.01
        velocity_noise = 0.005

        # Add noise to ball position (indices 0-1 and 6-7 in next state)
        state[0] += np.random.normal(0, position_noise)
        state[1] += np.random.normal(0, position_noise)
        next_state[0] += np.random.normal(0, position_noise)
        next_state[1] += np.random.normal(0, position_noise)

        # Add noise to player positions
        num_players = 22  # Assuming 11 vs 11
        state_dim = 6 + num_players * (2 + 5 + len(PlayerRole))

        # Skip ball features (first 6) and add noise to player positions
        for i in range(num_players):
            player_idx = 6 + i * (2 + 5 + len(PlayerRole))
            # Position (x, y)
            state[player_idx + 1] += np.random.normal(0, position_noise)
            state[player_idx + 2] += np.random.normal(0, position_noise)
            # Velocity (vx, vy)
            state[player_idx + 3] += np.random.normal(0, velocity_noise)
            state[player_idx + 4] += np.random.normal(0, velocity_noise)

            # Same for next state
            next_state[player_idx + 1] += np.random.normal(0, position_noise)
            next_state[player_idx + 2] += np.random.normal(0, position_noise)
            next_state[player_idx + 3] += np.random.normal(0, velocity_noise)
            next_state[player_idx + 4] += np.random.normal(0, velocity_noise)

        # Clip to valid range
        state = np.clip(state, 0, 1)
        next_state = np.clip(next_state, 0, 1)

        aug_sample['state'] = state
        aug_sample['next_state'] = next_state

        return aug_sample

    def preprocess_matches(
        self,
        matches: List[MatchData],
        batch_size: int = 100,
        save_path: Optional[str] = None,
        use_cache: bool = True
    ) -> List[Dict]:
        """Preprocess multiple matches.

        Args:
            matches: List of matches to preprocess
            batch_size: Number of matches to process in parallel
            save_path: Path to save preprocessed data
            use_cache: Whether to use cached data

        Returns:
            All training samples
        """
        all_samples = []

        for match in tqdm(matches, desc="Preprocessing matches"):
            # Check cache
            cache_file = self.cache_dir / f"{match.match_id}.pkl"

            if use_cache and cache_file.exists():
                with open(cache_file, 'rb') as f:
                    samples = pickle.load(f)
                all_samples.extend(samples)
                continue

            # Preprocess
            samples = self.preprocess_match(match)

            # Cache results
            with open(cache_file, 'wb') as f:
                pickle.dump(samples, f)

            all_samples.extend(samples)

        # Add match_id to samples
        match_id_map = {m.match_id: m for m in matches}
        for sample in all_samples:
            sample['match_id'] = sample.get('match_id')  # Keep as is if set

        # Save to file if requested
        if save_path:
            self._save_samples(all_samples, save_path)

        return all_samples

    def _save_samples(self, samples: List[Dict], path: str):
        """Save samples to file.

        Args:
            samples: Samples to save
            path: Save path
        """
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to arrays for efficient storage
        states = np.array([s['state'] for s in samples])
        actions = np.array([s['action'] for s in samples])
        next_states = np.array([s['next_state'] for s in samples])
        rewards = np.array([s['reward'] for s in samples])

        data = {
            'states': states,
            'actions': actions,
            'next_states': next_states,
            'rewards': rewards,
            'timestamps': [s['timestamp'] for s in samples],
            'possessions': [s['possession'] for s in samples]
        }

        np.save(save_path, data, allow_pickle=True)
        logger.info(f"Saved {len(samples)} samples to {save_path}")

    @staticmethod
    def get_state_dim(num_players: int = 22) -> int:
        """Calculate state dimension.

        Args:
            num_players: Number of players in the match

        Returns:
            State feature dimension
        """
        # Ball: 6 (x, y, vx, vy, z, vz)
        # Per player: 1 (team) + 2 (pos) + 2 (vel) + 1 (stamina) + role_one_hot
        return 6 + num_players * (1 + 2 + 2 + 1 + len(PlayerRole))

    @staticmethod
    def get_action_dim() -> int:
        """Get action dimension.

        Returns:
            Action feature dimension
        """
        # type, target_x, target_y, power, angle
        return 5


def create_training_samples(
    matches: List[MatchData],
    cache_dir: str = "data/cache",
    output_path: str = "data/processed/training_data.npy"
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create training samples from matches.

    Args:
        matches: List of matches
        cache_dir: Cache directory
        output_path: Output path for processed data

    Returns:
        Tuple of (states, actions, next_states, rewards)
    """
    preprocessor = DataPreprocessor(cache_dir)
    samples = preprocessor.preprocess_matches(matches)

    # Convert to arrays
    states = np.array([s['state'] for s in samples])
    actions = np.array([s['action'] for s in samples])
    next_states = np.array([s['next_state'] for s in samples])
    rewards = np.array([s['reward'] for s in samples])

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = {
        'states': states,
        'actions': actions,
        'next_states': next_states,
        'rewards': rewards
    }
    np.save(output_path, data, allow_pickle=True)

    logger.info(f"Created {len(samples)} training samples")
    logger.info(f"State shape: {states.shape}")
    logger.info(f"Action shape: {actions.shape}")
    logger.info(f"Saved to {output_path}")

    return states, actions, next_states, rewards
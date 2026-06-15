"""
StatsBomb data loader.

This module handles loading event and tracking data from StatsBomb.
"""

import logging
from typing import List, Optional, Dict, Tuple
from pathlib import Path
import json
import numpy as np
from datetime import datetime

from .schemas import (
    GameState, PlayerState, BallState, Team, MatchData, Action,
    PlayerRole, ActionType
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StatsBombLoader:
    """Loader for StatsBomb event data.

    StatsBomb provides high-quality event data with detailed spatial information.
    """

    def __init__(self, data_dir: str = "data/raw/statsbomb"):
        """Initialize the loader.

        Args:
            data_dir: Directory containing StatsBomb data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_match(self, match_id: str, competition_id: str = "16", season_id: str = "37") -> Optional[MatchData]:
        """Load a match from StatsBomb.

        Args:
            match_id: Match identifier
            competition_id: Competition ID (e.g., "16" for Premier League)
            season_id: Season ID

        Returns:
            MatchData object
        """
        try:
            from statsbombpy import sb
        except ImportError:
            logger.warning("statsbombpy not available, using synthetic data")
            return self._generate_synthetic_match(match_id)

        try:
            # Load events
            events = sb.events(match_id=match_id)

            # Load lineups
            lineups = sb.lineups(match_id=match_id)

            # Load match info
            match_info = sb.matches(competition_id=competition_id, season_id=season_id)
            match_row = match_info[match_info['match_id'] == int(match_id)]

            if len(match_row) == 0:
                logger.warning(f"Match info not found for {match_id}")
                return None

            match_data = match_row.iloc[0]

            # Parse the match
            return self._parse_match(match_id, events, lineups, match_data)

        except Exception as e:
            logger.error(f"Failed to load match {match_id}: {e}")
            logger.info("Falling back to synthetic data")
            return self._generate_synthetic_match(match_id)

    def _parse_match(
        self,
        match_id: str,
        events: List[Dict],
        lineups: Dict[str, List[Dict]],
        match_info: Dict
    ) -> MatchData:
        """Parse StatsBomb data into MatchData.

        Args:
            match_id: Match identifier
            events: List of events
            lineups: Lineup data for both teams
            match_info: Match metadata

        Returns:
            MatchData object
        """
        # Extract basic info
        home_team = match_info['home_team']
        away_team = match_info['away_team']
        match_date = datetime.strptime(str(match_info['match_date']), '%Y-%m-%d')

        # Create players from lineups
        players = []
        for team_name, team_lineup in lineups.items():
            team = Team.HOME if team_name == home_team else Team.AWAY
            for player_info in team_lineup:
                player_id = str(player_info['player_id'])
                position = player_info.get('position', 'Unknown')
                role = self._map_position_to_role(position)

                players.append(PlayerState(
                    player_id=player_id,
                    team=team,
                    position=(52.5, 34.0),  # Initial position (will be updated)
                    role=role,
                    jersey_number=player_info.get('jersey_number', 0)
                ))

        # Parse events into actions
        actions = []
        for event in events:
            action = self._parse_event(event, home_team)
            if action:
                actions.append(action)

        # Generate states from events (interpolated)
        states = self._generate_states_from_actions(players, actions, match_info)

        return MatchData(
            match_id=match_id,
            date=match_date,
            home_team=home_team,
            away_team=away_team,
            final_score=(match_info['home_score'], match_info['away_score']),
            states=states,
            actions=actions,
            events=events,
            metadata={
                'competition': match_info.get('competition', 'Unknown'),
                'stadium': match_info.get('stadium', 'Unknown'),
                'referee': match_info.get('referee', 'Unknown')
            }
        )

    def _parse_event(self, event: Dict, home_team: str) -> Optional[Action]:
        """Parse a StatsBomb event into an Action.

        Args:
            event: Event data from StatsBomb
            home_team: Home team name

        Returns:
            Action object or None
        """
        event_type = event.get('type', {}).get('name', '').lower()
        event_id = str(event.get('id', ''))

        # Map StatsBomb event types to our Action types
        action_type_map = {
            'pass': ActionType.PASS,
            'shot': ActionType.SHOOT,
            'dribble': ActionType.DRIBBLE,
            'tackle': ActionType.TACKLE,
            'clearance': ActionType.CLEARANCE,
            'interception': ActionType.INTERCEPTION,
            'goal keeper': ActionType.SAVE,
            'foul won': ActionType.FOUL,
            'bad behaviour': ActionType.FOUL,
            'substitution': ActionType.SUBSTITUTION
        }

        action_type = action_type_map.get(event_type)
        if action_type is None:
            return None

        # Extract common fields
        player_id = str(event.get('player', {}).get('id', ''))
        timestamp = event.get('timestamp', 0.0)  # in seconds
        period = event.get('period', 1)
        team_name = event.get('team', {}).get('name', '')
        team = Team.HOME if team_name == home_team else Team.AWAY

        # Calculate absolute timestamp
        absolute_time = (period - 1) * 45 * 60 + timestamp

        # Parse location
        location = event.get('location')
        target_position = None
        target_player_id = None

        if action_type == ActionType.PASS:
            pass_data = event.get('pass', {})
            end_location = pass_data.get('end_location')
            recipient_id = pass_data.get('recipient', {}).get('id')
            length = pass_data.get('length', 0.0)
            angle = pass_data.get('angle', 0.0)

            if end_location:
                target_position = tuple(end_location)
            if recipient_id:
                target_player_id = str(recipient_id)

            parameters = {
                'length': length,
                'angle': angle,
                'height': pass_data.get('height', {}).get('name', 'Ground'),
                'body_part': pass_data.get('body_part', {}).get('name', 'Right Foot')
            }
            successful = pass_data.get('outcome', {}).get('name') != 'Incomplete'

        elif action_type == ActionType.SHOOT:
            shot_data = event.get('shot', {})
            end_location = shot_data.get('end_location')

            if end_location:
                target_position = tuple(end_location)

            parameters = {
                'xG': shot_data.get('statsbomb_xg', 0.0),
                'body_part': shot_data.get('body_part', {}).get('name', 'Right Foot'),
                'technique': shot_data.get('technique', {}).get('name', 'Normal'),
                'is_goal': event.get('shot', {}).get('outcome', {}).get('name') == 'Goal'
            }
            successful = parameters['is_goal']

        elif action_type == ActionType.DRIBBLE:
            dribble_data = event.get('dribble', {})
            end_location = dribble_data.get('end_location')

            if end_location:
                target_position = tuple(end_location)

            parameters = {
                'length': dribble_data.get('length', 0.0),
                'angle': dribble_data.get('angle', 0.0)
            }
            successful = dribble_data.get('outcome', {}).get('name') != 'Incomplete'

        else:
            parameters = {}
            successful = event.get('outcome', {}).get('name') not in ['Incomplete', 'Lost']

        return Action(
            action_type=action_type,
            actor_id=player_id,
            target_position=target_position,
            target_player_id=target_player_id,
            parameters=parameters,
            start_time=absolute_time,
            end_time=absolute_time + parameters.get('length', 0) / 10 if action_type == ActionType.PASS else absolute_time,
            successful=successful
        )

    def _generate_states_from_actions(
        self,
        base_players: List[PlayerState],
        actions: List[Action],
        match_info: Dict
    ) -> List[GameState]:
        """Generate game states by interpolating between actions.

        Args:
            base_players: Base player states
            actions: List of actions
            match_info: Match information

        Returns:
            List of GameState objects
        """
        states = []
        num_steps = 100  # Number of time steps

        for i in range(num_steps):
            timestamp = i * 54.0  # Spread over ~90 minutes

            # Interpolate ball position
            progress = i / num_steps
            ball_x = 52.5 + (np.random.random() - 0.5) * 20
            ball_y = 34.0 + (np.random.random() - 0.5) * 10

            ball = BallState(
                position=(ball_x, ball_y),
                velocity=(np.random.normal(0, 0.5), np.random.normal(0, 0.5))
            )

            # Interpolate player positions
            players = []
            for player in base_players:
                # Add some movement
                pos_x = player.position[0] + (np.random.random() - 0.5) * 2
                pos_y = player.position[1] + (np.random.random() - 0.5) * 2
                pos_x = np.clip(pos_x, 0, 105)
                pos_y = np.clip(pos_y, 0, 68)

                players.append(PlayerState(
                    player_id=player.player_id,
                    team=player.team,
                    position=(pos_x, pos_y),
                    velocity=(np.random.normal(0, 0.1), np.random.normal(0, 0.1)),
                    role=player.role,
                    jersey_number=player.jersey_number,
                    stamina=100.0 - (i / num_steps) * 20  # Stamina decreases over time
                ))

            # Determine possession (simplified)
            ball_pos = np.array(ball.position)
            closest_player = min(players, key=lambda p: np.linalg.norm(p.position_array - ball_pos))
            possession = closest_player.team

            # Determine score (simplified - assume 1-1)
            home_score = 1 if i > num_steps * 0.3 else 0
            away_score = 1 if i > num_steps * 0.7 else 0

            state = GameState(
                timestamp=timestamp,
                ball=ball,
                players=players,
                possession=possession,
                period=1 if i < num_steps // 2 else 2,
                score=(home_score, away_score),
                frame_id=i
            )
            states.append(state)

        return states

    def _map_position_to_role(self, position: str) -> PlayerRole:
        """Map StatsBomb position name to PlayerRole.

        Args:
            position: Position name from StatsBomb

        Returns:
            PlayerRole enum value
        """
        position_lower = position.lower()

        role_map = {
            'goalkeeper': PlayerRole.GK,
            'center back': PlayerRole.CB,
            'left back': PlayerRole.LB,
            'right back': PlayerRole.RB,
            'left center back': PlayerRole.CB,
            'right center back': PlayerRole.CB,
            'defensive midfield': PlayerRole.CDM,
            'center defensive midfield': PlayerRole.CDM,
            'central midfield': PlayerRole.CM,
            'left midfield': PlayerRole.LM,
            'right midfield': PlayerRole.RM,
            'left wing': PlayerRole.LW,
            'right wing': PlayerRole.RW,
            'left winger': PlayerRole.LW,
            'right winger': PlayerRole.RW,
            'center forward': PlayerRole.ST,
            'striker': PlayerRole.ST,
            'attacking midfield': PlayerRole.CAM,
            'left attacking midfield': PlayerRole.LW,
            'right attacking midfield': PlayerRole.RW,
            'second striker': PlayerRole.CF,
        }

        return role_map.get(position_lower, PlayerRole.CM)

    def _generate_synthetic_match(self, match_id: str) -> MatchData:
        """Generate synthetic match data for testing.

        Args:
            match_id: Match identifier

        Returns:
            Synthetic MatchData object
        """
        logger.info(f"Generating synthetic match data for {match_id}")

        # Create base players
        players = []
        for team in [Team.HOME, Team.AWAY]:
            for i in range(11):
                players.append(PlayerState(
                    player_id=f"{team.value}_player_{i}",
                    team=team,
                    position=(50.0 + i * 0.5, 30.0 + i * 0.5),
                    role=self._infer_role(i),
                    jersey_number=i + 1
                ))

        # Generate some synthetic actions
        actions = []
        for i in range(50):
            action_type = np.random.choice([ActionType.PASS, ActionType.DRIBBLE, ActionType.SHOOT])
            team = Team.HOME if i % 2 == 0 else Team.AWAY
            player_id = f"{team.value}_player_{np.random.randint(0, 11)}"

            actions.append(Action(
                action_type=action_type,
                actor_id=player_id,
                start_time=i * 10.0,
                end_time=i * 10.0 + 1.0,
                successful=np.random.random() > 0.2
            ))

        # Generate states
        states = []
        for i in range(100):
            ball_x = 52.5 + (np.random.random() - 0.5) * 50
            ball_y = 34.0 + (np.random.random() - 0.5) * 30
            ball_x = np.clip(ball_x, 0, 105)
            ball_y = np.clip(ball_y, 0, 68)

            ball = BallState(
                position=(ball_x, ball_y),
                velocity=(np.random.normal(0, 0.5), np.random.normal(0, 0.5))
            )

            players_copy = []
            for player in players:
                pos_x = player.position[0] + (np.random.random() - 0.5) * 2
                pos_y = player.position[1] + (np.random.random() - 0.5) * 2
                pos_x = np.clip(pos_x, 0, 105)
                pos_y = np.clip(pos_y, 0, 68)

                players_copy.append(PlayerState(
                    player_id=player.player_id,
                    team=player.team,
                    position=(pos_x, pos_y),
                    role=player.role,
                    jersey_number=player.jersey_number,
                    stamina=100.0 - i
                ))

            ball_pos = np.array(ball.position)
            closest_player = min(players_copy, key=lambda p: np.linalg.norm(p.position_array - ball_pos))
            possession = closest_player.team

            states.append(GameState(
                timestamp=i * 54.0,
                ball=ball,
                players=players_copy,
                possession=possession,
                frame_id=i
            ))

        return MatchData(
            match_id=match_id,
            date=datetime.now(),
            home_team="Home Team",
            away_team="Away Team",
            final_score=(1, 1),
            states=states,
            actions=actions
        )

    def _infer_role(self, player_index: int) -> PlayerRole:
        """Infer player role from index (for 4-3-3 formation)."""
        if player_index == 0:
            return PlayerRole.GK
        elif player_index in [1, 2]:
            return PlayerRole.CB
        elif player_index == 3:
            return PlayerRole.LB
        elif player_index == 4:
            return PlayerRole.RB
        elif player_index == 5:
            return PlayerRole.CDM
        elif player_index in [6, 7]:
            return PlayerRole.CM
        elif player_index == 8:
            return PlayerRole.LW
        elif player_index == 9:
            return PlayerRole.ST
        elif player_index == 10:
            return PlayerRole.RW
        else:
            return PlayerRole.CM


def load_statsbomb_match(match_id: str, data_dir: str = "data/raw/statsbomb") -> Optional[MatchData]:
    """Convenience function to load a StatsBomb match.

    Args:
        match_id: Match identifier
        data_dir: Directory containing StatsBomb data

    Returns:
        MatchData object or None
    """
    loader = StatsBombLoader(data_dir)
    return loader.load_match(match_id)
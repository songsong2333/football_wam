"""
Post-match report generation for the Soccer WAM system.

This module generates comprehensive analysis reports for matches.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import json
import logging

from ..data.schemas import MatchData, GameState, Team, PlayerState
from ..counterfactual.key_moment import KeyMoment, MatchAnalysis

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PlayerEvaluation:
    """Evaluation for a single player."""
    player_id: str
    team: str
    role: str
    jersey_number: int
    total_actions: int
    average_regret: float
    best_decision_score: float
    worst_decision_score: float
    key_moments_count: int
    performance_grade: str  # A, B, C, D, F
    strengths: List[str]
    weaknesses: List[str]
    improvement_suggestions: List[str]


@dataclass
class TacticalInsight:
    """A tactical insight from the match."""
    category: str  # "attack", "defense", "transition", "set_piece"
    title: str
    description: str
    evidence: List[str]
    recommendation: str
    severity: str  # "high", "medium", "low"


@dataclass
class xGAnalysis:
    """Expected goals analysis."""
    team: str
    total_xg: float
    actual_goals: int
    shots: int
    shots_on_target: int
    big_chances: int
    xg_per_shot: float
    conversion_rate: float


@dataclass
class MatchReport:
    """Comprehensive match analysis report."""
    match_id: str
    date: str
    home_team: str
    away_team: str
    final_score: Tuple[int, int]

    # Summary
    summary: str
    possession_analysis: Dict[str, float]
    momentum: List[Tuple[float, str]]  # (timestamp, team)

    # Player evaluations
    home_player_evaluations: List[PlayerEvaluation]
    away_player_evaluations: List[PlayerEvaluation]

    # Key decisions
    key_decisions: List[KeyMoment]
    game_changing_moments: List[KeyMoment]

    # Tactical insights
    tactical_insights: List[TacticalInsight]

    # xG analysis
    home_xg: xGAnalysis
    away_xg: xGAnalysis

    # Overall statistics
    total_regret: float
    average_regret: float
    num_critical_mistakes: int

    # Metadata
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        """Convert report to dictionary."""
        return {
            'match_id': self.match_id,
            'date': self.date,
            'home_team': self.home_team,
            'away_team': self.away_team,
            'final_score': self.final_score,
            'summary': self.summary,
            'possession_analysis': self.possession_analysis,
            'home_player_evaluations': [
                self._player_eval_to_dict(pe) for pe in self.home_player_evaluations
            ],
            'away_player_evaluations': [
                self._player_eval_to_dict(pe) for pe in self.away_player_evaluations
            ],
            'key_decisions': [km.to_dict() for km in self.key_decisions],
            'game_changing_moments': [km.to_dict() for km in self.game_changing_moments],
            'tactical_insights': [self._insight_to_dict(ti) for ti in self.tactical_insights],
            'home_xg': self._xg_to_dict(self.home_xg),
            'away_xg': self._xg_to_dict(self.away_xg),
            'total_regret': self.total_regret,
            'average_regret': self.average_regret,
            'num_critical_mistakes': self.num_critical_mistakes,
            'generated_at': self.generated_at
        }

    def save(self, path: str):
        """Save report to file.

        Args:
            path: Output path
        """
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @staticmethod
    def _player_eval_to_dict(pe: PlayerEvaluation) -> Dict:
        return {
            'player_id': pe.player_id,
            'team': pe.team,
            'role': pe.role,
            'jersey_number': pe.jersey_number,
            'total_actions': pe.total_actions,
            'average_regret': pe.average_regret,
            'best_decision_score': pe.best_decision_score,
            'worst_decision_score': pe.worst_decision_score,
            'key_moments_count': pe.key_moments_count,
            'performance_grade': pe.performance_grade,
            'strengths': pe.strengths,
            'weaknesses': pe.weaknesses,
            'improvement_suggestions': pe.improvement_suggestions
        }

    @staticmethod
    def _insight_to_dict(ti: TacticalInsight) -> Dict:
        return {
            'category': ti.category,
            'title': ti.title,
            'description': ti.description,
            'evidence': ti.evidence,
            'recommendation': ti.recommendation,
            'severity': ti.severity
        }

    @staticmethod
    def _xg_to_dict(xg: xGAnalysis) -> Dict:
        return {
            'team': xg.team,
            'total_xg': xg.total_xg,
            'actual_goals': xg.actual_goals,
            'shots': xg.shots,
            'shots_on_target': xg.shots_on_target,
            'big_chances': xg.big_chances,
            'xg_per_shot': xg.xg_per_shot,
            'conversion_rate': xg.conversion_rate
        }


def generate_post_match_report(
    match: MatchData,
    analysis: MatchAnalysis
) -> MatchReport:
    """Generate a comprehensive post-match report.

    Args:
        match: Match data
        analysis: Match analysis from key moment detector

    Returns:
        Complete match report
    """
    # Generate summary
    summary = summarize_match(match, analysis)

    # Analyze possession
    possession = analyze_possession(match)

    # Analyze momentum
    momentum = analyze_momentum(match)

    # Evaluate players
    home_players = evaluate_players(match, analysis, Team.HOME)
    away_players = evaluate_players(match, analysis, Team.AWAY)

    # Get game-changing moments
    game_changing = analysis.get_top_key_moments(5)

    # Generate tactical insights
    insights = generate_tactical_insights(match, analysis)

    # xG analysis
    home_xg = compute_xg_analysis(match, Team.HOME)
    away_xg = compute_xg_analysis(match, Team.AWAY)

    # Count critical mistakes
    critical_mistakes = sum(1 for km in analysis.key_moments if km.regret > 0.5)

    return MatchReport(
        match_id=match.match_id,
        date=match.date.isoformat(),
        home_team=match.home_team,
        away_team=match.away_team,
        final_score=match.final_score,
        summary=summary,
        possession_analysis=possession,
        momentum=momentum,
        home_player_evaluations=home_players,
        away_player_evaluations=away_players,
        key_decisions=analysis.key_moments,
        game_changing_moments=game_changing,
        tactical_insights=insights,
        home_xg=home_xg,
        away_xg=away_xg,
        total_regret=analysis.total_regret,
        average_regret=analysis.average_regret,
        num_critical_mistakes=critical_mistakes
    )


def summarize_match(match: MatchData, analysis: MatchAnalysis) -> str:
    """Generate a summary of the match.

    Args:
        match: Match data
        analysis: Match analysis

    Returns:
        Match summary
    """
    score_text = f"{match.final_score[0]}-{match.final_score[1]}"

    if match.final_score[0] > match.final_score[1]:
        winner = match.home_team
    elif match.final_score[1] > match.final_score[0]:
        winner = match.away_team
    else:
        winner = None

    if winner:
        summary = f"{winner} won {score_text} against {match.away_team if winner == match.home_team else match.home_team}. "
    else:
        summary = f"The match ended in a {score_text} draw between {match.home_team} and {match.away_team}. "

    # Add decision quality info
    if analysis.average_regret < 0.2:
        summary += "Both teams made good decisions throughout the match. "
    elif analysis.average_regret < 0.4:
        summary += "Overall decision quality was moderate with some room for improvement. "
    else:
        summary += "There were several suboptimal decisions that could have changed the outcome. "

    # Add key moments
    if analysis.key_moments:
        top_moment = max(analysis.key_moments, key=lambda x: x.importance_score)
        summary += f"The most critical moment occurred at {top_moment.timestamp:.0f}s ({top_moment.category})."

    return summary


def analyze_possession(match: MatchData) -> Dict[str, float]:
    """Analyze possession statistics.

    Args:
        match: Match data

    Returns:
        Possession analysis
    """
    home_possession = 0
    total_frames = len(match.states)

    for state in match.states:
        if state.possession == Team.HOME:
            home_possession += 1

    home_percent = (home_possession / total_frames * 100) if total_frames > 0 else 50.0
    away_percent = 100.0 - home_percent

    return {
        'home': round(home_percent, 1),
        'away': round(away_percent, 1)
    }


def analyze_momentum(match: MatchData) -> List[Tuple[float, str]]:
    """Analyze momentum throughout the match.

    Args:
        match: Match data

    Returns:
        List of (timestamp, dominant_team) tuples
    """
    momentum = []
    window = 600  # 10 minutes window

    for i, state in enumerate(match.states):
        # Look at recent possession
        start_idx = max(0, i - window)
        recent_states = match.states[start_idx:i+1]

        home_count = sum(1 for s in recent_states if s.possession == Team.HOME)
        total = len(recent_states)

        if total > 0 and home_count / total > 0.6:
            momentum.append((state.timestamp, "home"))
        elif total > 0 and home_count / total < 0.4:
            momentum.append((state.timestamp, "away"))

    return momentum


def evaluate_players(
    match: MatchData,
    analysis: MatchAnalysis,
    team: Team
) -> List[PlayerEvaluation]:
    """Evaluate players for a team.

    Args:
        match: Match data
        analysis: Match analysis
        team: Team to evaluate

    Returns:
        List of player evaluations
    """
    evaluations = []

    # Get players from match
    team_players = [p for p in match.states[0].players if p.team == team]

    for player in team_players:
        # Get key moments for this player
        player_key_moments = [
            km for km in analysis.key_moments
            if km.actual_action.actor_id == player.player_id
        ]

        # Get regrets from analysis
        player_regrets = analysis.player_regrets.get(player.player_id, [])
        avg_regret = np.mean(player_regrets) if player_regrets else 0.0

        # Count total actions (simplified)
        total_actions = len(player_key_moments) + 10  # Baseline

        # Best/worst scores
        if player_regrets:
            best_score = max(player_regrets)
            worst_score = min(player_regrets)
        else:
            best_score = 0.0
            worst_score = 0.0

        # Performance grade
        if avg_regret < 0.15:
            grade = "A"
        elif avg_regret < 0.25:
            grade = "B"
        elif avg_regret < 0.4:
            grade = "C"
        elif avg_regret < 0.6:
            grade = "D"
        else:
            grade = "F"

        # Generate strengths, weaknesses, suggestions
        strengths, weaknesses, suggestions = generate_player_feedback(
            avg_regret, player_key_moments, player.role
        )

        evaluation = PlayerEvaluation(
            player_id=player.player_id,
            team=team.value,
            role=player.role.value if player.role else "Unknown",
            jersey_number=player.jersey_number,
            total_actions=total_actions,
            average_regret=avg_regret,
            best_decision_score=best_score,
            worst_decision_score=worst_score,
            key_moments_count=len(player_key_moments),
            performance_grade=grade,
            strengths=strengths,
            weaknesses=weaknesses,
            improvement_suggestions=suggestions
        )

        evaluations.append(evaluation)

    # Sort by grade (A first)
    grade_order = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4}
    evaluations.sort(key=lambda e: grade_order.get(e.performance_grade, 5))

    return evaluations


def generate_player_feedback(
    avg_regret: float,
    key_moments: List[KeyMoment],
    role: str
) -> Tuple[List[str], List[str], List[str]]:
    """Generate feedback for a player.

    Args:
        avg_regret: Average regret
        key_moments: Key moments for the player
        role: Player role

    Returns:
        Tuple of (strengths, weaknesses, suggestions)
    """
    strengths = []
    weaknesses = []
    suggestions = []

    # Decision quality
    if avg_regret < 0.2:
        strengths.append("Strong decision-making")
    elif avg_regret > 0.5:
        weaknesses.append("Poor decision-making")
        suggestions.append("Review decision patterns in critical moments")

    # Specific feedback based on key moments
    shot_moments = [km for km in key_moments if km.actual_action.action_type.value == 'shoot']
    pass_moments = [km for km in key_moments if km.actual_action.action_type.value == 'pass']

    if len(shot_moments) > 0:
        avg_shot_regret = np.mean([km.regret for km in shot_moments])
        if avg_shot_regret < 0.2:
            strengths.append("Good shot selection")
        else:
            weaknesses.append("Suboptimal shot selection")
            suggestions.append("Consider pass instead of low-probability shots")

    if len(pass_moments) > 0:
        avg_pass_regret = np.mean([km.regret for km in pass_moments])
        if avg_pass_regret < 0.2:
            strengths.append("Effective passing")
        else:
            weaknesses.append("Ineffective passing")
            suggestions.append("Improve pass selection based on pressure")

    # Role-specific feedback
    if role in ['center_back', 'left_back', 'right_back']:
        if avg_regret < 0.3:
            strengths.append("Solid defensive positioning")
        else:
            suggestions.append("Work on defensive decision-making")

    elif role in ['striker', 'center_forward', 'left_wing', 'right_wing']:
        if avg_regret < 0.3:
            strengths.append("Good attacking decisions")
        else:
            suggestions.append("Improve shot and pass selection in final third")

    return strengths, weaknesses, suggestions


def generate_tactical_insights(
    match: MatchData,
    analysis: MatchAnalysis
) -> List[TacticalInsight]:
    """Generate tactical insights.

    Args:
        match: Match data
        analysis: Match analysis

    Returns:
        List of tactical insights
    """
    insights = []

    # Analyze key moments by category
    category_counts = analysis.category_counts

    # Shot opportunities
    shot_moments = [km for km in analysis.key_moments if km.category == "shot_opportunity"]
    if shot_moments:
        avg_regret = np.mean([km.regret for km in shot_moments])
        if avg_regret > 0.3:
            insights.append(TacticalInsight(
                category="attack",
                title="Suboptimal Shot Selection",
                description=f"The team took {len(shot_moments)} shots with better alternatives available.",
                evidence=[f"Average regret in shot opportunities: {avg_regret:.2f}"],
                recommendation="Consider passing to open teammates instead of forcing shots.",
                severity="medium"
            ))

    # Turnovers
    turnover_moments = [km for km in analysis.key_moments if "turnover" in km.category]
    if turnover_moments:
        insights.append(TacticalInsight(
            category="defense",
            title="Possession Management",
            description=f"{len(turnover_moments)} costly turnovers occurred.",
            evidence=[f"Total regret from turnovers: {sum(km.regret for km in turnover_moments):.2f}"],
            recommendation="Focus on safe passing when under pressure.",
            severity="high" if sum(km.regret for km in turnover_moments) > 2.0 else "medium"
        ))

    # Transitions
    transition_moments = [km for km in analysis.key_moments if km.category == "transition"]
    if transition_moments:
        insights.append(TacticalInsight(
            category="transition",
            title="Transition Play",
            description=f"Analysis of {len(transition_moments)} transition moments.",
            evidence=[f"Average regret: {np.mean([km.regret for km in transition_moments]):.2f}"],
            recommendation="Improve speed of decision-making during transitions.",
            severity="medium"
        ))

    return insights


def compute_xg_analysis(match: MatchData, team: Team) -> xGAnalysis:
    """Compute expected goals analysis.

    Args:
        match: Match data
        team: Team to analyze

    Returns:
        xG analysis
    """
    # Get shots for the team
    shots = [a for a in match.actions if a.action_type.value == 'shoot']

    # Filter by team (simplified)
    # In real implementation, would use actor_id to determine team

    # Calculate xG (simplified - based on position)
    total_xg = 0.0
    shots_on_target = 0
    big_chances = 0

    for shot in shots:
        # Simple xG model based on distance to goal
        if shot.target_position:
            distance = np.sqrt(
                (105 - shot.target_position[0])**2 +
                (34 - shot.target_position[1])**2
            )
            xg = max(0, 1 - distance / 50) * 0.7
            total_xg += xg

            if distance < 15:
                big_chances += 1

            # Assume 60% of shots are on target (simplified)
            if np.random.random() < 0.6:
                shots_on_target += 1

    actual_goals = match.final_score[0] if team == Team.HOME else match.final_score[1]
    total_shots = len(shots)

    return xGAnalysis(
        team=team.value,
        total_xg=round(total_xg, 2),
        actual_goals=actual_goals,
        shots=total_shots,
        shots_on_target=shots_on_target,
        big_chances=big_chances,
        xg_per_shot=round(total_xg / total_shots, 3) if total_shots > 0 else 0.0,
        conversion_rate=round(actual_goals / total_shots, 3) if total_shots > 0 else 0.0
    )
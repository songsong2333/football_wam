"""
Interactive sandbox for exploring soccer decisions.

This module provides a Streamlit-based interactive interface for
exploring match states, actions, and counterfactual predictions.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from typing import Optional, Dict, List

from ..data.schemas import GameState, Team, FIELD_WIDTH, FIELD_HEIGHT
from ..counterfactual.engine import CounterfactualEngine
from ..world_model.action_space import SoccerActionSpace

# Page configuration
st.set_page_config(
    page_title="Soccer WAM Interactive Sandbox",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #1a1a1a;
    }
    h1, h2, h3 {
        color: white;
    }
    .metric-container {
        background-color: #2a2a2a;
        border: 1px solid #444;
        border-radius: 8px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)


def draw_field_plotly() -> go.Figure:
    """Create a soccer field using Plotly.

    Returns:
        Plotly figure
    """
    fig = go.Figure()

    # Field background
    fig.add_shape(type="rect", x0=0, y0=0, x1=FIELD_WIDTH, y1=FIELD_HEIGHT,
                  line=dict(color="white", width=2), fillcolor="#2d5a27")

    # Center line
    fig.add_shape(type="line", x0=FIELD_WIDTH/2, y0=0,
                  x1=FIELD_WIDTH/2, y1=FIELD_HEIGHT,
                  line=dict(color="white", width=2))

    # Center circle
    fig.add_shape(type="circle", xref="x", yref="y",
                  x0=FIELD_WIDTH/2 - 9.15, y0=FIELD_HEIGHT/2 - 9.15,
                  x1=FIELD_WIDTH/2 + 9.15, y1=FIELD_HEIGHT/2 + 9.15,
                  line=dict(color="white", width=2))

    # Penalty areas
    penalty_width = 40.3
    penalty_height = 16.5

    # Left penalty area
    fig.add_shape(type="rect", x0=0, y0=(FIELD_HEIGHT - penalty_width)/2,
                  x1=penalty_height, y1=(FIELD_HEIGHT + penalty_width)/2,
                  line=dict(color="white", width=2))

    # Right penalty area
    fig.add_shape(type="rect", x0=FIELD_WIDTH - penalty_height, y0=(FIELD_HEIGHT - penalty_width)/2,
                  x1=FIELD_WIDTH, y1=(FIELD_HEIGHT + penalty_width)/2,
                  line=dict(color="white", width=2))

    # Goals
    goal_depth = 2
    goal_height = 7.32

    fig.add_shape(type="rect", x0=-goal_depth, y0=(FIELD_HEIGHT - goal_height)/2,
                  x1=0, y1=(FIELD_HEIGHT + goal_height)/2,
                  line=dict(color="white", width=2), fillcolor="gray")

    fig.add_shape(type="rect", x0=FIELD_WIDTH, y0=(FIELD_HEIGHT - goal_height)/2,
                  x1=FIELD_WIDTH + goal_depth, y1=(FIELD_HEIGHT + goal_height)/2,
                  line=dict(color="white", width=2), fillcolor="gray")

    # Set layout
    fig.update_layout(
        xaxis=dict(range=[-5, FIELD_WIDTH + 5], showgrid=False, zeroline=False, tickfont=dict(color="white")),
        yaxis=dict(range=[-5, FIELD_HEIGHT + 5], showgrid=False, zeroline=False, tickfont=dict(color="white")),
        plot_bgcolor="#2d5a27",
        paper_bgcolor="#1a1a1a",
        margin=dict(l=0, r=0, t=0, b=0),
        height=400,
        showlegend=False
    )

    return fig


def draw_state_plotly(state: GameState) -> go.Figure:
    """Draw game state using Plotly.

    Args:
        state: Game state

    Returns:
        Plotly figure
    """
    fig = draw_field_plotly()

    # Draw players
    for player in state.active_players:
        color = 'red' if player.team == Team.HOME else 'blue'
        fig.add_trace(go.Scatter(
            x=[player.position[0]],
            y=[player.position[1]],
            mode='markers+text',
            marker=dict(size=15, color=color, line=dict(width=1, color='white')),
            text=[str(player.jersey_number)],
            textfont=dict(size=10, color='white'),
            textposition="middle center",
            name=player.player_id,
            hovertemplate=f"Player {player.jersey_number}<br>{player.player_id}<br>Role: {player.role.value if player.role else 'Unknown'}<extra></extra>"
        ))

    # Draw ball
    fig.add_trace(go.Scatter(
        x=[state.ball.position[0]],
        y=[state.ball.position[1]],
        mode='markers',
        marker=dict(size=20, color='yellow', line=dict(width=2, color='black')),
        name='Ball',
        hovertemplate='Ball Position<extra></extra>'
    ))

    return fig


def create_synthetic_state(
    timestamp: float,
    ball_pos: tuple,
    ball_vel: tuple,
    possession: str,
    score: tuple
) -> GameState:
    """Create a synthetic game state for demo.

    Args:
        timestamp: Match timestamp
        ball_pos: Ball position
        ball_vel: Ball velocity
        possession: Possession team
        score: Current score

    Returns:
        Synthetic game state
    """
    from ..data.schemas import BallState, PlayerState, PlayerRole

    ball = BallState(position=ball_pos, velocity=ball_vel)

    # Create players
    players = []
    for team in [Team.HOME, Team.AWAY]:
        team_str = "home" if team == Team.HOME else "away"
        base_x = 35 if team == Team.AWAY else 70

        for i in range(11):
            pos_x = base_x + (i % 4 - 2) * 5
            pos_y = 17 + (i // 4) * 12

            # Add randomness
            pos_x += np.random.uniform(-2, 2)
            pos_y += np.random.uniform(-2, 2)
            pos_x = np.clip(pos_x, 0, FIELD_WIDTH)
            pos_y = np.clip(pos_y, 0, FIELD_HEIGHT)

            roles = [PlayerRole.GK, PlayerRole.CB, PlayerRole.CB,
                     PlayerRole.LB, PlayerRole.RB, PlayerRole.CDM,
                     PlayerRole.CM, PlayerRole.CM, PlayerRole.LW,
                     PlayerRole.ST, PlayerRole.RW]

            players.append(PlayerState(
                player_id=f"{team_str}_player_{i}",
                team=team,
                position=(pos_x, pos_y),
                velocity=(np.random.normal(0, 0.5), np.random.normal(0, 0.5)),
                role=roles[i],
                jersey_number=i + 1
            ))

    team_enum = Team.HOME if possession == "home" else Team.AWAY

    return GameState(
        timestamp=timestamp,
        ball=ball,
        players=players,
        possession=team_enum,
        score=score
    )


def action_space_demo():
    """Demo of action space generation."""
    st.header("Action Space Exploration")

    col1, col2 = st.columns(2)

    with col1:
        ball_x = st.slider("Ball X Position", 0.0, 105.0, 52.5)
        ball_y = st.slider("Ball Y Position", 0.0, 68.0, 34.0)
        team_attacking = st.checkbox("Team Attacking", True)

    with col2:
        num_samples = st.slider("Number of Sample Actions", 5, 50, 20)

    # Generate actions
    action_space = SoccerActionSpace()
    possible_actions = action_space.generate_possible_actions(
        (ball_x, ball_y),
        (ball_x, ball_y),
        team_attacking,
        num_samples
    )

    # Decode and display
    st.subheader("Sampled Actions")

    action_data = []
    for i, action in enumerate(possible_actions):
        decoded = action_space.decode(action)
        action_type = decoded['type'].value
        target = decoded['target_position']
        power = decoded['power']

        action_data.append({
            "Index": i + 1,
            "Type": action_type,
            "Target X": f"{target[0]:.1f}",
            "Target Y": f"{target[1]:.1f}",
            "Power": f"{power:.1f}"
        })

    st.dataframe(action_data, use_container_width=True)


def state_explorer():
    """Explore game states and counterfactuals."""
    st.header("State Explorer")

    # Sidebar controls
    with st.sidebar:
        st.subheader("Match State Controls")

        timestamp = st.slider("Timestamp (seconds)", 0, 5400, 2700)
        ball_x = st.slider("Ball X", 0.0, 105.0, 52.5)
        ball_y = st.slider("Ball Y", 0.0, 68.0, 34.0)
        ball_vx = st.slider("Ball Vx", -5.0, 5.0, 0.0)
        ball_vy = st.slider("Ball Vy", -5.0, 5.0, 0.0)
        possession = st.selectbox("Possession", ["home", "away"])
        home_score = st.slider("Home Score", 0, 5, 0)
        away_score = st.slider("Away Score", 0, 5, 0)

        st.subheader("Action Options")
        action_type = st.selectbox("Action Type", ["pass", "shoot", "dribble", "cross"])
        target_x = st.slider("Action Target X", 0.0, 105.0, 70.0)
        target_y = st.slider("Action Target Y", 0.0, 68.0, 34.0)
        power = st.slider("Action Power", 0.0, 100.0, 50.0)

    # Create state
    state = create_synthetic_state(
        timestamp=timestamp,
        ball_pos=(ball_x, ball_y),
        ball_vel=(ball_vx, ball_vy),
        possession=possession,
        score=(home_score, away_score)
    )

    # Display state
    col1, col2 = st.columns([2, 1])

    with col1:
        fig = draw_state_plotly(state)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("State Information")
        st.markdown(f"**Timestamp:** {timestamp}s ({timestamp//60}:{timestamp%60:02d})")
        st.markdown(f"**Possession:** {possession.title()}")
        st.markdown(f"**Score:** {home_score} - {away_score}")
        st.markdown(f"**Ball Position:** ({ball_x:.1f}, {ball_y:.1f})")
        st.markdown(f"**Ball Velocity:** ({ball_vx:.1f}, {ball_vy:.1f})")

        # Display action preview
        st.subheader("Action Preview")
        st.markdown(f"**Type:** {action_type}")
        st.markdown(f"**Target:** ({target_x:.1f}, {target_y:.1f})")
        st.markdown(f"**Power:** {power:.1f}")

    # Show action on field
    fig_action = draw_state_plotly(state)

    # Add action arrow
    action_space = SoccerActionSpace()
    action = action_space.encode(
        getattr(action_space.ACTION_TYPES[0], action_type.upper()),
        (target_x, target_y),
        power
    )

    fig_action.add_trace(go.Scatter(
        x=[ball_x, target_x],
        y=[ball_y, target_y],
        mode='lines',
        line=dict(color='cyan', width=3, dash='solid'),
        name='Action',
        hovertemplate='Action Path<extra></extra>'
    ))

    fig_action.add_trace(go.Scatter(
        x=[target_x],
        y=[target_y],
        mode='markers',
        marker=dict(size=15, color='cyan', symbol='x'),
        name='Target',
        hovertemplate=f'Target Position<extra></extra>'
    ))

    st.subheader("Action Visualization")
    st.plotly_chart(fig_action, use_container_width=True)


def analysis_dashboard():
    """Analysis dashboard showing key metrics."""
    st.header("Analysis Dashboard")

    # Sidebar for filters
    with st.sidebar:
        st.subheader("Filters")
        team_filter = st.selectbox("Team", ["All", "Home", "Away"])
        player_filter = st.text_input("Player ID", "")
        time_range = st.slider("Time Range (minutes)", 0, 90, (0, 90))

    # Generate synthetic metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Decisions", "234", "-12")

    with col2:
        st.metric("Average Regret", "0.24", "-0.05")

    with col3:
        st.metric("Critical Mistakes", "8", "-2")

    with col4:
        st.metric("Improvement Potential", "15%", "+3%")

    # Regret over time chart
    st.subheader("Decision Regret Over Time")

    # Generate synthetic regret data
    minutes = list(range(time_range[0], time_range[1] + 1))
    regrets = [0.1 + 0.3 * np.sin(m * 0.2) + np.random.normal(0, 0.1) for m in minutes]
    regrets = np.clip(regrets, 0, 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=minutes,
        y=regrets,
        mode='lines+markers',
        name='Regret',
        line=dict(color='red', width=2),
        marker=dict(size=8)
    ))

    fig.add_hline(y=0.3, line_dash="dash", line_color="yellow", annotation_text="High Regret Threshold")

    fig.update_layout(
        xaxis_title="Time (minutes)",
        yaxis_title="Regret",
        hovermode='x unified',
        plot_bgcolor="#2a2a2a",
        paper_bgcolor="#1a1a1a",
        font=dict(color="white"),
        height=300
    )

    st.plotly_chart(fig, use_container_width=True)

    # Action type breakdown
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Action Type Distribution")

        action_types = ['Pass', 'Shoot', 'Dribble', 'Cross', 'Tackle', 'Clearance']
        counts = [120, 15, 45, 20, 25, 9]

        fig_pie = go.Figure(data=[go.Pie(
            labels=action_types,
            values=counts,
            hole=0.3,
            marker=dict(colors=['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#95a5a6'])
        )])

        fig_pie.update_layout(
            plot_bgcolor="#2a2a2a",
            paper_bgcolor="#1a1a1a",
            font=dict(color="white"),
            height=300
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.subheader("Top Key Moments")

        moments = [
            {"Time": "23:45", "Type": "Shot", "Regret": 0.45, "Description": "Missed opportunity from close range"},
            {"Time": "56:12", "Type": "Pass", "Regret": 0.38, "Description": "Poor pass in defensive area"},
            {"Time": "78:30", "Type": "Cross", "Regret": 0.52, "Description": "Bad cross instead of shot"},
        ]

        for moment in moments:
            with st.container():
                st.markdown(f"**{moment['Time']}** - {moment['Type']}")
                st.markdown(f"Regret: {moment['Regret']:.2f}")
                st.markdown(f"{moment['Description']}")
                st.markdown("---")


def main():
    """Main application entry point."""
    st.title("⚽ Soccer WAM Interactive Sandbox")
    st.markdown("Explore soccer decisions, counterfactuals, and match analysis")

    # Page navigation
    page = st.sidebar.selectbox(
        "Choose a page",
        ["State Explorer", "Action Space Demo", "Analysis Dashboard"]
    )

    if page == "State Explorer":
        state_explorer()
    elif page == "Action Space Demo":
        action_space_demo()
    elif page == "Analysis Dashboard":
        analysis_dashboard()

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Soccer WAM**")
    st.sidebar.markdown("World-Action Model for Soccer Analysis")
    st.sidebar.markdown("© 2024")


if __name__ == "__main__":
    main()
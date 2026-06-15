# Soccer WAM - World-Action Model for Soccer Post-Match Analysis

## Project Overview

A comprehensive AI system for post-match soccer analysis using World-Action Models (WAM). The system employs diffusion models for world simulation and counterfactual reasoning to evaluate player decisions and identify optimal alternatives.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              SoccerWAM System                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                  │
│  │  Data Layer  │───►│  World Model │───►│Action Model  │                  │
│  └──────────────┘    └──────────────┘    └──────────────┘                  │
│         │                   │                   │                          │
│         │                   ▼                   ▼                          │
│         │          ┌──────────────┐    ┌──────────────┐                  │
│         │          │ Counterfactual│    │   Policy     │                  │
│         │          │    Engine     │───►│  Evaluator   │                  │
│         │          └──────────────┘    └──────────────┘                  │
│         │                   │                   │                          │
│         └───────────────────┴───────────────────┘                          │
│                             │                                               │
│                             ▼                                               │
│                    ┌──────────────┐                                        │
│                    │   Analysis &  │                                        │
│                    │Visualization  │                                        │
│                    └──────────────┘                                        │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Project Structure

```
foodball_wam/
├── src/
│   ├── data/                    # Data loading and preprocessing
│   │   ├── schemas.py          # Core data structures
│   │   ├── soccer_net_downloader.py
│   │   ├── statsbomb_loader.py
│   │   ├── preprocessor.py
│   │   └── __init__.py
│   ├── world_model/             # Diffusion-based world model
│   │   ├── diffusion_world.py  # Diffusion model implementation
│   │   ├── action_space.py     # Action space definitions
│   │   ├── backbone.py         # DiT and Graph Transformer
│   │   ├── training.py         # Training utilities
│   │   └── __init__.py
│   ├── action_model/            # Policy evaluation
│   │   ├── policy_evaluator.py # Value and risk evaluator
│   │   ├── value_learning.py   # Counterfactual TD learning
│   │   ├── risk_estimation.py  # Risk analysis
│   │   └── __init__.py
│   ├── counterfactual/          # Counterfactual reasoning
│   │   ├── engine.py           # Core counterfactual engine
│   │   ├── key_moment.py       # Key moment detection
│   │   ├── search.py           # MCTS and Beam Search
│   │   └── __init__.py
│   ├── analysis/                # Report generation
│   │   ├── report.py           # Match report generator
│   │   ├── metrics.py          # xG, xT, regret metrics
│   │   ├── explanation.py      # Explanation generation
│   │   └── __init__.py
│   ├── visualization/           # Visualization tools
│   │   ├── minimap.py          # Field visualization
│   │   ├── action_comparison.py
│   │   ├── decision_heatmap.py
│   │   ├── interactive_sandbox.py  # Streamlit dashboard
│   │   └── __init__.py
│   └── __init__.py
├── configs/                      # YAML configuration files
├── scripts/                      # Training and analysis scripts
├── tests/                        # Unit tests
├── data/                         # Data directories
├── checkpoints/                  # Model checkpoints
└── reports/                      # Generated reports
```

## Key Components

### Data Layer

**Core Data Structures:**
- `GameState` - Complete match state with ball and player information
- `PlayerState` - Individual player state with position, velocity, stamina, role
- `BallState` - Ball position and velocity
- `Action` - Soccer action (PASS, SHOOT, DRIBBLE, TACKLE, CROSS, etc.)

**Data Loaders:**
- `SoccerNetDownloader` - Load tracking data from SoccerNet
- `StatsBombLoader` - Load event data from StatsBomb
- `DataPreprocessor` - Preprocess data for model training

### World Model

**DiffusionWorldModel:**
- Conditional diffusion model for state transition prediction
- Uses DiT (Diffusion Transformer) backbone
- Supports ensemble models for uncertainty estimation

**ActionSpace:**
- Continuous action space for soccer
- Generates plausible actions based on game context

**Training:**
- `WorldModelTrainer` - Training loop with mixed precision
- Data augmentation for robustness

### Action Model

**PolicyEvaluator:**
- Graph Transformer encoder for player interactions
- Dual-head architecture (value + risk)
- Ensemble support for uncertainty quantification

**Value Learning:**
- Counterfactual TD learning
- Replay buffer for experience storage
- Contrastive loss for action comparison

**Risk Estimation:**
- Monte Carlo sampling for uncertainty
- Turnover, counter-attack, interception risk analysis

### Counterfactual Engine

**CounterfactualEngine:**
- Evaluates multiple action alternatives
- Finds optimal action using world model simulation
- Generates explanations for decisions

**KeyMomentDetector:**
- Identifies critical decision points
- Categorizes moments (shot opportunities, turnovers, etc.)
- Computes regret scores

**Search Algorithms:**
- `MCTS` - Monte Carlo Tree Search for planning
- `BeamSearch` - Alternative search method

### Analysis

**MatchReport:**
- Comprehensive match summary
- Player evaluations with grades (A-F)
- Tactical insights
- xG (expected goals) analysis

**Metrics:**
- `calculate_xg()` - Expected goals calculation
- `calculate_xt()` - Expected threat calculation
- `calculate_regret()` - Decision regret
- Advanced metrics (pass success probability, line breaking, etc.)

### Visualization

**Visualizations:**
- `draw_minimap()` - Soccer field with players and ball
- `draw_action_comparison()` - Side-by-side action comparison
- `draw_regret_timeline()` - Decision regret over time
- `draw_decision_heatmap()` - Decision quality heatmap
- `interactive_sandbox.py` - Streamlit interactive dashboard

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Data Preparation

```bash
# Download synthetic data (for testing)
python scripts/download_data.py --dataset synthetic --num-matches 10

# Or download real data from SoccerNet
python scripts/download_data.py --dataset soccer_net --split train --num-matches 50
```

### Training

```bash
# Train world model
python scripts/train_world_model.py --config configs/world_model.yaml

# Train action model
python scripts/train_action_model.py \
    --config configs/action_model.yaml \
    --world-model checkpoints/world_model/best.pt
```

### Analysis

```bash
# Analyze a match
python scripts/analyze_match.py \
    --match-id test_match \
    --world-model checkpoints/world_model/best.pt \
    --action-model checkpoints/action_model/best.pt

# Generate visualizations
python scripts/visualize_key_moments.py \
    --match-report reports/match_test_match_report.json
```

### Interactive Sandbox

```bash
streamlit run src/visualization/interactive_sandbox.py
```

## Configuration

**World Model Config (`configs/world_model.yaml`):**
- Model architecture (hidden_dim, num_heads, num_layers)
- Diffusion parameters (num_steps, beta_schedule)
- Training parameters (batch_size, learning_rate)

**Action Model Config (`configs/action_model.yaml`):**
- Graph Transformer settings
- Value learning parameters
- Counterfactual training settings

**Training Config (`configs/training.yaml`):**
- Data paths
- Device configuration
- Logging settings

## Key Concepts

### Regret

Regret measures the difference between the optimal action and the actual action taken:

```
regret = optimal_value - actual_value
```

High regret indicates a suboptimal decision that could have been improved.

### Counterfactual Reasoning

The system evaluates "what if" scenarios by:
1. Simulating the outcome of alternative actions using the world model
2. Comparing the predicted outcomes with the actual outcome
3. Identifying better alternatives and computing regret

### Key Moments

Key moments are decision points where:
- The regret score exceeds a threshold (default 0.2)
- The action significantly impacted the match
- The decision occurred in critical situations (penalty area, transition, etc.)

### Action Evaluation

Each action is evaluated on:
- **Value** - Expected positive outcome
- **Risk** - Probability of negative outcome
- **Future Value** - Long-term potential
- **Uncertainty** - Model confidence

## Research Contributions

1. **Counterfactual Soccer Analysis with Diffusion World Models**
   - First application of diffusion models to soccer world modeling
   - Counterfactual decision analysis framework

2. **Key Moment Detection**
   - Automated identification of critical decision points
   - Regret-based importance scoring

3. **Explainable AI for Soccer**
   - Human-readable explanations for decisions
   - Tactical insights generation

## Dependencies

- PyTorch 2.0+
- diffusers 0.24+
- transformers 4.30+
- kloppy 0.10+ (optional, for data loading)
- statsbombpy 1.0+ (optional, for data loading)
- matplotlib, seaborn, plotly (visualization)
- streamlit (interactive sandbox)
- numpy, pandas

## Notes

- The system currently includes synthetic data generation for testing
- Real data loading requires access to SoccerNet or StatsBomb
- Training requires GPU for reasonable performance
- World model uses 44-dimensional state vectors
- Action space uses 6-dimensional vectors (type, target_x, target_y, power, angle, height)

## Development

**Running tests:**
```bash
pytest tests/
```

**Code style:**
- Black for formatting
- Ruff for linting
- 100 character line length

## Future Improvements

- Integrate real SoccerNet tracking data
- Add more sophisticated action representations
- Improve explanation generation with domain knowledge
- Add support for tactical formation analysis
- Extend to multi-modal analysis (video + tracking)
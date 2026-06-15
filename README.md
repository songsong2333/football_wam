# WAM-Based Soccer Post-Match Analysis System

A World-Action Model (WAM) based intelligent system for post-match soccer analysis. Uses diffusion models for world simulation and counterfactual reasoning to evaluate player decisions.

## Features

- **Data Layer**: Load and preprocess soccer match data from SoccerNet and StatsBomb
- **World Model**: Diffusion-based world model for predicting state transitions
- **Action Model**: Policy evaluator for assessing action value and risk
- **Counterfactual Engine**: Find optimal actions and identify key decision moments
- **Visualization**: Interactive sandbox for exploring match decisions

## Installation

```bash
pip install -r requirements.txt
# or
poetry install
```

## Project Structure

```
foodball_wam/
├── src/
│   ├── data/              # Data loading and preprocessing
│   ├── world_model/       # Diffusion world model
│   ├── action_model/      # Policy evaluation
│   ├── counterfactual/    # Counterfactual reasoning
│   ├── analysis/          # Report generation and metrics
│   └── visualization/     # Visualization tools
├── configs/               # Configuration files
├── scripts/               # Training and analysis scripts
└── tests/                 # Unit tests
```

## Quick Start

```bash
# Train world model
python scripts/train_world_model.py --config configs/world_model.yaml

# Train action model
python scripts/train_action_model.py --config configs/action_model.yaml

# Analyze a match
python scripts/analyze_match.py --match-id 12345

# Launch interactive sandbox
streamlit run src/visualization/interactive_sandbox.py
```

## Architecture

The system follows a World-Action Model architecture:

1. **World Model**: Predicts how the game state changes given an action ($s_{t+1} = f(s_t, a_t)$)
2. **Action Model**: Evaluates the value of actions in a given state
3. **Counterfactual Engine**: Finds optimal actions by exploring alternatives

## License

MIT
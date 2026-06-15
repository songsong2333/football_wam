"""
Search algorithms for action planning in the counterfactual engine.

This module implements MCTS and Beam Search for finding optimal
action sequences.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
import math
import logging

import numpy as np
import torch

from ..world_model.diffusion_world import DiffusionWorldModel
from ..action_model.policy_evaluator import PolicyEvaluator
from ..world_model.action_space import SoccerActionSpace

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchNode:
    """Node in the search tree."""
    state: np.ndarray
    parent: Optional['SearchNode'] = None
    action: Optional[np.ndarray] = None
    children: List['SearchNode'] = field(default_factory=list)
    visits: int = 0
    total_value: float = 0.0
    is_terminal: bool = False
    depth: int = 0

    @property
    def mean_value(self) -> float:
        """Get mean value of this node."""
        if self.visits == 0:
            return 0.0
        return self.total_value / self.visits

    @property
    def is_fully_expanded(self) -> bool:
        """Check if all children have been visited."""
        return len(self.children) > 0 and all(child.visits > 0 for child in self.children)

    def ucb_score(self, c: float = 1.414) -> float:
        """Compute UCB (Upper Confidence Bound) score.

        Args:
            c: Exploration constant

        Returns:
            UCB score
        """
        if self.visits == 0:
            return float('inf')

        if self.parent is None:
            return self.mean_value

        exploitation = self.mean_value
        exploration = c * math.sqrt(math.log(self.parent.visits) / self.visits)

        return exploitation + exploration


class MCTS:
    """Monte Carlo Tree Search for action planning."""

    def __init__(
        self,
        world_model: DiffusionWorldModel,
        action_model: PolicyEvaluator,
        action_space: SoccerActionSpace,
        num_simulations: int = 100,
        c: float = 1.414,
        max_depth: int = 10,
        device: str = "cuda"
    ):
        """Initialize MCTS.

        Args:
            world_model: World model for state prediction
            action_model: Action model for value estimation
            action_space: Action space for sampling
            num_simulations: Number of MCTS simulations
            c: UCB exploration constant
            max_depth: Maximum search depth
            device: Device to use
        """
        self.world_model = world_model
        self.action_model = action_model
        self.action_space = action_space
        self.num_simulations = num_simulations
        self.c = c
        self.max_depth = max_depth
        self.device = device

    def search(
        self,
        initial_state: np.ndarray,
        num_actions: int = 5,
        horizon: Optional[int] = None
    ) -> Tuple[np.ndarray, float, List[Tuple[np.ndarray, float]]]:
        """Run MCTS to find the best action.

        Args:
            initial_state: Initial state
            num_actions: Number of actions to return
            horizon: Planning horizon (uses max_depth if None)

        Returns:
            Tuple of (best_action, value, action_rankings)
        """
        if horizon is None:
            horizon = self.max_depth

        # Create root node
        root = SearchNode(state=initial_state)

        # Run simulations
        for _ in range(self.num_simulations):
            self._simulate(root, horizon)

        # Get best actions
        action_rankings = self._get_action_rankings(root)

        if not action_rankings:
            # Return random action if no children
            return self.action_space.sample(), 0.0, []

        best_action = action_rankings[0][0]
        best_value = action_rankings[0][1]

        return best_action, best_value, action_rankings[:num_actions]

    def _simulate(self, node: SearchNode, horizon: int) -> float:
        """Run a single MCTS simulation.

        Args:
            node: Current node
            horizon: Remaining horizon

        Returns:
            Value of this simulation
        """
        if horizon <= 0 or node.is_terminal:
            return self._evaluate(node.state)

        # Select
        if node.is_fully_expanded:
            node = self._select(node)
            return self._simulate(node, horizon - 1)

        # Expand
        if len(node.children) == 0:
            self._expand(node)

        # Rollout
        if len(node.children) > 0:
            # Select a child for rollout
            child = node.children[0]
            value = self._simulate(child, horizon - 1)
        else:
            value = self._evaluate(node.state)

        # Backpropagate
        self._backpropagate(node, value)

        return value

    def _select(self, node: SearchNode) -> SearchNode:
        """Select best child using UCB.

        Args:
            node: Parent node

        Returns:
            Best child
        """
        return max(node.children, key=lambda n: n.ucb_score(self.c))

    def _expand(self, node: SearchNode) -> None:
        """Expand node by adding children.

        Args:
            node: Node to expand
        """
        # Sample candidate actions
        num_children = 5
        actions = self._get_candidate_actions(node.state, num_children)

        for action in actions:
            # Predict next state
            state_tensor = torch.from_numpy(node.state).float().to(self.device).unsqueeze(0)
            action_tensor = torch.from_numpy(action).float().to(self.device).unsqueeze(0)

            with torch.no_grad():
                next_state = self.world_model.predict_next_state(
                    state_tensor, action_tensor, num_inference_steps=10
                ).squeeze(0).cpu().numpy()

            # Create child node
            child = SearchNode(
                state=next_state,
                parent=node,
                action=action,
                depth=node.depth + 1
            )

            node.children.append(child)

    def _evaluate(self, state: np.ndarray) -> float:
        """Evaluate a state.

        Args:
            state: State to evaluate

        Returns:
            State value
        """
        # Use ball position as heuristic
        # Higher x = closer to opponent goal
        if len(state) >= 2:
            return state[0]  # Ball x position (normalized)
        return 0.0

    def _backpropagate(self, node: SearchNode, value: float) -> None:
        """Backpropagate value through the tree.

        Args:
            node: Node to start from
            value: Value to propagate
        """
        node.visits += 1
        node.total_value += value

        if node.parent is not None:
            self._backpropagate(node.parent, value)

    def _get_candidate_actions(
        self,
        state: np.ndarray,
        num_actions: int
    ) -> List[np.ndarray]:
        """Get candidate actions for expansion.

        Args:
            state: Current state
            num_actions: Number of actions

        Returns:
            List of action vectors
        """
        actions = []

        for _ in range(num_actions):
            action = self.action_space.sample()
            normalized = self.action_space.normalize(action)
            actions.append(normalized)

        return actions

    def _get_action_rankings(
        self,
        node: SearchNode
    ) -> List[Tuple[np.ndarray, float]]:
        """Get action rankings from node children.

        Args:
            node: Node to get rankings from

        Returns:
            List of (action, value) sorted by value
        """
        rankings = []

        for child in node.children:
            if child.action is not None:
                rankings.append((child.action, child.mean_value))

        rankings.sort(key=lambda x: x[1], reverse=True)

        return rankings


class BeamSearch:
    """Beam search for action planning."""

    def __init__(
        self,
        world_model: DiffusionWorldModel,
        action_model: PolicyEvaluator,
        action_space: SoccerActionSpace,
        beam_width: int = 5,
        max_depth: int = 10,
        device: str = "cuda"
    ):
        """Initialize beam search.

        Args:
            world_model: World model for prediction
            action_model: Action model for evaluation
            action_space: Action space for sampling
            beam_width: Beam width
            max_depth: Maximum depth
            device: Device to use
        """
        self.world_model = world_model
        self.action_model = action_model
        self.action_space = action_space
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.device = device

    def search(
        self,
        initial_state: np.ndarray
    ) -> Tuple[List[np.ndarray], float]:
        """Run beam search.

        Args:
            initial_state: Initial state

        Returns:
            Tuple of (action_sequence, cumulative_value)
        """
        # Initialize beam
        beam = [
            {
                'state': initial_state,
                'action_sequence': [],
                'cumulative_value': 0.0
            }
        ]

        for depth in range(self.max_depth):
            new_beam = []

            for candidate in beam:
                # Expand candidate
                expansions = self._expand_candidate(candidate)

                new_beam.extend(expansions)

            # Select top k
            new_beam.sort(key=lambda x: x['cumulative_value'], reverse=True)
            beam = new_beam[:self.beam_width]

        if not beam:
            return [], 0.0

        best = beam[0]
        return best['action_sequence'], best['cumulative_value']

    def _expand_candidate(
        self,
        candidate: Dict
    ) -> List[Dict]:
        """Expand a candidate with possible actions.

        Args:
            candidate: Candidate to expand

        Returns:
            List of new candidates
        """
        state = candidate['state']
        state_tensor = torch.from_numpy(state).float().to(self.device).unsqueeze(0)

        # Sample candidate actions
        actions = []
        for _ in range(self.beam_width):
            action = self.action_space.sample()
            actions.append(action)

        expansions = []

        for action in actions:
            action_tensor = torch.from_numpy(action).float().to(self.device).unsqueeze(0)

            # Predict next state
            with torch.no_grad():
                next_state = self.world_model.predict_next_state(
                    state_tensor, action_tensor, num_inference_steps=10
                ).squeeze(0).cpu().numpy()

            # Evaluate action
            with torch.no_grad():
                value, _ = self.action_model(state_tensor, action_tensor)
                action_value = value.item()

            # Create new candidate
            new_candidate = {
                'state': next_state,
                'action_sequence': candidate['action_sequence'] + [action],
                'cumulative_value': candidate['cumulative_value'] + action_value
            }

            expansions.append(new_candidate)

        return expansions


def estimate_future_value_with_search(
    state_features: torch.Tensor,
    world_model: DiffusionWorldModel,
    action_model: PolicyEvaluator,
    action_space: SoccerActionSpace,
    search_type: str = "mcts",
    device: str = "cuda"
) -> float:
    """Estimate future value using search.

    Args:
        state_features: Current state
        world_model: World model
        action_model: Action model
        action_space: Action space
        search_type: Type of search ("mcts" or "beam")
        device: Device to use

    Returns:
        Estimated future value
    """
    state_np = state_features.cpu().numpy()

    if search_type == "mcts":
        mcts = MCTS(world_model, action_model, action_space, device=device)
        _, value, _ = mcts.search(state_np)
    elif search_type == "beam":
        beam = BeamSearch(world_model, action_model, action_space, device=device)
        _, value = beam.search(state_np)
    else:
        raise ValueError(f"Unknown search type: {search_type}")

    return value
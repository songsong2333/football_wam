"""
Diffusion-based World Model for the Soccer WAM system.

This module implements a conditional diffusion model that predicts
the next game state given the current state and an action.
"""

import math
from typing import Optional, Tuple, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DiT, create_backbone
from .action_space import SoccerActionSpace, default_action_space
from ..data.schemas import GameState, PlayerState, BallState, Team, FIELD_WIDTH, FIELD_HEIGHT


@dataclass
class WorldModelConfig:
    """Configuration for the world model."""
    state_dim: int = 44  # State feature dimension
    action_dim: int = 5  # Action feature dimension
    hidden_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    diffusion_steps: int = 1000
    beta_schedule: str = "cosine"
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    device: str = "cuda"


class GaussianDiffusion:
    """Gaussian diffusion process for continuous states.

    Implements the forward diffusion process and reverse denoising process.
    """

    def __init__(
        self,
        num_steps: int = 1000,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: str = "cuda"
    ):
        self.num_steps = num_steps
        self.device = device

        # Create noise schedule
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_steps)
        elif beta_schedule == "quadratic":
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_steps) ** 2
        elif beta_schedule == "cosine":
            self.betas = self._cosine_beta_schedule(num_steps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.betas = self.betas.to(device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # Calculations for diffusion q(x_t | x_{t-1})
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance.clamp(min=1e-20))
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )

    @staticmethod
    def _cosine_beta_schedule(num_steps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule as proposed in https://arxiv.org/abs/2102.09672."""
        steps = num_steps + 1
        x = torch.linspace(0, num_steps, steps)
        alphas_cumprod = torch.cos(((x / num_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward diffusion process: add noise to data.

        q(x_t | x_0) = N(sqrt(alpha_t) * x_0, sqrt(1 - alpha_t) * I)

        Args:
            x_start: Initial state [B, state_dim]
            t: Timestep [B]
            noise: Optional noise to add

        Returns:
            Noisy state x_t
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise

    def q_posterior(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior mean and variance.

        q(x_{t-1} | x_t, x_0)

        Args:
            x_start: Predicted x_0
            x_t: Current noisy state
            t: Timestep

        Returns:
            Posterior mean and variance
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_start +
            self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_var = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_var = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return posterior_mean, posterior_var, posterior_log_var

    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        action: torch.Tensor,
        t: torch.Tensor,
        guidance_scale: float = 0.0
    ) -> torch.Tensor:
        """Single reverse diffusion step.

        Args:
            model: Denoising model
            x_t: Current noisy state
            action: Action condition
            t: Timestep
            guidance_scale: Classifier-free guidance strength

        Returns:
            Sample from p(x_{t-1} | x_t, action)
        """
        B = x_t.shape[0]

        # Predict noise
        with torch.no_grad():
            # With classifier-free guidance
            if guidance_scale > 0:
                # Predict with action
                noise_pred = model(x_t, action, t)

                # Predict without action (null action)
                null_action = torch.zeros_like(action)
                noise_pred_uncond = model(x_t, null_action, t)

                # Apply guidance
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred - noise_pred_uncond)
            else:
                noise_pred = model(x_t, action, t)

        # Predict x_0
        alpha_t = self._extract(self.alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        x_start_pred = (x_t - sqrt_one_minus_alpha * noise_pred) / torch.sqrt(alpha_t)

        # Clamp predicted x_0
        x_start_pred = torch.clamp(x_start_pred, -3.0, 3.0)

        # Compute posterior
        posterior_mean, posterior_var, posterior_log_var = self.q_posterior(x_start_pred, x_t, t)

        # Sample
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x_t.shape) - 1)))

        return posterior_mean + nonzero_mask * torch.exp(0.5 * posterior_log_var) * noise

    def p_sample_loop(
        self,
        model: nn.Module,
        action: torch.Tensor,
        shape: Tuple[int, ...],
        guidance_scale: float = 0.0,
        clip_denoised: bool = True
    ) -> torch.Tensor:
        """Full reverse diffusion loop.

        Args:
            model: Denoising model
            action: Action condition
            shape: Shape of the output
            guidance_scale: Classifier-free guidance strength
            clip_denoised: Whether to clip denoised outputs

        Returns:
            Sampled state
        """
        device = next(model.parameters()).device
        img = torch.randn(*shape, device=device)

        for i in reversed(range(0, self.num_steps)):
            t = torch.full((action.shape[0],), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, action, t, guidance_scale)

        return img

    @staticmethod
    def _extract(a: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        """Extract values from a tensor at indices t and reshape."""
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *([1] * (len(x_shape) - 1)))


class DiffusionWorldModel(nn.Module):
    """World model based on conditional diffusion.

    Predicts the next game state given current state and action using
    a diffusion model.
    """

    def __init__(self, config: WorldModelConfig):
        super().__init__()

        self.config = config

        # Diffusion process
        self.diffusion = GaussianDiffusion(
            num_steps=config.diffusion_steps,
            beta_schedule=config.beta_schedule,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            device=config.device
        )

        # Denoising network (DiT)
        self.backbone = DiT(
            state_dim=config.state_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            dropout=config.dropout
        )

        # State normalization
        self.register_buffer('state_mean', torch.zeros(config.state_dim))
        self.register_buffer('state_std', torch.ones(config.state_dim))

    def forward(
        self,
        noisy_state: torch.Tensor,
        action: torch.Tensor,
        timestep: torch.Tensor
    ) -> torch.Tensor:
        """Predict noise.

        Args:
            noisy_state: Noisy state [B, state_dim]
            action: Action [B, action_dim]
            timestep: Timestep [B]

        Returns:
            Predicted noise [B, state_dim]
        """
        # Normalize state
        if self.training:
            noisy_state = (noisy_state - self.state_mean) / (self.state_std + 1e-8)

        # Predict noise
        noise_pred = self.backbone(noisy_state, action, timestep)

        return noise_pred

    def predict_next_state(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        num_inference_steps: int = 50,
        guidance_scale: float = 0.0
    ) -> torch.Tensor:
        """Predict the next state given current state and action.

        Args:
            state: Current state [B, state_dim]
            action: Action [B, action_dim]
            num_inference_steps: Number of diffusion steps
            guidance_scale: Guidance strength

        Returns:
            Predicted next state [B, state_dim]
        """
        self.eval()
        with torch.no_grad():
            # Use the model with fewer steps for faster inference
            # Start from noisy version of current state (forward diffusion one step)
            t_start = self.diffusion.num_steps - num_inference_steps
            t = torch.full((state.shape[0],), t_start, device=state.device, dtype=torch.long)
            noisy_state = self.diffusion.q_sample(state, t)

            # Denoise
            for i in reversed(range(t_start, self.diffusion.num_steps)):
                t = torch.full((state.shape[0],), i, device=state.device, dtype=torch.long)
                noisy_state = self.diffusion.p_sample(self, noisy_state, action, t, guidance_scale)

            return noisy_state

    def sample_trajectory(
        self,
        initial_state: torch.Tensor,
        actions: List[torch.Tensor],
        horizon: int = 10,
        num_inference_steps: int = 20
    ) -> List[torch.Tensor]:
        """Sample a trajectory by sequentially predicting states.

        Args:
            initial_state: Initial state [state_dim]
            actions: List of actions to execute
            horizon: Number of steps to predict
            num_inference_steps: Diffusion steps per prediction

        Returns:
            List of predicted states
        """
        self.eval()
        trajectory = [initial_state]

        state = initial_state
        for i, action in enumerate(actions):
            if i >= horizon:
                break

            # Add batch dimension
            state_b = state.unsqueeze(0)
            action_b = action.unsqueeze(0)

            # Predict next state
            next_state = self.predict_next_state(
                state_b, action_b, num_inference_steps
            ).squeeze(0)

            trajectory.append(next_state)
            state = next_state

        return trajectory

    def compute_loss(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        """Compute diffusion training loss.

        Args:
            state: Current state [B, state_dim]
            next_state: Target next state [B, state_dim]
            action: Action [B, action_dim]

        Returns:
            Loss value
        """
        B = state.shape[0]

        # Sample random timestep
        t = torch.randint(0, self.diffusion.num_steps, (B,), device=state.device, dtype=torch.long)

        # Sample noise
        noise = torch.randn_like(next_state)

        # Add noise to next_state (target)
        noisy_next_state = self.diffusion.q_sample(next_state, t, noise)

        # Predict noise
        noise_pred = self.forward(noisy_next_state, action, t)

        # MSE loss
        loss = F.mse_loss(noise_pred, noise, reduction='mean')

        return loss

    def update_state_stats(self, states: torch.Tensor):
        """Update state normalization statistics.

        Args:
            states: Batch of states [N, state_dim]
        """
        self.state_mean = states.mean(dim=0)
        self.state_std = states.std(dim=0).clamp(min=1e-8)

    def get_config(self) -> dict:
        """Get model configuration."""
        return {
            'state_dim': self.config.state_dim,
            'action_dim': self.config.action_dim,
            'hidden_dim': self.config.hidden_dim,
            'num_heads': self.config.num_heads,
            'num_layers': self.config.num_layers,
            'dropout': self.config.dropout,
            'diffusion_steps': self.config.diffusion_steps,
            'beta_schedule': self.config.beta_schedule,
        }


class EnsembleWorldModel(nn.Module):
    """Ensemble of world models for uncertainty estimation.

    Maintains multiple independent world models and aggregates predictions.
    """

    def __init__(
        self,
        num_models: int = 5,
        config: Optional[WorldModelConfig] = None
    ):
        super().__init__()

        if config is None:
            config = WorldModelConfig()

        self.num_models = num_models
        self.config = config

        # Create ensemble members
        self.models = nn.ModuleList([
            DiffusionWorldModel(config) for _ in range(num_models)
        ])

    def predict_next_state(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        num_inference_steps: int = 50
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict next state with uncertainty estimation.

        Args:
            state: Current state
            action: Action
            num_inference_steps: Diffusion steps

        Returns:
            Mean prediction and uncertainty (std)
        """
        predictions = []

        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred = model.predict_next_state(state, action, num_inference_steps)
                predictions.append(pred)

        # Stack predictions
        predictions = torch.stack(predictions, dim=0)  # [num_models, B, state_dim]

        # Compute statistics
        mean = predictions.mean(dim=0)
        std = predictions.std(dim=0)

        return mean, std

    def compute_loss(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        action: torch.Tensor
    ) -> torch.Tensor:
        """Compute loss for all ensemble members.

        Args:
            state: Current state
            next_state: Next state
            action: Action

        Returns:
            Average loss across ensemble
        """
        losses = []
        for model in self.models:
            loss = model.compute_loss(state, next_state, action)
            losses.append(loss)

        return torch.stack(losses).mean()

    def update_state_stats(self, states: torch.Tensor):
        """Update statistics for all models."""
        for model in self.models:
            model.update_state_stats(states)
"""
State Encoder / Decoder / Action Adapter for Cosmos3 soccer adaptation.

⚠️ DEPRECATED (diffusers 路径): 本文件基于"从 diffusers import Cosmos3OmniTransformer"
   的前提, 但 Cosmos3 不在公共 diffusers (0.38.0 最新 + git main 均无), 该 import 从未
   跑通。方案 2 已转向 cosmos-framework fd CLI (见 docs/gpu_runbook.md)。
   `ActionAdapter` (5↔64) 仍被 `video_world_model.py` 复用思路参考, 但整体 424-token
   adapter 不再用于训练。保留作历史记录, 勿在此基础上继续开发。

Architecture:
    Soccer State (424) ──► StateEncoder ──► 7 state tokens (hidden_size=4096)
    Soccer Action (5)  ──► ActionAdapter ──► 1 action token (hidden_size=4096)
                                                         │
                                              Cosmos3 Transformer (LoRA)
                                                         │
                                        state output tokens ──► StateDecoder ──► Next State (424)
                                        action output tokens ──► (optional: predicted action)
"""

import math
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Cosmos3AdapterConfig


class StateEncoder(nn.Module):
    """Encode 424-dim soccer state into token sequence for Cosmos3.

    The 424-dim state is split into 7 chunks of 64 dims each (448 total, 24 padding).
    Each chunk is independently projected to hidden_size via a shared MLP,
    then a small per-token position encoding is added.

    Output shape: (B, num_state_tokens, hidden_size)
    """

    def __init__(self, config: Cosmos3AdapterConfig):
        super().__init__()
        self.config = config
        self.state_dim = config.state_dim
        self.num_tokens = config.num_state_tokens
        self.chunk_dim = config.action_dim  # 64, same as Cosmos3 action_dim
        self.padded_dim = self.num_tokens * self.chunk_dim  # 448

        # Per-chunk MLP: 64 → hidden_dim → hidden_size
        self.chunk_encoder = nn.Sequential(
            nn.Linear(self.chunk_dim, config.state_encoder_hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(config.state_encoder_hidden_dim),
            nn.Linear(config.state_encoder_hidden_dim, config.state_encoder_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.state_encoder_hidden_dim, config.hidden_size),
        )

        # Learnable position embedding for state tokens
        self.position_embed = nn.Parameter(
            torch.randn(1, self.num_tokens, config.hidden_size) * 0.02
        )

        # Modality embedding (similar to action_modality_embed in Cosmos3)
        self.modality_embed = nn.Parameter(
            torch.randn(1, 1, config.hidden_size) * 0.02
        )

        # Layer norm before feeding to transformer
        self.ln = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Encode state.

        Args:
            state: (B, 424) soccer state vector

        Returns:
            (B, 7, hidden_size) state token sequence
        """
        B = state.shape[0]

        # Pad 424 → 448
        padding = torch.zeros(
            B, self.padded_dim - self.state_dim,
            device=state.device, dtype=state.dtype,
        )
        state_padded = torch.cat([state, padding], dim=-1)  # (B, 448)

        # Reshape to tokens: (B, 7, 64)
        chunks = state_padded.view(B, self.num_tokens, self.chunk_dim)

        # Encode each chunk: (B, 7, hidden_size)
        tokens = self.chunk_encoder(chunks)

        # Add position + modality embeddings
        tokens = tokens + self.position_embed + self.modality_embed

        # Layer norm
        tokens = self.ln(tokens)

        return tokens


class StateDecoder(nn.Module):
    """Decode Cosmos3 transformer output back to 424-dim soccer state.

    Input: (B, num_state_tokens, hidden_size) → Output: (B, 424)
    """

    def __init__(self, config: Cosmos3AdapterConfig):
        super().__init__()
        self.config = config
        self.num_tokens = config.num_state_tokens
        self.chunk_dim = config.action_dim  # 64
        self.padded_dim = self.num_tokens * self.chunk_dim  # 448
        self.state_dim = config.state_dim  # 424

        # Per-chunk decoder: hidden_size → hidden_dim → 64
        self.chunk_decoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.state_decoder_hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(config.state_decoder_hidden_dim),
            nn.Linear(config.state_decoder_hidden_dim, config.state_decoder_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.state_decoder_hidden_dim, self.chunk_dim),
        )

        # Final projection: 448 → 424
        # Actually just slice, but add a small residual correction
        self.output_correction = nn.Sequential(
            nn.Linear(self.padded_dim, self.state_dim),
        )

        self.ln = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode state tokens.

        Args:
            tokens: (B, num_state_tokens, hidden_size)

        Returns:
            (B, 424) predicted next state
        """
        B = tokens.shape[0]

        # Layer norm
        tokens = self.ln(tokens)

        # Decode each chunk: (B, 7, 64)
        chunks = self.chunk_decoder(tokens)

        # Flatten: (B, 448)
        state_padded = chunks.reshape(B, self.padded_dim)

        # Project to 424 (with residual for the padding region)
        # Simple approach: just slice and add small correction
        state_raw = state_padded[:, :self.state_dim]  # (B, 424)
        correction = self.output_correction(state_padded)  # (B, 424)

        return state_raw + 0.1 * correction


class ActionAdapter(nn.Module):
    """Adapt 5-dim soccer action to Cosmos3's 64-dim action space.

    Cosmos3 expects action_dim=64. We pad 5 → 64 via a learned projection.
    The output is fed into Cosmos3's existing action_proj_in.
    """

    def __init__(self, config: Cosmos3AdapterConfig):
        super().__init__()
        self.config = config

        # 5 → 64 via learned projection (not just zero-padding)
        self.action_expand = nn.Sequential(
            nn.Linear(config.soccer_action_dim, config.action_adapter_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.action_adapter_hidden_dim, config.action_adapter_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.action_adapter_hidden_dim, config.action_dim),
        )

        # Inverse: 64 → 5 (for predicted action decoding)
        self.action_compress = nn.Sequential(
            nn.Linear(config.action_dim, config.action_adapter_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.action_adapter_hidden_dim, config.soccer_action_dim),
        )

    def encode(self, action: torch.Tensor) -> torch.Tensor:
        """Encode soccer action to Cosmos3 action space.

        Args:
            action: (B, 5) soccer action

        Returns:
            (B, 64) expanded action
        """
        return self.action_expand(action)

    def decode(self, action_64: torch.Tensor) -> torch.Tensor:
        """Decode Cosmos3 action output back to soccer action.

        Args:
            action_64: (B, 64) Cosmos3 action output

        Returns:
            (B, 5) soccer action
        """
        return self.action_compress(action_64)


class SoccerCosmos3Model(nn.Module):
    """Full model: Cosmos3 backbone + soccer-specific adapters.

    Architecture flow:
        1. state (424) → StateEncoder → 7 state tokens
        2. action (5)  → ActionAdapter → 64-dim → action_proj_in → 1 action token
        3. Concat state + action tokens → Cosmos3 Transformer (LoRA) → output tokens
        4. Split output → state tokens → StateDecoder → next_state (424)
        5. Split output → action tokens → action_proj_out → ActionAdapter.decode → predicted action (5)
    """

    def __init__(self, config: Cosmos3AdapterConfig):
        super().__init__()
        self.config = config

        # Soccer-specific adapters (newly trained)
        self.state_encoder = StateEncoder(config)
        self.state_decoder = StateDecoder(config)
        self.action_adapter = ActionAdapter(config)

        # Cosmos3 backbone (loaded from checkpoint, frozen except LoRA)
        self.transformer = None  # Loaded in load_pretrained()
        self.action_proj_in = None  # From Cosmos3
        self.action_proj_out = None  # From Cosmos3
        self.action_modality_embed = None  # From Cosmos3
        self.embed_tokens = None  # From Cosmos3
        self.time_embedder = None  # From Cosmos3
        self.norm = None  # From Cosmos3 (final layer norm)

        # Diffusion schedule (from Cosmos3)
        self.num_train_timesteps = config.num_train_timesteps

    def load_pretrained(self, model_path: str):
        """Load Cosmos3 pretrained weights.

        This should be called on the GPU machine after downloading the model.

        Args:
            model_path: Path to downloaded Cosmos3 model
        """
        from diffusers import Cosmos3OmniTransformer
        from transformers import AutoModelForCausalLM

        # Load the full Cosmos3 pipeline to extract components
        # We only need the transformer, not the VAE or vision encoder
        print(f"Loading Cosmos3 transformer from {model_path}...")

        # Load transformer using diffusers
        self.transformer = Cosmos3OmniTransformer.from_pretrained(
            f"{model_path}/transformer",
            torch_dtype=torch.bfloat16,
        )

        # Extract action projection layers
        self.action_proj_in = self.transformer.action_proj_in
        self.action_proj_out = self.transformer.action_proj_out
        self.action_modality_embed = self.transformer.action_modality_embed
        self.embed_tokens = self.transformer.embed_tokens
        self.time_embedder = self.transformer.time_embedder
        self.norm = self.transformer.norm

        print(f"Loaded Cosmos3 transformer with {sum(p.numel() for p in self.transformer.parameters())/1e9:.1f}B params")

    def setup_lora(self):
        """Setup LoRA adapters on the Cosmos3 transformer."""
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise ImportError("peft library required for LoRA. Install with: pip install peft")

        target_modules = self.config.lora_target_modules.split(",")
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
        )

        self.transformer = get_peft_model(self.transformer, lora_config)
        self.transformer.print_trainable_parameters()

    def freeze_backbone(self):
        """Freeze all Cosmos3 parameters except LoRA adapters."""
        if self.transformer is None:
            return

        for name, param in self.transformer.named_parameters():
            if "lora" not in name.lower():
                param.requires_grad = False

        trainable = sum(p.numel() for p in self.transformer.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.transformer.parameters())
        print(f"Backbone: {trainable/1e6:.1f}M trainable / {total/1e9:.1f}B total")

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass: predict next state given current state and action.

        Args:
            state: (B, 424) current soccer state
            action: (B, 5) soccer action
            timestep: (B,) diffusion timestep. If None, uses random.

        Returns:
            next_state: (B, 424) predicted next state
            pred_action: (B, 5) optional predicted optimal action
        """
        B = state.shape[0]
        device = state.device

        if self.transformer is None:
            raise RuntimeError("Call load_pretrained() first")

        # 1. Encode state → tokens
        state_tokens = self.state_encoder(state)  # (B, 7, hidden_size)

        # 2. Encode action → 64-dim → action_proj_in → action token
        action_64 = self.action_adapter.encode(action)  # (B, 64)
        # action_proj_in expects (B, 1, 64) for single action token
        action_input = action_64.unsqueeze(1)  # (B, 1, 64)

        # Use Cosmos3's action_proj_in to project to hidden_size
        action_tokens = self.action_proj_in(action_input)  # (B, 1, hidden_size)

        # Add action modality embedding
        if self.action_modality_embed is not None:
            action_tokens = action_tokens + self.action_modality_embed

        # 3. Concatenate tokens
        # [state_tokens (7) | action_tokens (1)]
        hidden_states = torch.cat([state_tokens, action_tokens], dim=1)  # (B, 8, hidden_size)

        # 4. Add timestep embedding (for diffusion)
        if timestep is None:
            timestep = torch.randint(
                0, self.num_train_timesteps, (B,), device=device
            )

        temb = self.time_embedder(timestep)  # (B, hidden_size)
        temb = temb.unsqueeze(1)  # (B, 1, hidden_size)

        # 5. Pass through Cosmos3 transformer
        # The transformer handles MoE routing internally
        transformer_output = self.transformer(
            hidden_states=hidden_states,
            timestep=timestep,
            encoder_hidden_states=None,  # No text conditioning for now
        )

        output_tokens = transformer_output[0]  # (B, 8, hidden_size)

        # 6. Split output tokens
        state_output = output_tokens[:, :self.config.num_state_tokens, :]  # (B, 7, hidden_size)
        action_output = output_tokens[:, self.config.num_state_tokens:, :]  # (B, 1, hidden_size)

        # 7. Decode state
        next_state = self.state_decoder(state_output)  # (B, 424)

        # 8. Decode action (optional)
        pred_action = None
        if self.action_proj_out is not None:
            action_pred_64 = self.action_proj_out(action_output)  # (B, 1, 64)
            action_pred_64 = action_pred_64.squeeze(1)  # (B, 64)
            pred_action = self.action_adapter.decode(action_pred_64)  # (B, 5)

        return next_state, pred_action

    def compute_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute training loss.

        Uses the same flow-matching / diffusion training objective as Cosmos3:
        Add noise to the target next_state, predict the noise (or the clean state),
        and compute MSE loss.

        Args:
            state: (B, 424) current state
            action: (B, 5) action taken
            next_state: (B, 424) target next state

        Returns:
            Dictionary of losses
        """
        B = state.shape[0]
        device = state.device

        # Sample timesteps (flow-matching: uniform on [0, 1])
        t = torch.rand(B, device=device)
        t_int = (t * self.num_train_timesteps).long()

        # Add noise to target next_state (forward diffusion)
        noise = torch.randn_like(next_state)
        # Simple linear interpolation (flow matching)
        t_expand = t.view(B, 1)
        noisy_next_state = (1 - t_expand) * next_state + t_expand * noise

        # Predict denoised state
        # We feed the noisy state as the "current state" input
        pred_state, pred_action = self.forward(noisy_next_state, action, timestep=t_int)

        # --- State prediction loss ---
        # Target: predict the clean next_state from the noisy version
        state_loss = F.mse_loss(pred_state, next_state)

        # Scale loss (following Cosmos3's loss_scale)
        state_loss = state_loss * self.config.loss_scale

        # --- Total loss ---
        total_loss = state_loss

        losses = {
            "total_loss": total_loss,
            "state_loss": state_loss,
        }

        return losses

    def predict_next_state(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        num_steps: int = 20,
    ) -> torch.Tensor:
        """Predict next state using iterative denoising.

        Args:
            state: (B, 424) current state
            action: (B, 5) action to take
            num_steps: Number of denoising steps

        Returns:
            (B, 424) predicted next state
        """
        B = state.shape[0]
        device = state.device

        # Start from pure noise
        x = torch.randn_like(state)

        # Iterative denoising (UniPC or DDPM schedule)
        for i in range(num_steps):
            t_val = 1.0 - i / num_steps  # From 1.0 → 0.0
            t_int = torch.full((B,), int(t_val * self.num_train_timesteps), device=device, dtype=torch.long)

            # Predict clean state
            pred_state, _ = self.forward(x, action, timestep=t_int)

            # Update x using the prediction
            if i < num_steps - 1:
                # Interpolate between current noise and prediction
                t_next = 1.0 - (i + 1) / num_steps
                noise = torch.randn_like(state)
                x = (1 - t_next) * pred_state + t_next * noise
            else:
                x = pred_state

        return x

    def get_trainable_params(self) -> List[Dict]:
        """Get parameter groups with different learning rates.

        Returns:
            List of parameter group dicts for optimizer
        """
        # New adapter modules: higher learning rate
        adapter_params = []
        adapter_params.extend(self.state_encoder.parameters())
        adapter_params.extend(self.state_decoder.parameters())
        adapter_params.extend(self.action_adapter.parameters())

        # LoRA parameters: lower learning rate
        lora_params = []
        if self.transformer is not None:
            for name, param in self.transformer.named_parameters():
                if param.requires_grad and "lora" in name.lower():
                    lora_params.append(param)

        return [
            {"params": adapter_params, "lr": self.config.adapter_learning_rate},
            {"params": lora_params, "lr": self.config.learning_rate},
        ]

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters for each component."""
        counts = {}

        counts["state_encoder"] = sum(p.numel() for p in self.state_encoder.parameters())
        counts["state_decoder"] = sum(p.numel() for p in self.state_decoder.parameters())
        counts["action_adapter"] = sum(p.numel() for p in self.action_adapter.parameters())

        if self.transformer is not None:
            counts["transformer_total"] = sum(p.numel() for p in self.transformer.parameters())
            counts["transformer_trainable"] = sum(
                p.numel() for p in self.transformer.parameters() if p.requires_grad
            )

        counts["new_params_total"] = (
            counts["state_encoder"] + counts["state_decoder"] + counts["action_adapter"]
        )

        return counts


# --- Standalone adapter test (no GPU needed) ---

def test_adapters():
    """Test StateEncoder, StateDecoder, ActionAdapter on CPU."""
    config = Cosmos3AdapterConfig()
    device = "cpu"

    # Create adapters
    state_encoder = StateEncoder(config).to(device)
    state_decoder = StateDecoder(config).to(device)
    action_adapter = ActionAdapter(config).to(device)

    # Test StateEncoder
    state = torch.randn(2, 424, device=device)
    state_tokens = state_encoder(state)
    print(f"StateEncoder: {state.shape} → {state_tokens.shape}")
    assert state_tokens.shape == (2, 7, 4096), f"Expected (2, 7, 4096), got {state_tokens.shape}"

    # Test StateDecoder
    pred_state = state_decoder(state_tokens)
    print(f"StateDecoder: {state_tokens.shape} → {pred_state.shape}")
    assert pred_state.shape == (2, 424), f"Expected (2, 424), got {pred_state.shape}"

    # Test ActionAdapter
    action = torch.randn(2, 5, device=device)
    action_64 = action_adapter.encode(action)
    print(f"ActionAdapter.encode: {action.shape} → {action_64.shape}")
    assert action_64.shape == (2, 64), f"Expected (2, 64), got {action_64.shape}"

    action_pred = action_adapter.decode(action_64)
    print(f"ActionAdapter.decode: {action_64.shape} → {action_pred.shape}")
    assert action_pred.shape == (2, 5), f"Expected (2, 5), got {action_pred.shape}"

    # Parameter counts
    print(f"\nParameter counts:")
    print(f"  StateEncoder:  {sum(p.numel() for p in state_encoder.parameters()):,}")
    print(f"  StateDecoder:  {sum(p.numel() for p in state_decoder.parameters()):,}")
    print(f"  ActionAdapter: {sum(p.numel() for p in action_adapter.parameters()):,}")
    print(f"  Total new:     {sum(p.numel() for p in state_encoder.parameters()) + sum(p.numel() for p in state_decoder.parameters()) + sum(p.numel() for p in action_adapter.parameters()):,}")

    # Test end-to-end gradient flow
    state_tokens = state_encoder(state)
    pred_state = state_decoder(state_tokens)
    loss = F.mse_loss(pred_state, torch.randn_like(pred_state))
    loss.backward()
    print(f"\nGradient flow test: loss={loss.item():.4f} ✓")

    print("\nAll adapter tests passed!")


if __name__ == "__main__":
    test_adapters()

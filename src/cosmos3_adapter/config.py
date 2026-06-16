"""Configuration for Cosmos3 adapter."""

from dataclasses import dataclass, field


@dataclass
class Cosmos3AdapterConfig:
    """Configuration for adapting Cosmos3 to soccer state prediction."""

    # --- Cosmos3 backbone (from config.json) ---
    hidden_size: int = 4096
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    action_dim: int = 64
    max_action_dim: int = 64
    num_embodiment_domains: int = 32
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000
    latent_channel: int = 48
    patch_latent_dim: int = 192
    latent_patch_size: int = 2
    use_moe: bool = True

    # --- Soccer-specific ---
    state_dim: int = 424       # Our state vector dimension
    soccer_action_dim: int = 5  # Our action vector dimension

    # How we map 424-dim state into token sequence
    # Strategy: split state into chunks of action_dim (64), pad to fill
    # 424 / 64 = 6.625 → 7 tokens (448 dim, 24 padding)
    num_state_tokens: int = 7  # ceil(424 / 64) = 7

    # --- New adapter modules ---
    # StateEncoder: 424 → 7 × hidden_size via per-token MLP
    state_encoder_hidden_dim: int = 1024
    state_encoder_num_layers: int = 3

    # StateDecoder: 7 × hidden_size → 424
    state_decoder_hidden_dim: int = 1024
    state_decoder_num_layers: int = 3

    # ActionAdapter: 5 → 64 → hidden_size
    action_adapter_hidden_dim: int = 256

    # --- LoRA ---
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_target_modules: str = "q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen"
    lora_dropout: float = 0.05

    # --- Training ---
    learning_rate: float = 1e-4
    adapter_learning_rate: float = 1e-3  # Higher LR for new modules
    weight_decay: float = 0.01
    batch_size: int = 4
    num_epochs: int = 10
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0

    # --- Diffusion ---
    num_train_timesteps: int = 1000
    num_inference_steps: int = 20
    loss_scale: float = 10.0
    action_loss_weight: float = 10.0

    # --- Paths ---
    model_path: str = "data/raw/models/Cosmos3-Nano-Policy-DROID"
    output_dir: str = "checkpoints/cosmos3_soccer"
    device: str = "cuda"

    # --- Modality token IDs ---
    # Cosmos3 uses special tokens for different modalities
    # We add a new "state" modality
    state_modality_id: int = 32  # Use embodiment domain 32 (unused slot)

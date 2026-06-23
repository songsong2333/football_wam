"""
方案 2 视频世界模型 (Cosmos3 forward-dynamics 路径) — ⚠️ 已废弃, 勿用.

DEPRECATED: 接口落实后确认 Cosmos3 不在 diffusers (diffusers 0.38 仅 Cosmos 1/2),
fd 走 cosmos-framework CLI (`cosmos_framework.scripts.inference`), 不是可 import 的
Python forward()。本文件基于"diffusers 可包装 fd"的错误前提写成, 抽象不对, 保留
仅为记录思路。真正的集成是 `src/data/cosmos_fd_exporter.py` (产 JSONL spec) +
cosmos-framework 脚本。详见 docs/todo.md Phase 8 与 plan 文件。

(原 diffusers 脚手架内容保留在下方, 仅供参考, 不可运行。)
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Cosmos3AdapterConfig
from .state_encoder import ActionAdapter  # 复用 5->64 action 适配


class SoccerVideoWorldModel(nn.Module):
    """视频 fd 世界模型 (脚手架)."""

    def __init__(self, config: Cosmos3AdapterConfig):
        super().__init__()
        self.config = config

        # 复用: 5-dim soccer action -> 64-dim -> action_proj_in
        self.action_adapter = ActionAdapter(config)

        # 由 load_pretrained() 填充
        self.transformer = None
        self.vae = None
        self.action_proj_in = None
        self.action_proj_out = None
        self.action_modality_embed = None
        self.time_embedder = None
        self.norm = None
        self.num_train_timesteps = config.num_train_timesteps

    # ------------------------------------------------------------------ load
    def load_pretrained(self, model_path: str):
        """加载 Cosmos3 transformer + VAE.

        TODO(gpu-verify #1, #2): 确认 diffusers 中 Cosmos3 VAE 的类名与
        Cosmos3OmniTransformer 的视频 latent 接口。沿用 state_encoder.load_pretrained
        提取 action_proj_in/out、action_modality_embed、time_embedder、norm 的模式。
        """
        raise NotImplementedError(
            "GPU 侧: 确认 diffusers Cosmos3 VAE 类名 + transformer 视频签名后实现"
        )

    def setup_lora(self):
        # 沿用 state_encoder.SoccerCosmos3Model.setup_lora
        from peft import LoraConfig, get_peft_model
        target_modules = self.config.lora_target_modules.split(",")
        lora_config = LoraConfig(
            r=self.config.lora_rank, lora_alpha=self.config.lora_alpha,
            target_modules=target_modules, lora_dropout=self.config.lora_dropout,
            bias="none",
        )
        self.transformer = get_peft_model(self.transformer, lora_config)
        self.transformer.print_trainable_parameters()

    def freeze_backbone(self):
        if self.transformer is None:
            return
        for name, param in self.transformer.named_parameters():
            if "lora" not in name.lower():
                param.requires_grad = False
        # VAE 全程冻结
        if self.vae is not None:
            for p in self.vae.parameters():
                p.requires_grad = False

    # ------------------------------------------------------------- VAE / patch
    def _vae_encode(self, frames: torch.Tensor) -> torch.Tensor:
        """frames (B,3,H,W) [0,1] -> latent z (B, C_lat, H', W').

        TODO(gpu-verify #1): 归一化 [0,1]->[-1,1]; 调 VAE.encode 取 latent;
        确认下采样倍率与 latent 通道 (latent_channel=48)。
        """
        raise NotImplementedError("GPU 侧: 确认 Cosmos3 VAE encode 接口后实现")

    def _vae_decode(self, latent: torch.Tensor) -> torch.Tensor:
        """latent -> frames (B,3,H,W) [0,1].  TODO(gpu-verify #1)."""
        raise NotImplementedError("GPU 侧: 确认 Cosmos3 VAE decode 接口后实现")

    def _patchify(self, latent: torch.Tensor) -> torch.Tensor:
        """latent (B, C_lat, H', W') -> patch tokens (B, num_patches, patch_latent_dim).

        TODO(gpu-verify #3): 用 latent_patch_size=2 / patch_latent_dim=192 推导
        patch 数与 embed 方式 (可能 transformer 自带 patch_embed, 应直接调用而非手写)。
        """
        raise NotImplementedError("GPU 侧: 确认 patch 几何 / 是否用 transformer.patch_embed")

    # -------------------------------------------------------------- fd forward
    def fd_forward(
        self,
        cond_latent: torch.Tensor,
        action: torch.Tensor,
        noisy_target_latent: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        """预测去噪后的 target latent.

        TODO(gpu-verify #2, #4): 拼接 [cond patches | action token | target patches],
        加 modality embed + timestep, 调 transformer。token 交错顺序需与预训练一致
        (否则丢先验) — 务必从 diffusers 源码 / cosmos-framework fd 示例核对。
        """
        raise NotImplementedError("GPU 侧: 确认 transformer 视频 forward 签名 + token 布局")

    # ------------------------------------------------------------------- loss
    def compute_loss(
        self,
        cond_frames: torch.Tensor,
        action: torch.Tensor,
        target_frames: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """flow-matching 损失 (latent 空间). 这部分数学已知正确, 沿用 state_encoder.

        Args:
            cond_frames: (B,3,H,W) [0,1] frame_t
            action: (B,5)
            target_frames: (B,3,H,W) [0,1] frame_{t+1}
        """
        B = cond_frames.shape[0]
        device = cond_frames.device

        with torch.no_grad():
            cond_latent = self._vae_encode(cond_frames)         # 冻结 VAE
            target_latent = self._vae_encode(target_frames)

        # flow-matching: 线性插值 noise<->target
        t = torch.rand(B, device=device)
        t_int = (t * self.num_train_timesteps).long()
        noise = torch.randn_like(target_latent)
        # 把 t 广播到 latent 形状 (非 424, 需按 latent 维度 reshape)
        t_shape = (B,) + (1,) * (target_latent.dim() - 1)
        noisy_target = (1 - t.view(t_shape)) * target_latent + t.view(t_shape) * noise

        pred_latent = self.fd_forward(cond_latent, action, noisy_target, t_int)

        latent_loss = F.mse_loss(pred_latent, target_latent) * self.config.loss_scale
        return {"total_loss": latent_loss, "latent_loss": latent_loss}

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def predict_next_frames(
        self,
        cond_frames: torch.Tensor,
        action: torch.Tensor,
        num_steps: int = 20,
    ) -> torch.Tensor:
        """迭代去噪 -> 预测下一帧 (B,3,H,W) [0,1]. 沿用 state_encoder 退火逻辑."""
        B = cond_frames.shape[0]
        device = cond_frames.device

        cond_latent = self._vae_encode(cond_frames)
        x = torch.randn_like(cond_latent)  # 起始噪声 (同 latent 形状)

        for i in range(num_steps):
            t_val = 1.0 - i / num_steps
            t_int = torch.full((B,), int(t_val * self.num_train_timesteps),
                               device=device, dtype=torch.long)
            pred_latent = self.fd_forward(cond_latent, action, x, t_int)
            if i < num_steps - 1:
                t_next = 1.0 - (i + 1) / num_steps
                x = (1 - t_next) * pred_latent + t_next * torch.randn_like(x)
            else:
                x = pred_latent

        return self._vae_decode(x)

    # --------------------------------------------------------- param groups
    def get_trainable_params(self) -> List[Dict]:
        adapter_params = list(self.action_adapter.parameters())
        lora_params = []
        if self.transformer is not None:
            for name, p in self.transformer.named_parameters():
                if p.requires_grad and "lora" in name.lower():
                    lora_params.append(p)
        return [
            {"params": adapter_params, "lr": self.config.adapter_learning_rate},
            {"params": lora_params, "lr": self.config.learning_rate},
        ]

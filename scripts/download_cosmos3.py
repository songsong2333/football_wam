#!/usr/bin/env python3
"""
Download Cosmos3-Nano-Policy-DROID model weights.

Run this on the A100 machine to download the full model.
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Download Cosmos3 model")
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/Cosmos3-Nano-Policy-DROID",
        choices=[
            "nvidia/Cosmos3-Nano-Policy-DROID",
            "nvidia/Cosmos3-Nano",
        ],
        help="Model to download",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/models",
        help="Output directory",
    )
    parser.add_argument(
        "--include-vae",
        action="store_true",
        default=True,
        help="Download VAE weights. REQUIRED for 方案2 video fd path "
             "(frame<->latent). Default on. Pass --no-vae to skip.",
    )
    parser.add_argument(
        "--no-vae",
        action="store_true",
        help="Skip VAE download (only for the legacy 424-dim token path).",
    )
    parser.add_argument(
        "--include-vision-encoder",
        action="store_true",
        help="Download vision encoder. fd path likely needs only the VAE; "
             "vision encoder (for understanding/reasoner) kept opt-in until "
             "confirmed on GPU.",
    )
    args = parser.parse_args()

    from huggingface_hub import snapshot_download

    # Only download what we need
    allow_patterns = [
        "config.json",
        "model_index.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "text_tokenizer/*",
        "transformer/config.json",
        "transformer/diffusion_pytorch_model*.safetensors",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "scheduler/*",
        "chat_template.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "checkpoint.json",
    ]

    if args.include_vae and not args.no_vae:
        allow_patterns.extend([
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ])

    if args.include_vision_encoder:
        allow_patterns.extend([
            "vision_encoder/config.json",
            "vision_encoder/model.safetensors",
        ])

    output_path = Path(args.output_dir) / args.model.split("/")[1]

    print(f"Downloading {args.model}")
    print(f"Output: {output_path}")
    print(f"Allow patterns: {allow_patterns}")

    snapshot_download(
        repo_id=args.model,
        allow_patterns=allow_patterns,
        local_dir=str(output_path),
    )

    print(f"\nDownload complete! Model saved to {output_path}")
    print("\nDisk usage:")
    import subprocess
    subprocess.run(["du", "-sh", str(output_path)])


if __name__ == "__main__":
    main()

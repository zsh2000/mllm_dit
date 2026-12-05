# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. All rights reserved.
# Copyright (c) 2024 Black Forest Labs and The XLabs-AI Team. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from dataclasses import dataclass

import torch
import numpy as np
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_sft

from .model import Flux, FluxParams

from .modules.autoencoder import AutoEncoder, AutoEncoderParams
from .modules.conditioner import HFEmbedder

import re
from uno.flux.modules.layers import DoubleStreamBlockLoraProcessor, SingleStreamBlockLoraProcessor


class LoRALinearLayer(torch.nn.Module):
    """LoRA Linear Layer implementation for fine-tuning linear layers with low-rank adaptation"""
    def __init__(self, original_layer: torch.nn.Linear, rank=4, network_alpha=None, device=None, dtype=None):
        super().__init__()

        self.original_layer = original_layer
        self.rank = rank
        self.network_alpha = network_alpha

        # LoRA down and up projection layers
        self.lora_down = torch.nn.Linear(
            original_layer.in_features,
            rank,
            bias=False,
            device=device,
            dtype=dtype
        )
        self.lora_up = torch.nn.Linear(
            rank,
            original_layer.out_features,
            bias=False,
            device=device,
            dtype=dtype
        )

        # Initialize weights - down with normal distribution, up with zeros
        torch.nn.init.normal_(self.lora_down.weight, std=1 / rank)
        torch.nn.init.zeros_(self.lora_up.weight)

        # Scaling factor
        self.scaling = network_alpha / rank if network_alpha is not None else 1.0

    def forward(self, x):
        # Original linear transformation
        original_output = self.original_layer(x)

        # LoRA adaptation: down -> up projection with scaling
        lora_output = self.lora_up(self.lora_down(x)) * self.scaling

        return original_output + lora_output


def apply_lora_to_mlp_embedder(embedder, lora_rank=128, network_alpha=None, device="cpu"):
    """
    Apply LoRA to MLPEmbedder's linear layers (in_layer and out_layer).

    Args:
        embedder: MLPEmbedder module (e.g., model.vector_in)
        lora_rank: LoRA rank for adaptation
        network_alpha: Network alpha for LoRA scaling
        device: Device to place LoRA layers on

    Returns:
        Modified MLPEmbedder with LoRA applied to linear layers
    """
    # Apply LoRA to input linear layer
    if hasattr(embedder, 'in_layer') and isinstance(embedder.in_layer, torch.nn.Linear):
        embedder.in_layer = LoRALinearLayer(
            embedder.in_layer,
            rank=lora_rank,
            network_alpha=network_alpha,
            device=device,
            dtype=embedder.in_layer.weight.dtype
        )

    # Apply LoRA to output linear layer
    if hasattr(embedder, 'out_layer') and isinstance(embedder.out_layer, torch.nn.Linear):
        embedder.out_layer = LoRALinearLayer(
            embedder.out_layer,
            rank=lora_rank,
            network_alpha=network_alpha,
            device=device,
            dtype=embedder.out_layer.weight.dtype
        )

    return embedder


def set_mlp_lora(
    model: Flux,
    lora_rank: int = 128,
    network_alpha: float | None = None,
    target_modules: list[str] | None = None,
    device: str | torch.device = "cpu",
) -> Flux:
    """
    Apply LoRA to MLPEmbedder modules in the Flux model.

    Args:
        model: Flux model to modify
        lora_rank: LoRA rank for adaptation (default: 128)
        network_alpha: Network alpha for LoRA scaling (default: None)
        target_modules: List of module names to apply LoRA to.
                       If None, applies to ['vector_in'] by default.
        device: Device to place LoRA layers on

    Returns:
        Modified Flux model with LoRA applied to specified MLPEmbedder modules
    """
    if target_modules is None:
        target_modules = ['vector_in']  # Default to CLIP embedding modulator

    with torch.device(device):
        for module_name in target_modules:
            if hasattr(model, module_name):
                module = getattr(model, module_name)
                # Apply LoRA to the MLPEmbedder module
                modified_module = apply_lora_to_mlp_embedder(
                    module,
                    lora_rank=lora_rank,
                    network_alpha=network_alpha,
                    device=device
                )
                setattr(model, module_name, modified_module)
                print(f"Applied LoRA (rank={lora_rank}, alpha={network_alpha}) to {module_name}")
            else:
                print(f"Warning: Module '{module_name}' not found in model")

    return model


def load_model(ckpt, device='cpu'):
    if ckpt.endswith('safetensors'):
        from safetensors import safe_open
        pl_sd = {}
        with safe_open(ckpt, framework="pt", device=device) as f:
            for k in f.keys():
                pl_sd[k] = f.get_tensor(k)
    else:
        pl_sd = torch.load(ckpt, map_location=device)
    return pl_sd


def c_crop(image):
    width, height = image.size
    new_size = min(width, height)
    left = (width - new_size) / 2
    top = (height - new_size) / 2
    right = (width + new_size) / 2
    bottom = (height + new_size) / 2
    return image.crop((left, top, right, bottom))

def pad64(x):
    return int(np.ceil(float(x) / 64.0) * 64 - x)

def HWC3(x):
    assert x.dtype == np.uint8
    if x.ndim == 2:
        x = x[:, :, None]
    assert x.ndim == 3
    H, W, C = x.shape
    assert C == 1 or C == 3 or C == 4
    if C == 3:
        return x
    if C == 1:
        return np.concatenate([x, x, x], axis=2)
    if C == 4:
        color = x[:, :, 0:3].astype(np.float32)
        alpha = x[:, :, 3:4].astype(np.float32) / 255.0
        y = color * alpha + 255.0 * (1.0 - alpha)
        y = y.clip(0, 255).astype(np.uint8)
        return y

@dataclass
class ModelSpec:
    params: FluxParams
    ae_params: AutoEncoderParams
    ckpt_path: str | None
    ae_path: str | None
    repo_id: str | None
    repo_flow: str | None
    repo_ae: str | None
    repo_id_ae: str | None


configs = {
    "flux-dev": ModelSpec(
        repo_id="black-forest-labs/FLUX.1-dev",
        repo_id_ae="black-forest-labs/FLUX.1-dev",
        repo_flow="flux1-dev.safetensors",
        repo_ae="ae.safetensors",
        ckpt_path=os.getenv("FLUX_DEV"),
        params=FluxParams(
            in_channels=64,
            vec_in_dim=768,
            context_in_dim=4096,
            new_context_in_dim=2048,
            internvl_in_dim=3584,
            hidden_size=3072,
            mlp_ratio=4.0,
            num_heads=24,
            depth=19,
            depth_single_blocks=38,
            axes_dim=[16, 56, 56],
            theta=10_000,
            qkv_bias=True,
            guidance_embed=True,
        ),
        ae_path=os.getenv("AE"),
        ae_params=AutoEncoderParams(
            resolution=256,
            in_channels=3,
            ch=128,
            out_ch=3,
            ch_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            z_channels=16,
            scale_factor=0.3611,
            shift_factor=0.1159,
        ),
    ),
    "flux-dev-fp8": ModelSpec(
        repo_id="black-forest-labs/FLUX.1-dev",
        repo_id_ae="black-forest-labs/FLUX.1-dev",
        repo_flow="flux1-dev.safetensors",
        repo_ae="ae.safetensors",
        ckpt_path=os.getenv("FLUX_DEV_FP8"),
        params=FluxParams(
            in_channels=64,
            vec_in_dim=768,
            context_in_dim=4096,
            new_context_in_dim=2048,
            internvl_in_dim=3584,
            hidden_size=3072,
            mlp_ratio=4.0,
            num_heads=24,
            depth=19,
            depth_single_blocks=38,
            axes_dim=[16, 56, 56],
            theta=10_000,
            qkv_bias=True,
            guidance_embed=True,
        ),
        ae_path=os.getenv("AE"),
        ae_params=AutoEncoderParams(
            resolution=256,
            in_channels=3,
            ch=128,
            out_ch=3,
            ch_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            z_channels=16,
            scale_factor=0.3611,
            shift_factor=0.1159,
        ),
    ),
    "flux-schnell": ModelSpec(
        repo_id="black-forest-labs/FLUX.1-schnell",
        repo_id_ae="black-forest-labs/FLUX.1-dev",
        repo_flow="flux1-schnell.safetensors",
        repo_ae="ae.safetensors",
        ckpt_path=os.getenv("FLUX_SCHNELL"),
        params=FluxParams(
            in_channels=64,
            vec_in_dim=768,
            context_in_dim=4096,
            new_context_in_dim=2048,
            internvl_in_dim=3584,
            hidden_size=3072,
            mlp_ratio=4.0,
            num_heads=24,
            depth=19,
            depth_single_blocks=38,
            axes_dim=[16, 56, 56],
            theta=10_000,
            qkv_bias=True,
            guidance_embed=False,
        ),
        ae_path=os.getenv("AE"),
        ae_params=AutoEncoderParams(
            resolution=256,
            in_channels=3,
            ch=128,
            out_ch=3,
            ch_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            z_channels=16,
            scale_factor=0.3611,
            shift_factor=0.1159,
        ),
    ),
}


def print_load_warning(missing: list[str], unexpected: list[str]) -> None:
    if len(missing) > 0 and len(unexpected) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
        print("\n" + "-" * 79 + "\n")
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))
    elif len(missing) > 0:
        print(f"Got {len(missing)} missing keys:\n\t" + "\n\t".join(missing))
    elif len(unexpected) > 0:
        print(f"Got {len(unexpected)} unexpected keys:\n\t" + "\n\t".join(unexpected))


def load_flow_model(name: str, device: str | torch.device = "cuda", hf_download: bool = True):
    # Loading Flux
    print("Init model")
    ckpt_path = configs[name].ckpt_path
    if (
        ckpt_path is None
        and configs[name].repo_id is not None
        and configs[name].repo_flow is not None
        and hf_download
    ):
        ckpt_path = hf_hub_download(configs[name].repo_id, configs[name].repo_flow)

    with torch.device("meta" if ckpt_path is not None else device):
        model = Flux(configs[name].params).to(torch.bfloat16)

    if ckpt_path is not None:
        print("Loading checkpoint")
        # load_sft doesn't support torch.device
        sd = load_model(ckpt_path, device=str(device))
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        print_load_warning(missing, unexpected)
    return model


def set_lora(
    model: Flux,
    lora_rank: int,
    double_blocks_indices: list[int] | None = None,
    single_blocks_indices: list[int] | None = None,
    device: str | torch.device = "cpu",
) -> Flux:
    double_blocks_indices = list(range(model.params.depth)) if double_blocks_indices is None else double_blocks_indices
    single_blocks_indices = list(range(model.params.depth_single_blocks)) if single_blocks_indices is None \
                            else single_blocks_indices

    lora_attn_procs = {}
    with torch.device(device):
        for name, attn_processor in  model.attn_processors.items():
            match = re.search(r'\.(\d+)\.', name)
            if match:
                layer_index = int(match.group(1))

            if name.startswith("double_blocks") and layer_index in double_blocks_indices:
                lora_attn_procs[name] = DoubleStreamBlockLoraProcessor(dim=model.params.hidden_size, rank=lora_rank)
            elif name.startswith("single_blocks") and layer_index in single_blocks_indices:
                lora_attn_procs[name] = SingleStreamBlockLoraProcessor(dim=model.params.hidden_size, rank=lora_rank)
            else:
                lora_attn_procs[name] = attn_processor
    model.set_attn_processor(lora_attn_procs)
    return model


def load_clip(device: str | torch.device = "cuda") -> HFEmbedder:
    version = os.environ.get("CLIP", "openai/clip-vit-large-patch14")
    return HFEmbedder(version, max_length=77, torch_dtype=torch.bfloat16).to(device)


def load_ae(name: str, device: str | torch.device = "cuda", hf_download: bool = True) -> AutoEncoder:
    ckpt_path = configs[name].ae_path
    if (
        ckpt_path is None
        and configs[name].repo_id is not None
        and configs[name].repo_ae is not None
        and hf_download
    ):
        ckpt_path = hf_hub_download(configs[name].repo_id_ae, configs[name].repo_ae)

    # Loading the autoencoder
    print("Init AE")
    with torch.device("meta" if ckpt_path is not None else device):
        ae = AutoEncoder(configs[name].ae_params)

    if ckpt_path is not None:
        sd = load_sft(ckpt_path, device=str(device))
        missing, unexpected = ae.load_state_dict(sd, strict=False, assign=True)
        print_load_warning(missing, unexpected)
    return ae

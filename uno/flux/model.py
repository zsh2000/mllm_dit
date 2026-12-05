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

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .modules.layers import DoubleStreamBlock, EmbedND, LastLayer, MLPEmbedder, SingleStreamBlock, timestep_embedding
from .layerwise_attention_pooling import TextLayersEmbedder


@dataclass
class FluxParams:
    in_channels: int
    vec_in_dim: int
    context_in_dim: int
    new_context_in_dim: int
    internvl_in_dim: int
    hidden_size: int
    mlp_ratio: float
    num_heads: int
    depth: int
    depth_single_blocks: int
    axes_dim: list[int]
    theta: int
    qkv_bias: bool
    guidance_embed: bool


class Flux(nn.Module):
    """
    Transformer model for flow matching on sequences.
    """
    _supports_gradient_checkpointing = True

    def __init__(self, params: FluxParams):
        super().__init__()

        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = self.in_channels
        if params.hidden_size % params.num_heads != 0:
            raise ValueError(
                f"Hidden size {params.hidden_size} must be divisible by num_heads {params.num_heads}"
            )
        pe_dim = params.hidden_size // params.num_heads
        if sum(params.axes_dim) != pe_dim:
            raise ValueError(f"Got {params.axes_dim} but expected positional dim {pe_dim}")
        self.hidden_size = params.hidden_size
        self.num_heads = params.num_heads
        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=params.axes_dim)
        self.img_in = nn.Linear(self.in_channels, self.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        self.vector_in = MLPEmbedder(params.vec_in_dim, self.hidden_size)
        self.guidance_in = (
            MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size) if params.guidance_embed else nn.Identity()
        )
        self.txt_in = nn.Linear(params.context_in_dim, self.hidden_size)

        # QwenVL text processing layers

        # # Alternative: use scaling for very large values
        # self.qwenvl_scale = nn.Parameter(torch.tensor(0.1))  # Scale down large values
        # self.new_txt_in = nn.Linear(params.new_context_in_dim, params.context_in_dim)

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=params.mlp_ratio,
                    qkv_bias=params.qkv_bias,
                )
                for _ in range(params.depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=params.mlp_ratio)
                for _ in range(params.depth_single_blocks)
            ]
        )

        self.final_layer = LastLayer(self.hidden_size, 1, self.out_channels)
        self.gradient_checkpointing = True

    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value


    def add_new_module(self):
        """
        Adds a LLaVA-style multimodal projector for QwenVL feature alignment.
        Uses a multi-layer MLP with proper normalization and activation functions.
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # LLaVA-style multimodal projector
        # Two-layer MLP: Linear -> GELU -> Linear (common in LLaVA)
        hidden_dim = max(self.params.new_context_in_dim, self.params.context_in_dim)  # Use larger dimension for hidden layer

        self.qwenvl_projector = nn.Sequential(
            # Pre-normalization (common in modern transformers)
            nn.LayerNorm(self.params.new_context_in_dim, eps=1e-6),

            # First projection layer
            nn.Linear(self.params.new_context_in_dim, hidden_dim, bias=True),
            nn.GELU(),  # GELU activation (commonly used in LLaVA)

            # Dropout for regularization
            nn.Dropout(0.1),

            # Second projection layer
            nn.Linear(hidden_dim, self.params.context_in_dim, bias=True),

            # Post-normalization for stability
            nn.LayerNorm(self.params.context_in_dim, eps=1e-6)
        )

        # Move to correct device and dtype
        self.qwenvl_projector = self.qwenvl_projector.to(device=device, dtype=dtype)

        print(f"Added LLaVA-style QwenVL projector:")
        print(f"  Input dim: {self.params.new_context_in_dim}")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Output dim: {self.params.context_in_dim}")
        print(f"  Device: {device}")

        # Proper initialization for multimodal projectors (following LLaVA practice)
        for module in self.qwenvl_projector.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # Standard LayerNorm initialization
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def add_internvl_module(self, internvl_hidden_dim=None):
        """
        Adds a LLaVA-style multimodal projector for InternVL feature alignment.
        Uses a multi-layer MLP with proper normalization and activation functions.

        Args:
            internvl_hidden_dim: Actual InternVL output dimension. If None, uses params.internvl_in_dim
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Use actual InternVL dimension if provided, otherwise fall back to params
        input_dim = internvl_hidden_dim if internvl_hidden_dim is not None else self.params.internvl_in_dim

        # LLaVA-style multimodal projector
        # Two-layer MLP: Linear -> GELU -> Linear (common in LLaVA)
        hidden_dim = max(input_dim, self.params.context_in_dim)  # Use larger dimension for hidden layer

        self.internvl_projector = nn.Sequential(
            # Pre-normalization (common in modern transformers)
            nn.LayerNorm(input_dim, eps=1e-6),

            # First projection layer
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.GELU(),  # GELU activation (commonly used in LLaVA)

            # Dropout for regularization
            nn.Dropout(0.1),

            # Second projection layer
            nn.Linear(hidden_dim, self.params.context_in_dim, bias=True),

            # Post-normalization for stability
            nn.LayerNorm(self.params.context_in_dim, eps=1e-6)
        )

        # Move to correct device and dtype
        self.internvl_projector = self.internvl_projector.to(device=device, dtype=dtype)

        print(f"Added LLaVA-style InternVL projector:")
        print(f"  Input dim: {input_dim} (actual: {internvl_hidden_dim}, fallback: {self.params.internvl_in_dim})")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Output dim: {self.params.context_in_dim}")
        print(f"  Device: {device}")

        # Proper initialization for multimodal projectors (following LLaVA practice)
        for module in self.internvl_projector.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # Standard LayerNorm initialization
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def add_mllm_to_clip_projector(self, mllm_hidden_dim, alignment_mlp_hidden_dim=4096, clip_dim=768):
        """
        Adds a trainable MLP projector for MLLM mean features to CLIP dimension alignment.
        Uses a simple two-layer MLP for learnable dimension projection.

        Args:
            mllm_hidden_dim: MLLM hidden dimension (e.g., 3584 for InternVL3-8B)
            clip_dim: Target CLIP dimension (default 768)
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Simple two-layer MLP for dimension alignment
        # Hidden dimension as average of input and output
        hidden_dim = alignment_mlp_hidden_dim

        self.mllm_to_clip_projector = nn.Sequential(
            # First projection layer
            nn.Linear(mllm_hidden_dim, hidden_dim),
            nn.SiLU(),  # SiLU activation for simplicity

            # Second projection layer
            nn.Linear(hidden_dim, clip_dim)
        )

        # Move to correct device and dtype
        self.mllm_to_clip_projector = self.mllm_to_clip_projector.to(device=device, dtype=dtype)

        print(f"Added MLLM-to-CLIP trainable projector:")
        print(f"  Input dim: {mllm_hidden_dim}")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Output dim: {clip_dim}")
        print(f"  Device: {device}")
        print(f"  Purpose: Trainable projection for MLLM mean features to CLIP space")

        # Proper initialization for projector
        for module in self.mllm_to_clip_projector.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def add_layerwise_attention_pooling(self, internvl_num_layers=None, internvl_hidden_dim=None,
                                       depth=4, num_heads=32, ffn_dim_multiplier=1.3):
        """
        Adds layerwise attention pooling module for processing all MLLM hidden states.
        This allows the model to leverage information from all layers of the MLLM,
        not just the final layer.

        Args:
            internvl_num_layers: Number of layers in the InternVL model (e.g., 48 for InternVL3-8B)
            internvl_hidden_dim: Hidden dimension of InternVL layers
            depth: Number of transformer blocks in the pooling module
            num_heads: Number of attention heads in pooling module
            ffn_dim_multiplier: FFN dimension multiplier for pooling module
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Default values for InternVL3-8B if not provided
        if internvl_num_layers is None:
            internvl_num_layers = 48  # InternVL3-8B has 48 layers
        if internvl_hidden_dim is None:
            internvl_hidden_dim = self.params.internvl_in_dim

        # Configuration for layerwise attention pooling
        # Use all layers from the MLLM
        input_layer_indices = list(range(internvl_num_layers))

        config = TextLayersEmbedder.Config(
            input_layer_indices=input_layer_indices,
            depth=depth,  # Number of transformer blocks in the pooling module
            hidden_size=internvl_hidden_dim,
            split_chunks_per_batch=-1,  # No chunking
            use_qknorm=True,
            num_heads=num_heads,  # Configurable number of attention heads
            ffn_dim_multiplier=ffn_dim_multiplier  # Configurable FFN multiplier
        )

        # Adjust num_heads to be compatible with hidden_size
        if internvl_hidden_dim % config.num_heads != 0:
            # Find a suitable number of heads
            for num_heads in [16, 24, 32, 40, 48, 64]:
                if internvl_hidden_dim % num_heads == 0:
                    config.num_heads = num_heads
                    break
            else:
                # Fallback: use 8 heads (most models are divisible by 8)
                config.num_heads = 8

        self.layerwise_attention_pooling = TextLayersEmbedder(config)

        # Move to correct device and dtype
        self.layerwise_attention_pooling = self.layerwise_attention_pooling.to(device=device, dtype=dtype)

        print(f"Added layerwise attention pooling module:")
        print(f"  Input layers: {len(input_layer_indices)} layers (indices: {input_layer_indices[:3]}...{input_layer_indices[-3:]})")
        print(f"  Hidden dim: {internvl_hidden_dim}")
        print(f"  Pooling depth: {config.depth}")
        print(f"  Attention heads: {config.num_heads}")
        print(f"  Device: {device}")

        # Initialize the module properly
        for module in self.layerwise_attention_pooling.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # Standard LayerNorm initialization
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def add_dual_layerwise_attention_pooling(self, internvl_num_layers=None, internvl_hidden_dim=None,
                                           depth=4, num_heads=32, ffn_dim_multiplier=1.3):
        """
        Adds dual layerwise attention pooling modules for processing text and image tokens separately.
        This allows the model to leverage specialized processing for different token types.

        Args:
            internvl_num_layers: Number of layers in the InternVL model (e.g., 48 for InternVL3-8B)
            internvl_hidden_dim: Hidden dimension of InternVL layers
            depth: Number of transformer blocks in each pooling module
            num_heads: Number of attention heads in each pooling module
            ffn_dim_multiplier: FFN dimension multiplier for each pooling module
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Default values for InternVL3-8B if not provided
        if internvl_num_layers is None:
            internvl_num_layers = 48  # InternVL3-8B has 48 layers
        if internvl_hidden_dim is None:
            internvl_hidden_dim = self.params.internvl_in_dim

        # Configuration for layerwise attention pooling
        # Use all layers from the MLLM
        input_layer_indices = list(range(internvl_num_layers))

        config = TextLayersEmbedder.Config(
            input_layer_indices=input_layer_indices,
            depth=depth,  # Number of transformer blocks in each pooling module
            hidden_size=internvl_hidden_dim,
            split_chunks_per_batch=-1,  # No chunking
            use_qknorm=True,
            num_heads=num_heads,  # Configurable number of attention heads
            ffn_dim_multiplier=ffn_dim_multiplier  # Configurable FFN multiplier
        )

        # Adjust num_heads to be compatible with hidden_size
        if internvl_hidden_dim % config.num_heads != 0:
            # Find a suitable number of heads
            for num_heads in [16, 24, 32, 40, 48, 64]:
                if internvl_hidden_dim % num_heads == 0:
                    config.num_heads = num_heads
                    break
            else:
                # Fallback: use 8 heads (most models are divisible by 8)
                config.num_heads = 8

        # Create separate LAP modules for text and image tokens
        self.text_layerwise_attention_pooling = TextLayersEmbedder(config)
        self.image_layerwise_attention_pooling = TextLayersEmbedder(config)

        # CRITICAL: Reset parameters with different seeds to ensure different initialization
        self.text_layerwise_attention_pooling.reset_parameters_with_seed(42)
        self.image_layerwise_attention_pooling.reset_parameters_with_seed(1337)

        # Move to correct device and dtype
        self.text_layerwise_attention_pooling = self.text_layerwise_attention_pooling.to(device=device, dtype=dtype)
        self.image_layerwise_attention_pooling = self.image_layerwise_attention_pooling.to(device=device, dtype=dtype)

        print(f"Added dual layerwise attention pooling modules:")
        print(f"  Input layers: {len(input_layer_indices)} layers (indices: {input_layer_indices[:3]}...{input_layer_indices[-3:]})")
        print(f"  Hidden dim: {internvl_hidden_dim}")
        print(f"  Pooling depth: {config.depth}")
        print(f"  Attention heads: {config.num_heads}")
        print(f"  Device: {device}")
        print(f"  🔥 DUAL LAP: Separate specialized processing for text and image tokens")
        print(f"  ✅ Text LAP initialized with seed 42")
        print(f"  ✅ Image LAP initialized with seed 1337")

        # Verify that parameters are actually different
        text_params = list(self.text_layerwise_attention_pooling.parameters())
        image_params = list(self.image_layerwise_attention_pooling.parameters())

        if text_params and image_params and not text_params[0].is_meta:
            # Check first parameter as a representative
            params_different = not torch.equal(text_params[0].data, image_params[0].data)
            if params_different:
                print(f"  🎯 Verified: Text and Image LAP have different parameter values")
            else:
                print(f"  ⚠️  Warning: Text and Image LAP have identical parameters - may affect training")

        print(f"  📊 Total parameters per LAP: {sum(p.numel() for p in text_params):,}")

    def add_dual_layerwise_attention_pooling_v2(self, num_text_layers, internvl_hidden_dim,
                                                 depth=4, num_heads=32, ffn_dim_multiplier=1.3,
                                                 num_image_layers=None):
        """
        Adds dual layerwise attention pooling modules with independent layer selection for text and image tokens.
        This version supports different numbers of layers for text vs image LAP modules.

        Args:
            num_text_layers: Number of layers for text LAP (required)
            internvl_hidden_dim: Hidden dimension of InternVL layers (required)
            depth: Number of transformer blocks in each pooling module
            num_heads: Number of attention heads in each pooling module
            ffn_dim_multiplier: FFN dimension multiplier for each pooling module
            num_image_layers: Number of layers for image LAP (if None, uses same as text)
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Use same layer count for image if not specified
        if num_image_layers is None:
            num_image_layers = num_text_layers

        # Configuration for text LAP
        text_input_layer_indices = list(range(num_text_layers))
        text_config = TextLayersEmbedder.Config(
            input_layer_indices=text_input_layer_indices,
            depth=depth,
            hidden_size=internvl_hidden_dim,
            split_chunks_per_batch=-1,
            use_qknorm=True,
            num_heads=num_heads,
            ffn_dim_multiplier=ffn_dim_multiplier
        )

        # Configuration for image LAP
        image_input_layer_indices = list(range(num_image_layers))
        image_config = TextLayersEmbedder.Config(
            input_layer_indices=image_input_layer_indices,
            depth=depth,
            hidden_size=internvl_hidden_dim,
            split_chunks_per_batch=-1,
            use_qknorm=True,
            num_heads=num_heads,
            ffn_dim_multiplier=ffn_dim_multiplier
        )

        # Adjust num_heads to be compatible with hidden_size for text LAP
        if internvl_hidden_dim % text_config.num_heads != 0:
            for num_heads_candidate in [16, 24, 32, 40, 48, 64]:
                if internvl_hidden_dim % num_heads_candidate == 0:
                    text_config.num_heads = num_heads_candidate
                    break
            else:
                text_config.num_heads = 8

        # Adjust num_heads for image LAP (use same value as text for consistency)
        image_config.num_heads = text_config.num_heads

        # Create separate LAP modules for text and image tokens
        self.text_layerwise_attention_pooling = TextLayersEmbedder(text_config)
        self.image_layerwise_attention_pooling = TextLayersEmbedder(image_config)

        # CRITICAL: Reset parameters with different seeds to ensure different initialization
        self.text_layerwise_attention_pooling.reset_parameters_with_seed(42)
        self.image_layerwise_attention_pooling.reset_parameters_with_seed(1337)

        # Move to correct device and dtype
        self.text_layerwise_attention_pooling = self.text_layerwise_attention_pooling.to(device=device, dtype=dtype)
        self.image_layerwise_attention_pooling = self.image_layerwise_attention_pooling.to(device=device, dtype=dtype)

        print(f"Added dual layerwise attention pooling modules (v2 - independent layer selection):")
        print(f"  TEXT LAP:")
        print(f"    Input layers: {len(text_input_layer_indices)} layers")
        print(f"    Layer indices: {text_input_layer_indices[:3]}...{text_input_layer_indices[-3:] if len(text_input_layer_indices) > 6 else text_input_layer_indices}")
        print(f"  IMAGE LAP:")
        print(f"    Input layers: {len(image_input_layer_indices)} layers")
        print(f"    Layer indices: {image_input_layer_indices[:3]}...{image_input_layer_indices[-3:] if len(image_input_layer_indices) > 6 else image_input_layer_indices}")
        print(f"  SHARED CONFIG:")
        print(f"    Hidden dim: {internvl_hidden_dim}")
        print(f"    Pooling depth: {depth}")
        print(f"    Attention heads: {text_config.num_heads}")
        print(f"    Device: {device}")
        print(f"  🔥 DUAL LAP V2: Independent layer selection for text and image tokens")
        print(f"  ✅ Text LAP initialized with seed 42")
        print(f"  ✅ Image LAP initialized with seed 1337")

        # Verify that parameters are actually different
        text_params = list(self.text_layerwise_attention_pooling.parameters())
        image_params = list(self.image_layerwise_attention_pooling.parameters())

        if text_params and image_params and not text_params[0].is_meta:
            params_different = not torch.equal(text_params[0].data, image_params[0].data)
            if params_different:
                print(f"  🎯 Verified: Text and Image LAP have different parameter values")
            else:
                print(f"  ⚠️  Warning: Text and Image LAP have identical parameters - may affect training")

        print(f"  📊 Text LAP parameters: {sum(p.numel() for p in text_params):,}")
        print(f"  📊 Image LAP parameters: {sum(p.numel() for p in image_params):,}")
        print(f"  📊 Total LAP parameters: {sum(p.numel() for p in text_params) + sum(p.numel() for p in image_params):,}")

    def add_single_text_layerwise_attention_pooling(self, internvl_num_layers=None, internvl_hidden_dim=None,
                                           depth=4, num_heads=32, ffn_dim_multiplier=1.3):
        """
        Adds ONLY a text layerwise attention pooling module for processing text tokens.
        This is more efficient than dual LAP when you don't need separate image processing.

        Args:
            internvl_num_layers: Number of layers in the InternVL model (e.g., 48 for InternVL3-8B)
            internvl_hidden_dim: Hidden dimension of InternVL layers
            depth: Number of transformer blocks in the pooling module
            num_heads: Number of attention heads in the pooling module
            ffn_dim_multiplier: FFN dimension multiplier for the pooling module
        """
        # Get the device of the existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Default values for InternVL3-8B if not provided
        if internvl_num_layers is None:
            internvl_num_layers = 48  # InternVL3-8B has 48 layers
        if internvl_hidden_dim is None:
            internvl_hidden_dim = self.params.internvl_in_dim

        # Configuration for layerwise attention pooling
        # Use all layers from the MLLM
        input_layer_indices = list(range(internvl_num_layers))

        config = TextLayersEmbedder.Config(
            input_layer_indices=input_layer_indices,
            depth=depth,  # Number of transformer blocks in the pooling module
            hidden_size=internvl_hidden_dim,
            split_chunks_per_batch=-1,  # No chunking
            use_qknorm=True,
            num_heads=num_heads,  # Configurable number of attention heads
            ffn_dim_multiplier=ffn_dim_multiplier  # Configurable FFN multiplier
        )

        # Adjust num_heads to be compatible with hidden_size
        if internvl_hidden_dim % config.num_heads != 0:
            # Find a suitable number of heads
            for num_heads in [16, 24, 32, 40, 48, 64]:
                if internvl_hidden_dim % num_heads == 0:
                    config.num_heads = num_heads
                    break
            else:
                # Fallback: use 8 heads (most models are divisible by 8)
                config.num_heads = 8

        # Create ONLY text LAP module (no image LAP)
        self.text_layerwise_attention_pooling = TextLayersEmbedder(config)

        # CRITICAL: Reset parameters with seed for reproducibility
        self.text_layerwise_attention_pooling.reset_parameters_with_seed(42)

        # Move to correct device and dtype
        self.text_layerwise_attention_pooling = self.text_layerwise_attention_pooling.to(device=device, dtype=dtype)

        print(f"Added single text layerwise attention pooling module:")
        print(f"  Input layers: {len(input_layer_indices)} layers (indices: {input_layer_indices[:3]}...{input_layer_indices[-3:]})")
        print(f"  Hidden dim: {internvl_hidden_dim}")
        print(f"  Pooling depth: {config.depth}")
        print(f"  Attention heads: {config.num_heads}")
        print(f"  Device: {device}")
        print(f"  🔥 SINGLE TEXT LAP: Only text tokens will be processed through LAP")
        print(f"  ✅ Text LAP initialized with seed 42")
        print(f"  ℹ️  Image LAP NOT created (saves memory - use ViT features directly)")

        text_params = list(self.text_layerwise_attention_pooling.parameters())
        print(f"  📊 Total parameters: {sum(p.numel() for p in text_params):,}")

    def add_pixel_decoder(self, input_dim, hidden_dim=1024, num_layers=3, output_channels=3, output_resolution=224):
        """
        Adds a pixel reconstruction decoder for auxiliary supervision during training.
        The decoder takes image tokens from the LAP output and reconstructs them back to pixel space.

        Args:
            input_dim: Input dimension from LAP output (InternVL hidden dimension)
            hidden_dim: Hidden dimension for decoder layers
            num_layers: Number of decoder layers
            output_channels: Number of output channels (3 for RGB)
            output_resolution: Output image resolution (e.g., 224 for 224x224)
        """
        # Get the device and dtype of existing model parameters
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Calculate the number of patches for the output resolution
        # Assuming 16x16 patches for 224x224 image = 14x14 = 196 patches
        patch_size = 16
        num_patches_per_side = output_resolution // patch_size
        num_patches = num_patches_per_side * num_patches_per_side

        # Build decoder layers
        decoder_layers = []

        # Input projection: from InternVL dimension to hidden dimension
        decoder_layers.extend([
            nn.LayerNorm(input_dim, eps=1e-6),
            nn.Linear(input_dim, hidden_dim, bias=True),
            nn.GELU()
        ])

        # Hidden layers
        for i in range(num_layers - 1):
            decoder_layers.extend([
                nn.Linear(hidden_dim, hidden_dim, bias=True),
                nn.LayerNorm(hidden_dim, eps=1e-6),
                nn.GELU(),
                nn.Dropout(0.1)
            ])

        # Output projection: from hidden dimension to patch embeddings
        # Each patch will be patch_size x patch_size x output_channels
        patch_embed_dim = patch_size * patch_size * output_channels
        decoder_layers.append(nn.Linear(hidden_dim, patch_embed_dim, bias=True))

        # Create the decoder network
        self.pixel_decoder_network = nn.Sequential(*decoder_layers)

        # Store decoder configuration
        self.pixel_decoder_config = {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'num_layers': num_layers,
            'output_channels': output_channels,
            'output_resolution': output_resolution,
            'patch_size': patch_size,
            'num_patches': num_patches,
            'patch_embed_dim': patch_embed_dim
        }

        # Move to correct device and dtype
        self.pixel_decoder_network = self.pixel_decoder_network.to(device=device, dtype=dtype)

        # Create a wrapper function for easier usage
        def pixel_decoder_forward(image_tokens):
            """
            Forward pass for pixel reconstruction decoder.

            Args:
                image_tokens: Tensor of shape (batch_size, num_image_tokens, input_dim)

            Returns:
                reconstructed_images: Tensor of shape (batch_size, output_channels, output_resolution, output_resolution)
            """
            batch_size, num_tokens, token_dim = image_tokens.shape
            original_dtype = image_tokens.dtype

            # Limit to the number of patches we can handle
            num_tokens_to_use = min(num_tokens, num_patches)
            tokens_subset = image_tokens[:, :num_tokens_to_use, :]  # (batch_size, num_patches, input_dim)

            # If we have fewer tokens than patches, pad with zeros (preserve dtype)
            if num_tokens_to_use < num_patches:
                padding = torch.zeros(
                    batch_size, num_patches - num_tokens_to_use, token_dim,
                    device=image_tokens.device, dtype=original_dtype
                )
                tokens_subset = torch.cat([tokens_subset, padding], dim=1)

            # Apply decoder network: (batch_size, num_patches, input_dim) -> (batch_size, num_patches, patch_embed_dim)
            decoded_patches = self.pixel_decoder_network(tokens_subset)

            # Ensure output maintains the original dtype
            if decoded_patches.dtype != original_dtype:
                decoded_patches = decoded_patches.to(original_dtype)

            # Reshape to patch format: (batch_size, num_patches, patch_embed_dim) -> (batch_size, num_patches, patch_size, patch_size, output_channels)
            decoded_patches = decoded_patches.view(
                batch_size, num_patches, patch_size, patch_size, output_channels
            )

            # Rearrange patches to form complete image
            # (batch_size, num_patches, patch_size, patch_size, output_channels) -> (batch_size, output_channels, output_resolution, output_resolution)
            decoded_patches = decoded_patches.view(
                batch_size, num_patches_per_side, num_patches_per_side, patch_size, patch_size, output_channels
            )

            # Combine patches: (batch_size, H_patches, W_patches, patch_size, patch_size, C) -> (batch_size, C, H, W)
            reconstructed_images = decoded_patches.permute(0, 5, 1, 3, 2, 4).contiguous()
            reconstructed_images = reconstructed_images.view(
                batch_size, output_channels, output_resolution, output_resolution
            )

            # Final dtype check to ensure consistency
            if reconstructed_images.dtype != original_dtype:
                reconstructed_images = reconstructed_images.to(original_dtype)

            return reconstructed_images

        # Assign the forward function as a method
        self.pixel_decoder = pixel_decoder_forward

        print(f"Added pixel reconstruction decoder:")
        print(f"  Input dim: {input_dim}")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Num layers: {num_layers}")
        print(f"  Output: {output_channels} channels, {output_resolution}x{output_resolution} resolution")
        print(f"  Patch size: {patch_size}x{patch_size}")
        print(f"  Num patches: {num_patches} ({num_patches_per_side}x{num_patches_per_side})")
        print(f"  Device: {device}")

        # Initialize the decoder weights
        for module in self.pixel_decoder_network.modules():
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for linear layers
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # Standard LayerNorm initialization
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)


    @property
    def attn_processors(self):
        # set recursively
        processors = {}  # type: dict[str, nn.Module]

        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors):
            if hasattr(module, "set_processor"):
                processors[f"{name}.processor"] = module.processor

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return processors

    def set_attn_processor(self, processor):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())

        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)

    def forward(
        self,
        img: Tensor,
        img_ids: Tensor,
        txt: Tensor,
        txt_ids: Tensor,
        timesteps: Tensor,
        y: Tensor,
        guidance: Tensor | None = None,
        ref_img: Tensor | None = None,
        ref_img_ids: Tensor | None = None,
    ) -> Tensor:
        if img.ndim != 3 or txt.ndim != 3:
            raise ValueError("Input img and txt tensors must have 3 dimensions.")

        # running on sequences img
        # print(img, "img type", img.dtype, "img shape", img.shape)
        img = self.img_in(img.to(dtype=self.img_in.weight.dtype))
        vec = self.time_in(timestep_embedding(timesteps, 256))
        if self.params.guidance_embed:
            if guidance is None:
                raise ValueError("Didn't get guidance strength for guidance distilled model.")
            vec = vec + self.guidance_in(timestep_embedding(guidance, 256))
        vec = vec + self.vector_in(y)

        # Robust handling of QwenVL embeddings to prevent NaN loss
        # QwenVL can have extreme values that cause numerical instability

        # # Step 1: Check for NaN/Inf in input
        # if torch.isnan(txt).any() or torch.isinf(txt).any():
        #     print(f"⚠️ NaN/Inf detected in QwenVL input!")
        #     print(f"txt range: [{txt.min().item():.3f}, {txt.max().item():.3f}]")
        #     # Replace NaN/Inf with zeros
        #     txt = torch.nan_to_num(txt, nan=0.0, posinf=10.0, neginf=-10.0)

        # print(txt.shape, txt.min(), txt.max(), torch.isnan(txt).any(), torch.isinf(txt).any(), "before processing")

        # Step 2: Clip extreme values to prevent overflow
        # txt = torch.clamp(txt, -50.0, 50.0)  # Reasonable bounds

        # Step 3: Scale down to T5-like range
        # txt = txt * 0.01  # Scale down large values
        # txt = self.qwenvl_norm(txt)  # Apply normalization
        # txt = torch.cat((txt, txt), dim=-1)

        # print(txt.shape, txt.min(), txt.max(), torch.isnan(txt).any(), torch.isinf(txt).any(), "after processing")
        # print(txt.shape, txt.min(), txt.max(), torch.isnan(txt).any(), torch.isinf(txt).any())
        # print(txt)
        # Step 4: Final safety check
        if torch.isnan(txt).any() or torch.isinf(txt).any():
            print(f"⚠️ NaN/Inf still detected after processing!")
            print(f"Replacing with zeros as fallback...")
            txt = torch.zeros_like(txt)

        # Debug: Check before projection
        # print(f"Before new_txt_in: range [{txt.min().item():.3f}, {txt.max().item():.3f}], has_nan: {torch.isnan(txt).any()}")

        # txt = self.new_txt_in(txt)

        # Debug: Check after projection
        # print(f"After new_txt_in: range [{txt.min().item():.3f}, {txt.max().item():.3f}], has_nan: {torch.isnan(txt).any()}")


        # Process through multimodal projector (LLaVA-style multimodal alignment)
        # Priority: qwenvl_projector (backward compatibility) > internvl_projector (new)
        if hasattr(self, 'qwenvl_projector') and self.qwenvl_projector is not None:
            txt = self.qwenvl_projector(txt)  # Apply QwenVL projector (existing functionality)
        elif hasattr(self, 'internvl_projector') and self.internvl_projector is not None:
            txt = self.internvl_projector(txt)  # Apply InternVL projector (new functionality)

        # Final projection to model hidden dimension
        txt = self.txt_in(txt)


        ids = torch.cat((txt_ids, img_ids), dim=1)

        # concat ref_img/img
        img_end = img.shape[1]
        if ref_img is not None:
            if isinstance(ref_img, tuple) or isinstance(ref_img, list):
                img_in = [img] + [self.img_in(ref) for ref in ref_img]
                img_ids = [ids] + [ref_ids for ref_ids in ref_img_ids]
                img = torch.cat(img_in, dim=1)
                ids = torch.cat(img_ids, dim=1)
            else:
                img = torch.cat((img, self.img_in(ref_img)), dim=1)
                ids = torch.cat((ids, ref_img_ids), dim=1)
        pe = self.pe_embedder(ids)

        for index_block, block in enumerate(self.double_blocks):
            if self.training and self.gradient_checkpointing:
                img, txt = torch.utils.checkpoint.checkpoint(
                    block,
                    img=img,
                    txt=txt,
                    vec=vec,
                    pe=pe,
                    use_reentrant=False,
                )
            else:
                img, txt = block(
                    img=img,
                    txt=txt,
                    vec=vec,
                    pe=pe
                )

        img = torch.cat((txt, img), 1)
        for block in self.single_blocks:
            if self.training and self.gradient_checkpointing:
                img = torch.utils.checkpoint.checkpoint(
                    block,
                    img, vec=vec, pe=pe,
                    use_reentrant=False
                )
            else:
                img = block(img, vec=vec, pe=pe)
        img = img[:, txt.shape[1] :, ...]
        # index img
        img = img[:, :img_end, ...]

        img = self.final_layer(img, vec)  # (N, T, patch_size ** 2 * out_channels)
        return img

    def add_text_token_attention_pooler(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Adds TextTokenAttentionPooling module for self-attention processing and averaging of text tokens.

        The module processes text tokens through multi-head self-attention to allow them to interact
        with each other, then averages the attention-processed tokens to create a single summary vector.

        Args:
            hidden_dim: Dimension of MLLM hidden states (e.g., 4096 for InternVL)
            num_heads: Number of attention heads for self-attention
            dropout: Dropout rate for attention weights
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        self.text_token_attention_pooler = TextTokenAttentionPooling(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        ).to(device=device, dtype=dtype)

        print(f"Added TextTokenAttentionPooling module:")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Num heads: {num_heads}")
        print(f"  Dropout: {dropout}")
        print(f"  Device: {device}")

    def add_text_token_self_attention_averaging(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Adds TextTokenSelfAttentionAveraging module for self-attention processing and averaging of text tokens.

        The module processes pre-filtered text tokens through multi-head self-attention to allow them to
        interact with each other, then averages the attention-processed tokens to create a single summary vector.

        Args:
            hidden_dim: Dimension of MLLM hidden states (e.g., 4096 for InternVL)
            num_heads: Number of attention heads for self-attention
            dropout: Dropout rate for attention weights
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        self.text_token_self_attention_averaging = TextTokenSelfAttentionAveraging(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        ).to(device=device, dtype=dtype)

        print(f"Added TextTokenSelfAttentionAveraging module:")
        print(f"  Hidden dim: {hidden_dim}")
        print(f"  Num heads: {num_heads}")
        print(f"  Dropout: {dropout}")
        print(f"  Device: {device}")


class TextTokenAttentionPooling(nn.Module):
    """
    Attention-based pooling to summarize text tokens from MLLM last layer into a single feature vector.

    This module applies multi-head attention to identify and weight the most important text tokens,
    then produces a single summarized feature vector to replace CLIP embeddings.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Args:
            hidden_dim: Dimension of MLLM hidden states (e.g., 4096 for InternVL)
            num_heads: Number of attention heads
            dropout: Dropout rate for attention weights
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"

        # Multi-head attention components
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Learnable query vector for pooling (similar to class token in ViT)
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.dropout = nn.Dropout(dropout)
        self.scale = (self.head_dim) ** -0.5

        # Layer normalization for stability
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_features: torch.Tensor, text_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Apply attention pooling to text token features.

        Args:
            text_features: Text token features [batch_size, num_text_tokens, hidden_dim]
            text_mask: Boolean mask for valid text tokens [batch_size, num_text_tokens]
                      True for valid text tokens, False for padding/image tokens

        Returns:
            pooled_features: Single summary vector per batch [batch_size, hidden_dim]
        """
        batch_size, num_tokens, hidden_dim = text_features.shape

        # Expand pooling query for batch
        pool_query = self.pool_query.expand(batch_size, 1, hidden_dim)  # [batch_size, 1, hidden_dim]

        # Compute attention from pooling query to text tokens
        Q = self.query(pool_query)  # [batch_size, 1, hidden_dim]
        K = self.key(text_features)   # [batch_size, num_tokens, hidden_dim]
        V = self.value(text_features) # [batch_size, num_tokens, hidden_dim]

        # Reshape for multi-head attention
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, 1, head_dim]
        K = K.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, num_tokens, head_dim]
        V = V.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, num_tokens, head_dim]

        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [batch_size, num_heads, 1, num_tokens]

        # Apply text mask to attention scores (set non-text tokens to large negative value)
        if text_mask is not None:
            # Expand mask for multi-head attention
            mask = text_mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, num_tokens]
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))

        # Softmax over text tokens dimension
        attn_weights = torch.softmax(attn_scores, dim=-1)  # [batch_size, num_heads, 1, num_tokens]
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attended = torch.matmul(attn_weights, V)  # [batch_size, num_heads, 1, head_dim]

        # Reshape and project
        attended = attended.transpose(1, 2).contiguous().view(batch_size, 1, hidden_dim)  # [batch_size, 1, hidden_dim]
        output = self.out_proj(attended)  # [batch_size, 1, hidden_dim]

        # Apply layer norm and squeeze
        output = self.norm(output.squeeze(1))  # [batch_size, hidden_dim]

        return output


class TextTokenSelfAttentionAveraging(nn.Module):
    """
    Self-attention module that processes text tokens and averages them to produce a summary feature.

    This module applies multi-head self-attention to the text tokens to allow them to interact
    and understand each other's context, then averages the processed tokens to create a single
    summarized feature vector to replace CLIP embeddings.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        """
        Args:
            hidden_dim: Dimension of MLLM hidden states (e.g., 4096 for InternVL)
            num_heads: Number of attention heads
            dropout: Dropout rate for attention weights
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"

        # Multi-head self-attention components
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = (self.head_dim) ** -0.5

        # Layer normalization for stability
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, text_features: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Apply self-attention to text tokens and then average them to get the final feature.

        Args:
            text_features: Text token features [batch_size, num_text_tokens, hidden_dim]
                          Note: These should be pre-filtered to contain ONLY text tokens
                          May contain padding tokens for batched processing
            attention_mask: Boolean mask [batch_size, num_text_tokens] where True = valid token, False = padding
                           If None, assumes all tokens are valid (no padding)

        Returns:
            pooled_features: Single summary vector per batch [batch_size, hidden_dim]
        """
        batch_size, num_tokens, hidden_dim = text_features.shape

        # Ensure input dtype consistency for mixed precision training
        target_dtype = text_features.dtype

        # Apply self-attention: each text token attends to all other text tokens
        Q = self.query(text_features)  # [batch_size, num_tokens, hidden_dim]
        K = self.key(text_features)    # [batch_size, num_tokens, hidden_dim]
        V = self.value(text_features)  # [batch_size, num_tokens, hidden_dim]

        # Reshape for multi-head attention
        Q = Q.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores (each token attends to all tokens)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Apply attention mask if provided (mask out padding tokens)
        if attention_mask is not None:
            # Convert boolean mask to float mask with same dtype as input: 0.0 for valid tokens, -inf for padding
            mask = attention_mask.to(dtype=target_dtype)  # [batch_size, num_tokens]
            mask = (1.0 - mask) * -10000.0  # -inf where mask is False (padding)
            mask = mask.unsqueeze(1).unsqueeze(1)  # [batch_size, 1, 1, num_tokens]
            attn_scores = attn_scores + mask  # Broadcast mask to all attention heads

        # Softmax over key dimension
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Ensure attention weights have the same dtype as V for matrix multiplication
        attn_weights = attn_weights.to(dtype=V.dtype)

        # Apply attention to values
        attended = torch.matmul(attn_weights, V)

        # Reshape and project
        attended = attended.transpose(1, 2).contiguous().view(batch_size, num_tokens, hidden_dim)
        attended = self.out_proj(attended)

        # Apply layer norm to each token
        attended = self.norm(attended)

        # Masked averaging: only average over valid tokens (not padding)
        if attention_mask is not None:
            # Zero out padding tokens before averaging (use same dtype as input)
            mask = attention_mask.unsqueeze(-1).to(dtype=attended.dtype)  # [batch_size, num_tokens, 1]
            attended = attended * mask  # Zero out padding tokens

            # Compute average only over valid tokens (use same dtype as input)
            valid_token_counts = attention_mask.sum(dim=1, keepdim=True).to(dtype=attended.dtype)  # [batch_size, 1]
            pooled_output = attended.sum(dim=1) / valid_token_counts.clamp(min=1.0)  # [batch_size, hidden_dim]
        else:
            # Simple average since input contains only text tokens (no padding)
            pooled_output = attended.mean(dim=1)  # [batch_size, hidden_dim]

        return pooled_output

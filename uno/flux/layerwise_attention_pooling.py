import torch
from torch import nn
from dataclasses import dataclass
from einops import rearrange


class SimpleTransformerBlock(nn.Module):
    """
    A simple transformer block using standard PyTorch components.
    Equivalent to the original TransformerBlock but without external dependencies.
    """

    def __init__(self, dim, n_heads, ffn_dim_multiplier=1.3, qkv_bias=True, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        # place to store last computed attention weights for external inspection/hooks
        self.last_attn = None

        # Pre-norm
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)

        # Multi-head self-attention
        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.o_proj = nn.Linear(dim, dim, bias=True)

        # Pre-norm for MLP
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)

        # MLP
        mlp_dim = int(dim * ffn_dim_multiplier)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim, bias=True),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch, seq_len, dim)

        # Self-attention with residual connection
        residual = x
        x = self.norm1(x)

        batch_size, seq_len, _ = x.shape

        # Compute Q, K, V
        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        # store a detached copy of attention weights so external hooks can read them
        # keep it on CPU to avoid accidental device retention during visualization
        try:
            self.last_attn = attn_weights.detach().cpu()
        except Exception:
            # best-effort: if detach to CPU fails, keep a detached tensor on the same device
            self.last_attn = attn_weights.detach()

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)
        attn_output = self.o_proj(attn_output)

        x = residual + self.dropout(attn_output)

        # MLP with residual connection
        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)

        return x


class TextLayersEmbedder(nn.Module):
    """Project all layers (e.g. 32) of LLM features into 1 "summarized" feature that all DiT layers condition on.
    """
    @dataclass
    class Config:
        input_layer_indices: list[int] # input layers from LLM
        depth: int # number of transformer blocks
        hidden_size: int # hidden dimension of LLM features
        split_chunks_per_batch: int = -1 # max number of tokens in a batch
        use_qknorm: bool = True
        num_heads: int = 32
        ffn_dim_multiplier: float = 1.3

    @staticmethod
    def configtype():
        return TextLayersEmbedder.Config

    def __init__(self, config: Config):
        super().__init__()
        self.split_chunks_per_batch = config.split_chunks_per_batch
        self.layers = nn.ModuleDict()
        self.gradient_checkpointing = False  # Enable gradient checkpointing for memory efficiency

        for n in range(config.depth):
            # Use our simple transformer block implementation
            self.layers[f"block_{n}"] = SimpleTransformerBlock(
                dim=config.hidden_size,
                n_heads=config.num_heads,
                ffn_dim_multiplier=config.ffn_dim_multiplier,
                qkv_bias=True,
                dropout=0.1
            )

        # learnable pooling layers maps num_input_layers -> 1
        self.input_layer_indices = config.input_layer_indices
        self.mlp = nn.Linear(len(config.input_layer_indices), 1)
        # self.norm = nn.LayerNorm(config.hidden_size)

    def reset_parameters_with_seed(self, seed=None):
        """Reset all parameters with optional seed for reproducible initialization"""
        if seed is not None:
            import torch
            import random
            import numpy as np

            # Save current states
            torch_state = torch.get_rng_state()
            python_state = random.getstate()
            numpy_state = np.random.get_state()

            # Set seed
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)

        # Reset all parameters - but use different initialization for each type
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                # For LayerNorm, use slight variation to make them different
                if seed is not None:
                    # Add small random variation to weights while keeping them close to 1
                    nn.init.ones_(module.weight)
                    with torch.no_grad():
                        module.weight.add_(torch.randn_like(module.weight) * 0.01)
                else:
                    nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        if seed is not None:
            # Restore states
            torch.set_rng_state(torch_state)
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def forward(self, x: torch.Tensor, use_triton: bool = False) -> torch.Tensor:
        """
        x: ( batch_size*seq_len, num_layers, hidden_dim )
        attn_bias: xformers BlockDiagonalMask
        """
        for n in range(len(self.layers)):
            # shape = [batch*seq_len, num_layers, hidden_dim]
            if self.training and self.gradient_checkpointing:
                # Use gradient checkpointing to save memory during training
                x = torch.utils.checkpoint.checkpoint(
                    self.layers[f"block_{n}"],
                    x,
                    use_reentrant=False
                )
            else:
                x = self.layers[f"block_{n}"](x)

        # reshape to project from num_layers -> 1
        x = rearrange(x, "b l d -> b d l")
        # (pseudo_batch, hidden_dim, 1)
        x = self.mlp(x)
        x = rearrange(x, " b d l -> b l d")
        # # FIXME: normalization?
        # x = self.norm(x)
        return x

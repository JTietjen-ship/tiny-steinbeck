import math
import torch
import torch.nn as nn


def sinusoidal_encoding(seq_len: int, d_model: int, device=None, dtype=None) -> torch.Tensor:
    """Return (seq_len, d_model) sinusoidal positional encodings."""
    pe = torch.zeros(seq_len, d_model, device=device, dtype=dtype)
    positions = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=dtype)
        * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe


class SelfAttention(nn.Module):
    """Single-head causal self-attention.

    Input:  (B, T, D)
    Output: (B, T, D)
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        # (d_model, d_model) weights
        # (d_model,) biases
        # operates only on last dim of input

        # separate dropouts for attention and residual output
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        Q = self.q_proj(x)  # (B, T, D)
        K = self.k_proj(x)  # (B, T, D)
        V = self.v_proj(x)  # (B, T, D)
        

        # Scaled dot-product attention scores: (B, T, T)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(D)

        # Causal mask: prevent attending to future positions.
        # Only keeps attention scores above diagonal
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # softmax along last axis (normalizes over keys)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ V  # (B, T, D)
        out = self.out_proj(out)
        out = self.resid_dropout(out)
        return out

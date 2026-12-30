import torch
import torch.nn as nn
import math

def sinusoidal_encoding(seq_len, d_model): # for positional encodings
    pe = torch.zeros(seq_len, d_model)

    positions = torch.arange(seq_len).unsqueeze(1)

    div_term = torch.exp(
        torch.arange(0, d_model, 2) * 
        (-math.log(10000.0) / d_model)
    )

    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)

    return pe

# TODO: Eventually implement RoPE (takes pairs of tokens into account)

class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        # (d_model, d_model) weights
        # (d_model,) biases
        # operates only on last dim of input

    def forward(self, x):
        Q = self.W_Q
        K = self.W_K
        V = self.W_V

        scores = (Q @ K.transpose(-2, 1)) / math.sqrt(x.size(-1))

        # upper triangular mask (diagonal set to 0)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        return attn @ V

        # XW_^T will have shapes of (batch_size_of_seqs, tokens_per_seq, d_model)
        # (B, T, d_model)
        # at inference, apply self-attention to T tokens
        # (B = 1, T = context window) at inference


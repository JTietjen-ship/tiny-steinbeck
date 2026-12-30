import torch
import torch.nn as nn

try:
    from .attention import SelfAttention, sinusoidal_encoding
except ImportError:  # allow running as a loose script/module from repo root
    try:
        from model.attention import SelfAttention, sinusoidal_encoding
    except ImportError:
        from attention import SelfAttention, sinusoidal_encoding


class TinySteinbeck(nn.Module):
    """Minimal single-block causal language model."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int, dropout: float = 0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.attn = SelfAttention(d_model, dropout=dropout)
        self.ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying is a small quality/param win for tiny models.
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        Args:
            idx: (B, T) token ids
            targets: (B, T) token ids (optional)

        Returns:
            logits: (B, T, vocab_size)
            loss: scalar tensor if targets provided, else None
        """
        B, T = idx.shape
        if T > self.max_len:
            raise ValueError(f"Sequence length {T} exceeds max_len {self.max_len}")

        x = self.tok_emb(idx)  # (B, T, D)
        pos = sinusoidal_encoding(T, self.d_model, device=x.device, dtype=x.dtype)  # (T, D)
        x = x + pos.unsqueeze(0)  # broadcast over batch

        x = x + self.attn(x)  # simple residual
        x = self.ln(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(B * T, -1), # "view" reshapes tensor without copying its data
                targets.view(B * T),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0):
        """Autoregressively generate tokens.

        Args:
            idx: (B, T) starting context
            max_new_tokens: number of tokens to sample
            temperature: sampling temperature (<=0 means greedy)
        """
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_len :] # keep only the last max_len tokens in context window
            logits, _ = self(idx_cond) # forward call, (B, T_cond, vocab_size)
            logits = logits[:, -1, :]  # (B, vocab_size), only last position for each seq

            if temperature <= 0: # greedy: picks highest-scoring next token
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else: # sampling: scores -> probabilities, samples one token id per seq
                probs = torch.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            # concat. starting context and generated tokens (max_new_tokens) in each batch
            idx = torch.cat([idx, next_id], dim=1)
        return idx

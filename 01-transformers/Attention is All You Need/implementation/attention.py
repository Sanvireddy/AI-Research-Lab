import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    """One causal self-attention head."""

    def __init__(self, n_embd, head_size, block_size, dropout=0.2):
        super().__init__()
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        # Causal mask registered as a buffer (not a parameter — not updated by optimiser)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q = self.query(x)   # (B, T, head_size)
        k = self.key(x)     # (B, T, head_size)
        v = self.value(x)   # (B, T, head_size)

        # Scaled dot-product attention
        head_size   = q.shape[-1]
        att         = q @ k.transpose(-2, -1) * head_size ** -0.5   # (B, T, T)
        att         = att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        att         = F.softmax(att, dim=-1)
        att         = self.dropout(att)

        return att @ v   # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """num_heads parallel attention heads whose outputs are concatenated then projected."""

    def __init__(self, num_heads, n_embd, head_size, block_size, dropout=0.2):
        super().__init__()
        self.heads   = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)
        ])
        self.proj    = nn.Linear(n_embd, n_embd)   # output projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Concatenate outputs from all heads along the channel dimension
        out = torch.cat([h(x) for h in self.heads], dim=-1)   # (B, T, n_embd)
        return self.dropout(self.proj(out))

import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    """One attention head, used for self-attention and cross-attention.

    causal=True  (decoder): a position can't look at later positions.
    causal=False (encoder): every position can look at the whole sentence.
    """

    def __init__(self, n_embd, head_size, block_size, dropout=0.2, causal=True):
        super().__init__()
        self.query   = nn.Linear(n_embd, head_size, bias=False)
        self.key     = nn.Linear(n_embd, head_size, bias=False)
        self.value   = nn.Linear(n_embd, head_size, bias=False)
        self.causal = causal
        # Causal mask registered as a buffer (not a parameter — not updated by optimiser)
        if causal:
            self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None, context=None):
        """
        x:        (B, T, n_embd), where the queries come from
        context:  (B, S, n_embd), where keys and values come from.
                  None means self-attention (context is x). The encoder output makes it cross-attention.
        pad_mask: (B, S) bool for the context, True on real tokens and False on padding
        """
        if context is None:
            context = x
        T = x.shape[1]
        q = self.query(x)         # (B, T, head_size)
        k = self.key(context)     # (B, S, head_size)
        v = self.value(context)   # (B, S, head_size)

        # Scaled dot-product attention
        head_size   = q.shape[-1]
        att         = q @ k.transpose(-2, -1) * head_size ** -0.5   # (B, T, S)
        if self.causal:
            att     = att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        if pad_mask is not None:
            # (B, 1, S): no position may attend to a padding token
            att     = att.masked_fill(~pad_mask[:, None, :], float('-inf'))
        att         = F.softmax(att, dim=-1)
        att         = self.dropout(att)

        return att @ v   # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """num_heads parallel attention heads whose outputs are concatenated then projected."""

    def __init__(self, num_heads, n_embd, head_size, block_size, dropout=0.2, causal=True):
        super().__init__()
        self.heads   = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout, causal) for _ in range(num_heads)
        ])
        self.proj    = nn.Linear(n_embd, n_embd)   # output projection
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None, context=None):
        # Concatenate outputs from all heads along the channel dimension
        out = torch.cat([h(x, pad_mask, context) for h in self.heads], dim=-1)   # (B, T, n_embd)
        return self.dropout(self.proj(out))

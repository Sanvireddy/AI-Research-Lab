import torch
import torch.nn as nn
from attention import MultiHeadAttention
import torch.nn.functional as F

class FeedForward(nn.Module):
    """Per-token MLP applied independently at every position."""

    def __init__(self, n_embd, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # expand (factor of 4 from original paper)
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),   # project back
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: Multi-Head Attention followed by FeedForward,
    each wrapped in a residual connection with Pre-LayerNorm.    """

    def __init__(self, num_heads, n_embd, block_size, dropout=0.2, causal=True):
        super().__init__()
        head_size  = n_embd // num_heads
        self.attn  = MultiHeadAttention(num_heads, n_embd, head_size, block_size, dropout, causal)
        self.ffwd  = FeedForward(n_embd, dropout)
        self.ln1   = nn.LayerNorm(n_embd)
        self.ln2   = nn.LayerNorm(n_embd)

    def forward(self, x, pad_mask=None):
        # Pre-LN: normalise → sublayer → add residual
        x = x + self.attn(self.ln1(x), pad_mask)   # communication (attention)
        x = x + self.ffwd(self.ln2(x))   # computation   (per-token MLP)
        return x

class Decoder(nn.Module):
    """
    Character-level decoder-only (GPT-style) causal Transformer.

    Architecture:
        token embedding + positional embedding
        → n_layer × Block
        → LayerNorm
        → linear head → logits
    """

    def __init__(self, vocab_size, n_embd, num_heads, n_layer, block_size, dropout=0.2):
        super().__init__()
        self.block_size = block_size
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks   = nn.Sequential(*[
            Block(num_heads, n_embd, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f     = nn.LayerNorm(n_embd)          # final layer norm
        self.lm_head  = nn.Linear(n_embd, vocab_size)  # language model head
        # Small init keeps the first logits near zero, so the starting loss is about ln(vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)                              # (B, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, n_embd)
        x       = tok_emb + pos_emb                                      # (B, T, n_embd)

        x       = self.blocks(x)                                         # (B, T, n_embd)
        x       = self.ln_f(x)                                           # (B, T, n_embd)
        logits  = self.lm_head(x)                                        # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Autoregressively sample max_new_tokens tokens appended to idx."""
        for _ in range(max_new_tokens):
            # Crop context to block_size (positional embeddings have a fixed max length)
            idx_cond  = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :]               # last time-step → (B, vocab_size)
            probs     = F.softmax(logits, dim=-1)
            idx_next  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat([idx, idx_next], dim=1)
        return idx


class Encoder(nn.Module):
    """
    Transformer encoder: reads the whole source sentence.

    Architecture:
        token embedding + positional embedding
        → n_layer × Block (non-causal self-attention, padding ignored)
        → LayerNorm

    Returns one vector per source token, (B, S, n_embd). There is no output head:
    the decoder reads these vectors through cross-attention.
    block_size is the longest sentence it accepts.
    """

    def __init__(self, vocab_size, n_embd, num_heads, n_layer, block_size, dropout=0.2):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout  = nn.Dropout(dropout)
        # ModuleList rather than Sequential, because each block also takes the mask
        self.blocks   = nn.ModuleList([
            Block(num_heads, n_embd, block_size, dropout, causal=False) for _ in range(n_layer)
        ])
        self.ln_f     = nn.LayerNorm(n_embd)
        self.apply(Decoder._init_weights)

    def forward(self, idx, pad_mask=None):
        B, S = idx.shape
        pos = torch.arange(S, device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x, pad_mask)
        return self.ln_f(x)

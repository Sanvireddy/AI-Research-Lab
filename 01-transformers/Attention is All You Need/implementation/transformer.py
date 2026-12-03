"""The full encoder-decoder Transformer for translation."""
import torch
import torch.nn as nn

from attention import MultiHeadAttention
from model import Decoder, Encoder, FeedForward


class DecoderBlock(nn.Module):
    """Masked self-attention, then cross-attention, then FeedForward (all Pre-LN)."""

    def __init__(self, num_heads, n_embd, block_size, dropout=0.2):
        super().__init__()
        head_size = n_embd // num_heads
        self.self_attn  = MultiHeadAttention(num_heads, n_embd, head_size, block_size, dropout, causal=True)
        # Not causal: every target position may look at the whole source sentence
        self.cross_attn = MultiHeadAttention(num_heads, n_embd, head_size, block_size, dropout, causal=False)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)
        self.ln3  = nn.LayerNorm(n_embd)

    def forward(self, x, memory, src_mask=None, tgt_mask=None):
        x = x + self.self_attn(self.ln1(x), tgt_mask)
        # Queries from the decoder, keys and values from the encoder output (memory)
        x = x + self.cross_attn(self.ln2(x), src_mask, context=memory)
        x = x + self.ffwd(self.ln3(x))
        return x


class TranslationDecoder(nn.Module):
    """Like Decoder in model.py, but each block also reads the encoder output."""

    def __init__(self, vocab_size, n_embd, num_heads, n_layer, block_size, dropout=0.2):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout  = nn.Dropout(dropout)
        self.blocks   = nn.ModuleList([
            DecoderBlock(num_heads, n_embd, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f     = nn.LayerNorm(n_embd)
        self.lm_head  = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, memory, src_mask=None, tgt_mask=None):
        pos = torch.arange(idx.shape[1], device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x, memory, src_mask, tgt_mask)
        return self.lm_head(self.ln_f(x))   # (B, T, vocab_size)


class Transformer(nn.Module):
    """
    src ──► Encoder ──► memory ─┐
    tgt_in ──────────► TranslationDecoder ──► logits

    Source embedding, target embedding and output projection share one weight matrix
    (section 3.4 of the paper), which works because both languages use one vocabulary.
    """

    def __init__(self, vocab_size, n_embd=256, num_heads=8, n_layer=3, block_size=100, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(vocab_size, n_embd, num_heads, n_layer, block_size, dropout)
        self.decoder = TranslationDecoder(vocab_size, n_embd, num_heads, n_layer, block_size, dropout)
        self.apply(Decoder._init_weights)
        self.decoder.token_embedding = self.encoder.token_embedding
        self.decoder.lm_head.weight  = self.encoder.token_embedding.weight

    # encode and decode are separate so that decoding can run the encoder only once
    def encode(self, src, src_mask=None):
        return self.encoder(src, src_mask)

    def decode(self, tgt_in, memory, src_mask=None, tgt_mask=None):
        return self.decoder(tgt_in, memory, src_mask, tgt_mask)

    def forward(self, src, tgt_in, src_mask=None, tgt_mask=None):
        return self.decode(tgt_in, self.encode(src, src_mask), src_mask, tgt_mask)

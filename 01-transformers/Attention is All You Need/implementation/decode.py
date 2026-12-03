"""Generating output from the trained Transformer, one token at a time."""
import torch

from data import BOS_ID, EOS_ID, PAD_ID


@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len=100):
    """Take the most likely next token until every sentence has produced EOS.

    Returns (B, T) ids starting with BOS. Positions after EOS are PAD.
    """
    model.eval()
    memory = model.encode(src, src_mask)   # the source is encoded only once
    out = torch.full((len(src), 1), BOS_ID, dtype=torch.long, device=src.device)
    done = torch.zeros(len(src), dtype=torch.bool, device=src.device)

    for _ in range(max_len - 1):
        logits = model.decode(out, memory, src_mask, out != PAD_ID)
        next_id = logits[:, -1].argmax(-1).masked_fill(done, PAD_ID)
        out = torch.cat([out, next_id[:, None]], dim=1)
        done |= next_id == EOS_ID
        if done.all():
            break
    return out

"""Sanity checks for the full encoder-decoder on a real Multi30k batch.

    python check_transformer.py    # run data.py first
"""
import math

import torch
import torch.nn.functional as F

from data import PAD_ID, get_loader, load_tokenizer
from transformer import Transformer


def loss_fn(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD_ID)


def main():
    torch.manual_seed(1337)
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_piece_size()
    batch = next(iter(get_loader("val", tokenizer, batch_size=4)))
    src, tgt_in, tgt_out = batch["src"], batch["tgt_in"], batch["tgt_out"]
    src_mask, tgt_mask = batch["src_mask"], batch["tgt_mask"]

    model = Transformer(vocab_size)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    # eval() turns dropout off, so two runs can be compared exactly
    model.eval()
    with torch.no_grad():
        out = model(src, tgt_in, src_mask, tgt_mask)
        assert out.shape == (*tgt_in.shape, vocab_size)
        print(f"output shape {tuple(out.shape)}")
        print(f"starting loss {loss_fn(out, tgt_out):.4f} (expected about ln({vocab_size}) = {math.log(vocab_size):.4f})")

        # 1. The decoder really reads the source
        other = src.roll(1, dims=0)
        assert not torch.allclose(model(other, tgt_in, src_mask.roll(1, 0), tgt_mask), out, atol=1e-5)
        print("output depends on the source: ok")

        # 2. Padding is ignored on both sides: same result alone or padded in a batch
        for i in range(len(src)):
            s, t = int(src_mask[i].sum()), int(tgt_mask[i].sum())
            alone = model(src[i:i + 1, :s], tgt_in[i:i + 1, :t], src_mask[i:i + 1, :s], tgt_mask[i:i + 1, :t])
            torch.testing.assert_close(alone[0], out[i, :t], atol=1e-4, rtol=1e-4)
        print("padding ignored: ok")

        # 3. Target self-attention is causal
        t = int(tgt_mask[0].sum())
        changed = tgt_in.clone()
        changed[0, t - 1] = 10
        again = model(src, changed, src_mask, tgt_mask)
        torch.testing.assert_close(again[0, :t - 1], out[0, :t - 1])
        assert not torch.allclose(again[0, t - 1], out[0, t - 1])
        print("target is causal: ok")

    # 4. Every weight gets a gradient (nothing is left unconnected)
    loss_fn(model(src, tgt_in, src_mask, tgt_mask), tgt_out).backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert not dead, dead
    print("all parameters get gradients: ok")

    # 5. It can memorise this one batch
    model = Transformer(vocab_size, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for step in range(151):
        loss = loss_fn(model(src, tgt_in, src_mask, tgt_mask), tgt_out)
        if step % 50 == 0:
            print(f"overfit step {step:3d}  loss {loss.item():.4f}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


if __name__ == "__main__":
    main()

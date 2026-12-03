"""Sanity checks for the encoder on a real Multi30k batch.

    python check_encoder.py    # run data.py first
"""
import torch

from data import PAD_ID, get_loader, load_tokenizer
from model import Decoder, Encoder


def main():
    torch.manual_seed(1337)
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_piece_size()
    batch = next(iter(get_loader("val", tokenizer, batch_size=4)))
    src, mask = batch["src"], batch["src_mask"]

    # eval() turns dropout off, so two runs can be compared exactly
    encoder = Encoder(vocab_size, n_embd=64, num_heads=4, n_layer=2, block_size=100).eval()
    with torch.no_grad():
        out = encoder(src, mask)
        assert out.shape == (*src.shape, 64)
        print(f"output shape {tuple(out.shape)}, source lengths {mask.sum(1).tolist()}")

        # 1. Padding is ignored: a sentence gives the same vectors alone or padded in a batch
        for i, n in enumerate(mask.sum(1).tolist()):
            alone = encoder(src[i:i + 1, :n], mask[i:i + 1, :n])
            torch.testing.assert_close(alone[0], out[i, :n], atol=1e-5, rtol=1e-5)
        print("padding ignored: ok")

        # 2. The mask is doing that work: without it, the shortest sentence changes
        i = int(mask.sum(1).argmin())
        n = int(mask[i].sum())
        assert n < src.shape[1], "batch has no padding to test with"
        assert not torch.allclose(encoder(src)[i, :n], out[i, :n], atol=1e-5)
        print("without the mask the result changes: ok")

        # 3. Not causal: changing the last token changes the first position's vector
        changed = src[:1].clone()
        last = int(mask[0].sum()) - 1
        changed[0, last] = PAD_ID + 10
        assert not torch.allclose(encoder(changed, mask[:1])[0, 0], out[0, 0])
        print("sees later tokens (not causal): ok")

        # 4. The decoder is still causal: changing the last token leaves earlier outputs alone
        decoder = Decoder(vocab_size, n_embd=64, num_heads=4, n_layer=2, block_size=100).eval()
        before, _ = decoder(src[:1, :last + 1])
        after, _ = decoder(changed[:, :last + 1])
        torch.testing.assert_close(before[:, :last], after[:, :last])
        print("decoder still causal: ok")


if __name__ == "__main__":
    main()

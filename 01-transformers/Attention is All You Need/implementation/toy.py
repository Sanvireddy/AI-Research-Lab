"""Toy test: can the full Transformer learn to copy or reverse a short sequence?

If it can't learn this in a few minutes, something is wired wrong.

    python toy.py             # copy
    python toy.py --reverse
"""
import argparse
import random

import torch
import torch.nn.functional as F

from data import BOS_ID, EOS_ID, PAD_ID, collate
from decode import greedy_decode
from transformer import Transformer

N_SYMBOLS = 20
FIRST_SYMBOL = 4                     # ids 0-3 are PAD, UNK, BOS, EOS
VOCAB_SIZE = FIRST_SYMBOL + N_SYMBOLS
MIN_LEN, MAX_LEN = 3, 10             # different lengths, so padding is tested too


def make_batch(batch_size, reverse, rng, device):
    items = []
    for _ in range(batch_size):
        seq = [rng.randrange(FIRST_SYMBOL, VOCAB_SIZE) for _ in range(rng.randint(MIN_LEN, MAX_LEN))]
        target = seq[::-1] if reverse else seq
        items.append((torch.tensor([BOS_ID] + seq + [EOS_ID]),
                      torch.tensor([BOS_ID] + target + [EOS_ID])))
    return {k: v.to(device) for k, v in collate(items).items()}


def exact_match(model, batch):
    """Share of sequences generated completely right, without seeing the target."""
    out = greedy_decode(model, batch["src"], batch["src_mask"], max_len=MAX_LEN + 4)
    correct = 0
    for generated, expected in zip(out[:, 1:].tolist(), batch["tgt_out"].tolist()):
        correct += [i for i in generated if i != PAD_ID] == [i for i in expected if i != PAD_ID]
    return correct / len(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()

    torch.manual_seed(1337)
    rng = random.Random(1337)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")

    model = Transformer(VOCAB_SIZE, n_embd=128, num_heads=4, n_layer=2, block_size=32,
                        dropout=0.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    test = make_batch(500, args.reverse, random.Random(0), device)   # fixed evaluation set
    print(f"task {'reverse' if args.reverse else 'copy'}, device {device}")

    for step in range(1, args.steps + 1):
        model.train()
        batch = make_batch(64, args.reverse, rng, device)
        logits = model(batch["src"], batch["tgt_in"], batch["src_mask"], batch["tgt_mask"])
        loss = F.cross_entropy(logits.flatten(0, 1), batch["tgt_out"].flatten(), ignore_index=PAD_ID)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 200 == 0:
            accuracy = exact_match(model, test)
            print(f"step {step:5d}  loss {loss.item():.4f}  exact match {accuracy:.1%}", flush=True)
            if accuracy >= 0.99:
                break

    sample = make_batch(1, args.reverse, random.Random(7), device)
    output = greedy_decode(model, sample["src"], sample["src_mask"], max_len=MAX_LEN + 4)
    print("input ", sample["src"][0].tolist())
    print("output", output[0].tolist())
    print("PASS" if exact_match(model, test) >= 0.99 else "FAIL: check the wiring")


if __name__ == "__main__":
    main()

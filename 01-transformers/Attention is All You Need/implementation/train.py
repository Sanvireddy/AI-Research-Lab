"""Train the character-level decoder on Tiny Shakespeare.

    python train.py --overfit    # sanity check: memorise one small batch
    python train.py              # full run
"""
import argparse
import math
from pathlib import Path

import torch

from model import Decoder

base_path = Path(__file__).resolve().parent

# Model and training settings
block_size = 256      # context length
batch_size = 64
n_embd     = 384
num_heads  = 6
n_layer    = 6
dropout    = 0.2
learning_rate = 3e-4
max_iters     = 5000
eval_interval = 500
eval_iters    = 200   # batches averaged for each loss estimate


def build_vocab(text):
    stoi = {c: i for i, c in enumerate(sorted(set(text)))}
    itos = {i: c for c, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    return [stoi[c] for c in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def get_batch(data, batch_size, block_size, device):
    """Random windows. y is x shifted by one, so every position has a target."""
    starts = torch.randint(len(data) - block_size, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, iters, device):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, batch_size, block_size, device))[1].item()
                  for _ in range(iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def overfit_one_batch(model, data, optimizer, device, steps=500):
    """Loss should go close to 0. If it can't, there's a bug."""
    x, y = get_batch(data, 4, block_size, device)
    model.train()
    for step in range(steps + 1):
        _, loss = model(x, y)
        if step % 50 == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true", help="memorise one batch and exit")
    parser.add_argument("--iters", type=int, default=max_iters)
    args = parser.parse_args()

    torch.manual_seed(1337)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")

    text = (base_path / "input.txt").read_text(encoding="utf-8")
    stoi, itos = build_vocab(text)
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    split = int(0.9 * len(data))
    splits = {"train": data[:split], "val": data[split:]}

    # Dropout is off for the overfit check so it can't hide the result
    model = Decoder(len(stoi), n_embd, num_heads, n_layer, block_size,
                    0.0 if args.overfit else dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"device {device}, vocab {len(stoi)}, {n_params / 1e6:.2f}M parameters")

    start = estimate_loss(model, splits, 10, device)
    print(f"starting loss {start['train']:.4f} (expected about ln({len(stoi)}) = {math.log(len(stoi)):.4f})")

    if args.overfit:
        overfit_one_batch(model, splits["train"], optimizer, device)
        return

    model.train()
    for step in range(args.iters):
        if step % eval_interval == 0 or step == args.iters - 1:
            losses = estimate_loss(model, splits, eval_iters, device)
            print(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}", flush=True)

        _, loss = model(*get_batch(splits["train"], batch_size, block_size, device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save({"model": model.state_dict(), "stoi": stoi}, base_path / "checkpoint.pt")

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(context, 500)[0].tolist(), itos))


if __name__ == "__main__":
    main()

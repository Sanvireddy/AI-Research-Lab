"""Train the Transformer to translate German to English on Multi30k.

    python data.py                 # once, to download the data
    python train_translation.py

Every setting used in the experiments is a flag, e.g.
    python train_translation.py --name no-smoothing --label-smoothing 0
"""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from data import PAD_ID, SRC, TGT, collate, get_loader, load_pairs, load_tokenizer, TranslationDataset
from decode import greedy_decode
from transformer import Transformer

base_path = Path(__file__).resolve().parent


def noam_lr(step, n_embd, warmup):
    """Section 5.3: rise linearly for `warmup` steps, then fall with 1/sqrt(step)."""
    step = max(step, 1)
    return n_embd ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def compute_loss(model, batch, label_smoothing=0.0, reduction="mean"):
    logits = model(batch["src"], batch["tgt_in"], batch["src_mask"], batch["tgt_mask"])
    return F.cross_entropy(logits.flatten(0, 1), batch["tgt_out"].flatten(), ignore_index=PAD_ID,
                           label_smoothing=label_smoothing, reduction=reduction)


@torch.no_grad()
def evaluate(model, loader, device):
    """Average loss per real token, without label smoothing so that runs are comparable."""
    model.eval()
    total, tokens = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        total += compute_loss(model, batch, reduction="sum").item()
        tokens += batch["tgt_mask"].sum().item()
    return total / tokens


def show_examples(model, tokenizer, device, n=3):
    pairs = load_pairs("val")[:n]
    batch = collate(TranslationDataset(pairs, tokenizer).items)
    out = greedy_decode(model, batch["src"].to(device), batch["src_mask"].to(device))
    for (source, reference), ids in zip(pairs, out.tolist()):
        print(f"  {SRC}:    {source}")
        print(f"  {TGT}:    {reference}")
        print(f"  model: {tokenizer.decode(ids)}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline", help="names the checkpoint and the log")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-embd", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--warmup", type=int, default=2000, help="the paper uses 4000 on far more data")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")

    tokenizer = load_tokenizer()
    train_loader = get_loader("train", tokenizer, args.batch_size)
    val_loader = get_loader("val", tokenizer, args.batch_size)

    config = dict(vocab_size=tokenizer.get_piece_size(), n_embd=args.n_embd, num_heads=args.heads,
                  n_layer=args.layers, block_size=100, dropout=args.dropout)
    model = Transformer(**config).to(device)
    # Adam settings and learning-rate schedule from section 5.3
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: noam_lr(step, args.n_embd, args.warmup))

    checkpoint = base_path / "checkpoints" / f"{args.name}.pt"
    log_file = base_path / "results" / f"{args.name}.csv"
    checkpoint.parent.mkdir(exist_ok=True)
    log_file.parent.mkdir(exist_ok=True)
    log_file.write_text("epoch,step,train_loss_smoothed,val_loss,val_perplexity,seconds\n")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"run {args.name}, device {device}, {n_params / 1e6:.2f}M parameters, "
          f"{len(train_loader)} steps per epoch")

    best, step = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = compute_loss(model, batch, args.label_smoothing)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
            step += 1

        train_loss = total / len(train_loader)
        val_loss = evaluate(model, val_loader, device)
        seconds = time.time() - start
        saved = val_loss < best
        if saved:
            best = val_loss
            torch.save({"model": model.state_dict(), "config": config, "args": vars(args),
                        "epoch": epoch, "val_loss": val_loss}, checkpoint)
        with open(log_file, "a", newline="") as f:
            csv.writer(f).writerow([epoch, step, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{math.exp(val_loss):.2f}", f"{seconds:.0f}"])
        print(f"epoch {epoch:2d}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"{seconds:.0f}s{'  saved' if saved else ''}", flush=True)

    print(f"\nbest val loss {best:.4f}, saved to {checkpoint}\n")
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    show_examples(model, tokenizer, device)


if __name__ == "__main__":
    main()

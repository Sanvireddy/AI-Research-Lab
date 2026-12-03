"""Translate a whole split with greedy decoding and score it with BLEU.

    python bleu.py                              # baseline checkpoint on val
    python bleu.py --split test                 # final number only, not for picking settings
    python bleu.py --sentence "Ein Hund läuft."  # translate one German sentence
"""
import argparse
from pathlib import Path

import sacrebleu
import torch

from data import TranslationDataset, collate, load_pairs, load_tokenizer
from decode import greedy_decode
from transformer import Transformer

base_path = Path(__file__).resolve().parent


def load_model(name, device):
    path = base_path / "checkpoints" / f"{name}.pt"
    checkpoint = torch.load(path, map_location=device)
    model = Transformer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def translate(model, tokenizer, sentences, device, batch_size=64):
    out = []
    for i in range(0, len(sentences), batch_size):
        # collate expects (source, target) pairs; the target is unused here
        items = TranslationDataset([(s, "") for s in sentences[i:i + batch_size]], tokenizer).items
        batch = collate(items)
        ids = greedy_decode(model, batch["src"].to(device), batch["src_mask"].to(device))
        out += tokenizer.decode(ids.tolist())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline", help="which checkpoint to load")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--sentence", help="translate this German sentence and exit")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")
    tokenizer = load_tokenizer()
    model = load_model(args.name, device)

    if args.sentence:
        print(translate(model, tokenizer, [args.sentence], device)[0])
        return

    pairs = load_pairs(args.split)
    sources = [s for s, _ in pairs]
    references = [t for _, t in pairs]
    translations = translate(model, tokenizer, sources, device)

    output = base_path / "results" / f"{args.name}.{args.split}.en.txt"
    output.parent.mkdir(exist_ok=True)
    output.write_text("\n".join(translations) + "\n", encoding="utf-8")

    # sacrebleu defaults: its own "13a" tokenization, case-sensitive
    bleu = sacrebleu.corpus_bleu(translations, [references])
    print(f"{args.name} on {args.split} ({len(pairs)} sentences, greedy)")
    print(bleu)
    print(f"translations saved to {output}")


if __name__ == "__main__":
    main()

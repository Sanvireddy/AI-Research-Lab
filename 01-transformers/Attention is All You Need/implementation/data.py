"""Multi30k German -> English data pipeline.

    python data.py    # download (first run only), build the tokenizer, check one batch
"""
import json
import urllib.request
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

base_path = Path(__file__).resolve().parent
data_path = base_path / "data"

URL = "https://huggingface.co/datasets/bentrevett/multi30k/resolve/main/{}.jsonl"
SPLITS = ("train", "val", "test")
SRC, TGT = "de", "en"
VOCAB_SIZE = 8000   # one subword vocabulary shared by both languages, as in the paper
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def download():
    data_path.mkdir(exist_ok=True)
    for split in SPLITS:
        path = data_path / f"{split}.jsonl"
        if not path.exists():
            print(f"downloading {split}.jsonl")
            partial = path.with_suffix(".part")   # so an interrupted download isn't reused
            urllib.request.urlretrieve(URL.format(split), partial)
            partial.rename(path)


def load_pairs(split):
    """List of (source sentence, target sentence)."""
    with open(data_path / f"{split}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return [(r[SRC].strip(), r[TGT].strip()) for r in rows]


def load_tokenizer(vocab_size=VOCAB_SIZE):
    """BPE tokenizer, trained once on the training split only (never val or test)."""
    model_file = data_path / f"spm_{vocab_size}.model"
    if not model_file.exists():
        sentences = (s for pair in load_pairs("train") for s in pair)
        spm.SentencePieceTrainer.train(
            sentence_iterator=sentences,
            model_prefix=str(model_file.with_suffix("")),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
            minloglevel=2,
        )
    return spm.SentencePieceProcessor(model_file=str(model_file))


class TranslationDataset(Dataset):
    """Each item is (source ids, target ids), both wrapped in BOS ... EOS."""

    def __init__(self, pairs, tokenizer):
        def encode(sentence):
            return torch.tensor([BOS_ID] + tokenizer.encode(sentence) + [EOS_ID])

        self.items = [(encode(s), encode(t)) for s, t in pairs]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    """Pad to the longest sentence in the batch.

    The decoder reads tgt_in and predicts tgt_out, which is the same sentence shifted by one:
        tgt_in  = BOS a  b  c
        tgt_out = a   b  c  EOS
    The masks are True on real tokens and False on padding.
    """
    src = pad_sequence([s for s, _ in batch], batch_first=True, padding_value=PAD_ID)
    tgt = pad_sequence([t for _, t in batch], batch_first=True, padding_value=PAD_ID)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    # Shorter sentences still end in EOS inside tgt_in; replace it so it is treated as padding
    tgt_in = tgt_in.masked_fill(tgt_in == EOS_ID, PAD_ID)
    return {
        "src": src,                          # (B, S)
        "tgt_in": tgt_in,                    # (B, T)
        "tgt_out": tgt_out,                  # (B, T)  use ignore_index=PAD_ID in the loss
        "src_mask": src != PAD_ID,           # (B, S)
        "tgt_mask": tgt_in != PAD_ID,        # (B, T)
    }


def get_loader(split, tokenizer, batch_size=64):
    dataset = TranslationDataset(load_pairs(split), tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train", collate_fn=collate)


def main():
    torch.manual_seed(1337)
    download()
    tokenizer = load_tokenizer()
    print(f"vocab size {tokenizer.get_piece_size()}")

    for split in SPLITS:
        pairs = load_pairs(split)
        items = TranslationDataset(pairs, tokenizer).items
        empty = sum(not s or not t for s, t in pairs)
        unk = sum(int((ids == UNK_ID).sum()) for item in items for ids in item)
        print(f"{split:5s} {len(pairs):6d} pairs, longest src {max(len(s) for s, _ in items)}, "
              f"longest tgt {max(len(t) for _, t in items)}, empty {empty}, unknown tokens {unk}")

    batch = next(iter(get_loader("train", tokenizer, batch_size=4)))
    for name, value in batch.items():
        print(f"{name:8s} {tuple(value.shape)}")

    # Checks: decoder input and target line up, and the batch decodes back to text
    tgt_in, tgt_out = batch["tgt_in"], batch["tgt_out"]
    for row_in, row_out in zip(tgt_in.tolist(), tgt_out.tolist()):
        n = sum(i != PAD_ID for i in row_in)
        assert row_in[0] == BOS_ID and row_out[n - 1] == EOS_ID
        assert row_in[1:n] == row_out[:n - 1]
        assert all(i == PAD_ID for i in row_out[n:])

    print(f"\n{SRC}: {tokenizer.decode(batch['src'][0].tolist())}")
    print(f"{TGT}: {tokenizer.decode(tgt_out[0].tolist())}")
    print(f"pieces: {tokenizer.id_to_piece(batch['src'][0].tolist())}")


if __name__ == "__main__":
    main()

import os
from pathlib import Path

import torch

# load the data to torch tensor
base_path = Path(__file__).resolve().parent

def build_vocab():
    with open(base_path / "input.txt", "r") as f:
        data = f.read()
    vocab = set(data)
    vocab = sorted(vocab)
    vocab = {c: i for i, c in enumerate(vocab)}
    return vocab, len(vocab)

torch.manual_seed(1337)

def encode(char, vocab):
    return vocab[char]

def decode(index, vocab):
    for char, idx in vocab.items():
        if idx == index:
            return char
    return None

# test = "Hello, world!"
# vocab, vocab_size = build_vocab()
# encoded = [encode(c, vocab) for c in test]
# decoded = ''.join([decode(i, vocab) for i in encoded])
# print(f"Original: {test}")
# print(f"Encoded: {encoded}")
# print(f"Decoded: {decoded}")

def prepare_training_pairs(data, train_ratio=0.8, block_size=8):
    split_index = int(len(data) * train_ratio)
    train_pairs = [(data[i:i + block_size], data[i + block_size]) for i in range(split_index - block_size)]
    test_pairs = [(data[i:i + block_size], data[i + block_size]) for i in range(split_index, len(data) - block_size)]
    print(f"Training pairs: {train_pairs}")
    print(f"Testing pairs: {test_pairs}")
    return train_pairs, test_pairs

prepare_training_pairs("Hello, world! This is a test for splitting data.", train_ratio=0.8)

def get_batch(pairs, batch_size=4):
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i:i + batch_size]
        x_batch = [pair[0] for pair in batch]
        y_batch = [pair[1] for pair in batch]
        yield x_batch, y_batch

gen = get_batch([("Hello, w", "o"), ("orld! Th", "i"), ("is is a ", "t"), ("test for", " "), ("splitting", " "), ("data.", "")], batch_size=2)
for x, y in gen:
    print(f"Batch x: {x}, Batch y: {y}")
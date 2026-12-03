# Attention Is All You Need

A scaled-down PyTorch implementation of the Transformer from
[Vaswani et al., 2017](https://arxiv.org/abs/1706.03762), built in two stages:

1. A decoder-only, character-level language model on Tiny Shakespeare.
2. The full encoder-decoder, translating German to English on Multi30k.

Reading notes on the paper are in [reading-notes.md](reading-notes.md).

## Results

| Task | Model | Result |
|---|---|---|
| German → English, val (1,014 sentences) | encoder-decoder, 7.62M parameters | **BLEU 39.80** (mean of 3 seeds) |
| German → English, test (1,000 sentences) | same, seed 1337 only | **BLEU 39.02** |
| Tiny Shakespeare, characters | decoder-only, 10.79M parameters | val loss 1.55, train loss 0.86 |

BLEU uses greedy decoding and `sacrebleu` defaults (`13a` tokenization, case-sensitive).

Sample translations from the baseline (seed 1337):

| Reference | Model |
|---|---|
| A group of men are loading cotton onto a truck | A group of men are loading tree branches into a truck. |
| A man sleeping in a green room on a couch. | A man sleeping on a couch in a green room. |
| A boy wearing headphones sits on a woman's shoulders. | A boy with headphones sitting on his shoulders. |

## Experiments

All measured on val, three seeds per setting. Test was not used to choose anything.

**Label smoothing** ([details](implementation/results/label_smoothing.md))

| Smoothing | Mean BLEU | Mean perplexity |
|---|---|---|
| 0.1 | 39.80 | 5.31 |
| 0 | 39.00 | 5.43 |

Smoothing gave higher BLEU for every seed, as the paper reports. Unlike the paper, it did not
make perplexity worse here. Without it the model overfit earlier.

**Warmup steps** ([details](implementation/results/warmup.md))

| Warmup | Mean BLEU | Mean perplexity |
|---|---|---|
| 1000 | 38.74 | 5.57 |
| 2000 (default) | 39.80 | 5.31 |
| 4000 | 39.97 | 5.13 |

1000 was worse for every seed. 4000 and 2000 are not clearly different on BLEU, though 4000 had
lower perplexity every time. Warmup also sets the peak learning rate in this schedule, so the two
change together.

Three seeds and one small val set: treat differences under about 1 BLEU with caution.

## Differences from the paper

| | Paper | Here |
|---|---|---|
| Data | WMT 2014, English → German and French | Multi30k, German → English (29,000 training pairs) |
| Tokenizer | BPE / WordPiece, shared vocabulary | BPE (`sentencepiece`), 8,000 shared pieces |
| Size (base model) | 6 + 6 layers, d = 512, d_ff = 2048 | 3 + 3 layers, d = 256, d_ff = 1024 |
| LayerNorm | after the residual (post-LN) | before the sub-layer (pre-LN) |
| Positions | sinusoidal | learned |
| Embedding scaling by √d | yes | no |
| Warmup | 4000 steps | 2000 steps |
| Decoding | beam search | greedy |

Kept from the paper: shared source, target and output weights, the Adam settings and learning-rate
schedule, label smoothing 0.1, and dropout 0.1.

Because the data and language direction differ, these BLEU scores can't be compared with the paper's.

## Running it

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd "01-transformers/Attention is All You Need/implementation"
```

Translation:

```bash
python data.py                  # download Multi30k, train the tokenizer, check a batch
python train_translation.py     # 20 epochs, saves checkpoints/baseline.pt
python bleu.py                  # BLEU on val (--split test for the final number)
python bleu.py --sentence "Ein Hund läuft über eine Wiese."
```

Experiments are flags on the training script, for example:

```bash
python train_translation.py --name nosmooth --label-smoothing 0 --seed 1
python bleu.py --name nosmooth
```

Decoder-only model:

```bash
python train.py --overfit       # sanity check: loss should go close to 0
python train.py                 # 5000 steps, saves checkpoint.pt
```

On an Apple GPU, translation training took about 12 to 30 minutes per run and the Shakespeare run
is estimated at 35 to 40 minutes. Repeated runs with the same seed don't give identical numbers there.

## Sanity checks

| Script | What it shows |
|---|---|
| `check_encoder.py` | padding is ignored, the encoder sees the whole sentence, the decoder stays causal |
| `check_transformer.py` | source is used, masks work, every weight gets a gradient, one batch can be memorised |
| `toy.py`, `toy.py --reverse` | the full model learns to copy and reverse sequences |

Starting losses match a uniform guess: 4.22 for 65 characters (ln 65 = 4.17) and 9.15 for the
8,000-piece vocabulary (ln 8000 = 8.99).

## Files

All in `implementation/`.

| File | Contents |
|---|---|
| `attention.py` | one attention head (self or cross, causal and padding masks) and multi-head attention |
| `model.py` | feed-forward layer, block, decoder-only model, encoder |
| `transformer.py` | decoder block with cross-attention, full Transformer |
| `data.py` | Multi30k download, tokenizer, padding and batching |
| `train.py` | Tiny Shakespeare training (`input.txt`) |
| `train_translation.py` | translation training |
| `decode.py` | greedy decoding |
| `bleu.py` | translation and BLEU |
| `results/` | logs, translations and experiment write-ups |

Downloaded data and checkpoints are git-ignored.

## Not done yet

- Experiments: number of heads, sinusoidal vs learned positions, pre-LN vs post-LN
- Beam search
- Comparing the Shakespeare result with a NanoGPT run

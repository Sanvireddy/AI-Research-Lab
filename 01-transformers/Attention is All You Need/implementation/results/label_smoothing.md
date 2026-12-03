# Label smoothing: 0.1 vs 0

Setup: Multi30k de→en, 3+3 layers, d=256, 8 heads, dropout 0.1, warmup 2000, 20 epochs, batch 64.
Checkpoint with the lowest val loss (unsmoothed) per run. Greedy decoding, sacrebleu defaults.
Everything is measured on val; test was not used.

| Smoothing | Seed | BLEU | Best val loss | Perplexity | Best epoch | Val loss at epoch 20 |
|---|---|---|---|---|---|---|
| 0.1 | 1337 | 39.71 | 1.682 | 5.38 | 17 | 1.715 |
| 0.1 | 1 | 39.60 | 1.672 | 5.32 | 15 | 1.678 |
| 0.1 | 2 | 40.10 | 1.656 | 5.24 | 15 | 1.668 |
| 0 | 1337 | 38.80 | 1.700 | 5.47 | 13 | 1.797 |
| 0 | 1 | 38.80 | 1.704 | 5.50 | 12 | 1.808 |
| 0 | 2 | 39.40 | 1.672 | 5.32 | 13 | 1.761 |

| Smoothing | Mean BLEU | Mean perplexity |
|---|---|---|
| 0.1 | 39.80 | 5.31 |
| 0 | 39.00 | 5.43 |

- BLEU: smoothing is 0.8 higher on average, and ahead for every seed (+0.9, +0.8, +0.7).
- Perplexity: the paper reports that smoothing hurts it. That did not happen here. The best-checkpoint
  values overlap between the two settings.
- Without smoothing, val loss turns upward earlier and further, i.e. more overfitting.
  A likely reason for the perplexity difference from the paper is that Multi30k is small, but this was not tested.
- Limits: three seeds per setting, one small val set, no significance test.

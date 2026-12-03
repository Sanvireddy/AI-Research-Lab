# Warmup steps: 1000 vs 2000 vs 4000

Setup as in label_smoothing.md, with label smoothing 0.1 and 454 steps per epoch.
The 2000 runs are the three baseline runs. Everything is measured on val; test was not used.
In the paper's schedule, warmup also sets the peak learning rate, so both change together.

| Warmup | Peak lr | BLEU seed 1337 / 1 / 2 | Mean BLEU | Mean best val loss | Mean perplexity |
|---|---|---|---|---|---|
| 1000 | 0.0020 | 39.56 / 37.91 / 38.76 | 38.74 | 1.718 | 5.57 |
| 2000 | 0.0014 | 39.71 / 39.60 / 40.10 | 39.80 | 1.670 | 5.31 |
| 4000 | 0.0010 | 40.26 / 39.79 / 39.87 | 39.97 | 1.634 | 5.13 |

- 1000 is worse than 2000 for every seed, and its BLEU varies more between seeds.
- 4000 vs 2000 on BLEU: +0.55, +0.19, -0.23 per seed. No clear difference.
- 4000 has lower val loss than 2000 for every seed.
- Best epochs for 4000 were 16, 20 and 17. Seed 1 was best at the last epoch, so longer training might help.
- Limits: three seeds per setting, one small val set, no significance test.

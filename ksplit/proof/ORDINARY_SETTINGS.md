# Adapters trained with ordinary settings

Written before any of these adapters was trained.

**Question.** In the unequal-size test we made six adapters larger by one rule, four times the learning rate. Does the original scale still help when every adapter simply comes from a different but ordinary training setup?

**Adapters.** The same twelve tasks on Qwen2.5-1.5B, rank 32. Each task draws its own setup, independently and with equal chance:
- learning rate 5e-5, 1e-4 or 2e-4
- 1, 2 or 3 epochs
- 200, 400 or 800 training examples (the first ones of our training set)

The draw uses `numpy.random.default_rng(100 + seed)`, one draw per task in the fixed task order. Nothing is redrawn, also if a library turns out nearly equal in size. Seeds 0, 1 and 2, so 36 new adapters. Optimizer, warm-up, batch size and input factors are those of the main library.

**Merging.** K=1, R=4, random and grouped order. Original scale (O), equal weights on the ranks of O (U), current scale on the ranks of O (C), and equal weights with their own ranks and no stored energies.

**Scores.** The task scores of the paper as a share of each adapter's own score. Main comparison: O minus U, mean over tasks, seeds and orders, with the paired bootstrap of the paper (2,000 draws). Second: O minus C. Also reported: the lowest task, the number of runs won, the ratio of the largest to the smallest energy, and the scores of small and large adapters (lower and upper six by energy).

**How we will read it.** Interval of O minus U above zero: the original scale helps for ordinary training setups. Interval with zero in it: no clear gain there, and the paper says so. All runs are reported. T4 GPUs on Kaggle, not mixed with the A6000 results.

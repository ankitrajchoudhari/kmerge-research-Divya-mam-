# Merging public adapters in one slot

Written after the sizes were measured (`adapters.csv`) and before any public adapter was merged or run.

**Question.** Does the original scale help on adapters that other people trained, with the sizes they happen to have?

**Adapters.** From `adapters.csv`: base Qwen2.5-1.5B-Instruct, all seven projections adapted (the most common choice), rank at most 32. They are shuffled with seed 0 and screened in that order, each one alone, before any merge. An adapter is used if
- its greedy answers differ from the base model's choice in at least 5% of the tokens, otherwise there is nothing to keep
- the base model gives its answers a mean loss of at most 4 nats per token, otherwise it writes broken text
- its answers have at least 8 tokens on average.

The first 96 that pass form eight groups of twelve in the order of the shuffle. That order is also the order of arrival. With fewer than 96 we use as many full groups as there are.

**Slot.** K=1, R=4, all seven projections, the paper's fitting code, state written to disk and read back after every arrival.

**Rules.** Original scale (O), equal weights on the ranks of O (U), current scale on the ranks of O (C). Also equal weights with their own ranks and no stored energies (U free).

**Score.** The tasks of these adapters are unknown, so we ask how far the merged slot still behaves like each adapter. Prompts: 64 questions without a context passage from databricks-dolly-15k, drawn with seed 0. Each adapter answers alone (greedy, at most 48 tokens). On these answers we count how often the merged version picks the same next token as the adapter.
- Main score: this agreement, mean over the twelve adapters of a group. Also the lowest of the twelve.
- Second score: the share of the KL divergence between adapter and base model that the merged version removes.
- The agreement of the base model itself is reported as the floor.

**Comparison.** O minus U and O minus C, paired by group, with a bootstrap over groups (10,000 draws, seed 0) and the number of groups won. Results for small and large adapters (lower and upper half of the energy in each group) are given separately.

**How we will read it.** If the interval of O minus U is above zero, the original scale helps on public adapters. If it includes zero or lies below, we say so in the paper. All groups and rules are reported.

## Note, 30 Dec 2026, after the first run
The screening found 96 adapters, so there are eight groups. Groups 0, 1, 2, 4 and 6 finished (`merge/part0`, `merge/part1`). In group 3 the eigenvalue routine did not converge on the GPU while fitting equal weights, which stopped that half before groups 3, 5 and 7 were scored. The results of the five finished groups were seen before this note was written.

Groups 3, 5 and 7 are run again with the same adapters, order, rules and scores. One change: if the routine does not converge in single precision, the same matrix is solved in double precision on the CPU. The number of such cases is logged. The finished groups are not run again. All eight are reported together.

## Second note, 30 Dec 2026, after all eight groups were scored
The two halves of the first run screened the adapters separately, and some downloads broke off in one half but not in the other. Their lists therefore differ, and eight adapters were used in two groups. The rules ask for each adapter once.

Groups 1, 3, 5 and 7 follow the list of `merge/part1`. Groups 0, 2, 4 and 6 are run again from the same list, so that all 96 adapters are different. The first version of these four groups stays in `merge/part0` and is reported next to the corrected result. Its outcome was known when this note was written: original minus equal was +1.75 points over the eight groups, with all eight groups won. No rule, score or adapter was changed because of it.

# Do public adapters differ in size?

Written before any adapter was downloaded.

**Question.** In our library the largest adapter has 1.3 times the energy of the smallest. In the unequal-size test we made the ratio 15 to 18 by training six adapters with four times the learning rate. Which of the two looks like adapters that other people publish?

**Adapters.** Hugging Face repositories listed as adapters of `Qwen/Qwen2.5-1.5B-Instruct` or `meta-llama/Llama-3.2-1B-Instruct`, the two backbones of the scale tests.

Kept if all of these hold:
- public, not gated, with `adapter_config.json` and `adapter_model.safetensors` (at most 1.5 GB) in the top folder
- plain LoRA: no DoRA, no rank or alpha pattern
- the config names the same base model (an unsloth or 4-bit copy of it counts)
- `q_proj` and `v_proj` are adapted in every layer, with the shapes of the base model
- all values are finite and the energy is above zero

One adapter per account, the one with the most downloads (ties by name). At most 300 accounts per backbone, drawn with seed 0. If the most downloaded adapter of an account fails a rule, the account is dropped and the reason is counted.

**Measure.** Energy is the squared Frobenius norm of the scaled update, `(alpha/r)^2 |BA|^2`, or `alpha^2/r |BA|^2` for rsLoRA. Main value: the sum over `q_proj` and `v_proj`, the modules of our own adapters. Also reported: the sum over all adapted modules.

**Main result.** 10,000 random groups of twelve adapters per backbone, drawn without replacement (seed 0). We report the median ratio of the largest to the smallest energy, its 5% and 95% points, and the share of groups with a ratio of at least 15.

**Also reported.** The 10%, 50% and 90% points of the energy, the same ratios for each module, and the ratios for groups of four instead of twelve.

**How we will read it.** Median ratio of 15 or more: sizes as different as in our test are normal. Between 3 and 15: sizes differ, but our test is on the strong side. Below 3: our test does not describe public adapters, and the claim has to be narrowed. The result is reported in every case.

## Correction, 30 Dec 2026, before any adapter was measured
The first start stopped for lack of memory after the listing. No energy had been computed or seen.

The text above calls `q_proj` and `v_proj` the modules of our own adapters. That is wrong: ours adapt `q_proj`, `k_proj`, `v_proj` and `o_proj`. The main value is therefore the sum over these four, for adapters that have all four in every layer. The sum over `q_proj` and `v_proj` is reported for every kept adapter as a second value. The drawing, the other rules and the reading of the ratio stay as they are. The survey runs on a Kaggle CPU machine.

# Runs for the open table cells (written 30 December 2026, before the runs)

Lists: `tools/controls_jobs/tables.json` (T4) and `tools/controls_jobs/server_tables.json` (RTX A6000).

* A score is reported on the GPU it was made on. T4 and A6000 scores are not put in one comparison.
* `f_o`: every task is weighted by the energy of its first stored version. `s_o`: every module of a task is weighted by
  the energy of the whole adapter, one number per task. Both choose their ranks with the original energies for removal and
  reserve one number per task and module, like the other rows of that table.
* `ksplit_plus_online_fm`: earlier coefficients are never fitted again, only the new task is.
* `u_c_free`: equal weights, no energies stored, removal by the current energies.
* `u_at_o`, `f_at_o`: the ranks chosen by the original energies are replayed.
* First saved energy on the unequal adapters uses the adapters of `unequal_s0` to `unequal_s2`. `o_o` is scored again to check that.
* `arrivals`: after every arrival all tasks seen so far are scored on their 150 test items.
* `errors`: squared error of a stored update over the energy of its adapter, summed over the modules. For the link to the
  scores, Spearman's rho between the error reduction (C minus O) and the score difference (O minus C) is computed over the four
  languages of a task type in each stream, and the median of the six streams is reported.
* Update time and memory: the last of twelve arrivals, 30 repeats after one warm-up, without writing the file. K-Merge keeps the
  running mean at the slot's rank. COLORS is timed at the first-basis size that it selects at rank four (one).
* All results are reported whatever their sign.

## Llama and the day of the run (added 1 January 2027, after the first Llama runs and before the ones below)

The chat template of Llama 3.2 writes the current day into the prompt. The scores of the individual adapters and of the base model
therefore move a little from day to day (up to 1.5 points on one task). Qwen has no day in its template, and its scores are the same
on every day. Llama rows are now compared only if they were made with the same day in the prompt. The table runs were made on 31
December 2026. `server_llama_day.json` runs the other rules and the baselines of those tables with this day fixed (`KM_DATE`). The check is that
the scores of the individual adapters and of the base model equal those of `tl4_s0` to `tl4_s2`.

## Remaining items of the experiment list (added 1 January 2027, before the runs)

`server_v063.json` holds the Llama runs above and:

* `one`: one energy per adapter at ranks four and eight. `s_at_o` replays the ranks of `o_o`. `s_free` saves only twelve energies in the
  slot and chooses its ranks with the space that this frees.
* `rev`: both orders of every seed from the last task to the first. `c_at_o` replays the ranks of `o_o` in the reversed stream. The gaps
  are averaged over the tasks that stand at positions 1-4, 5-8 and 9-12 of the forward stream.
* `arc`: scores after every arrival for the current and the equal weights at the ranks of `o_o`. `tarr` has them for `o_o`.

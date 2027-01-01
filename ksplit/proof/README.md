# Run records

Everything here comes from Kaggle's own output of the 28 benchmark runs, downloaded through the Kaggle API on
18 December 2026 (runs 01-21), 20 December 2026 (runs 22-26, the second revision) and 22 December 2026
(runs 27-28, the worksheet pairs).

* `kaggle_runs/NN-<run>/` holds the files a run wrote. Each run starts from the outputs of the runs attached to it,
  so most of its files are unchanged copies. A file is stored once, under the first run that wrote that version;
  `MANIFEST.csv` lists every file of every run (size, MD5, and where the stored copy is).
* `server_runs/<group>/` holds the control runs of `tools/controls_jobs/server.json`, `server_more.json` and `server_last.json` on an RTX A6000 (`server/run.sh`).
  Scores from this GPU are not mixed with the T4 scores in one comparison. The generated texts are left out.
* `kaggle_runs/29-kmerge-full-energy/` holds the dense-core energy control (`tools/controls_jobs/full_energy_first.json`,
  `full_energy.json`, commit 1f3092b, T4, 28 December). `c_at_full` replays the recorded ranks of the budgeted full core
  and weights every old task by the energy of its current reconstruction. `control_results_full.csv` are the original
  scores of the full core (`controls_a.json`, 22 December). A replay of seed 0, random order, gave the same twelve scores.
* `kaggle_runs/30-kmerge-ksplit-k-a/` holds the first control runs on a T4 (`controls_a.json`, 22 December).
* `kaggle_runs/31-kmerge-full-equal/` holds the equal-weight control on the ranks of the full core (`full_equal.json`, commit
  4aa57e1, T4). `control_refits.csv.gz` lists every removed direction of `full` and `o_o` in order.
* `server_runs/unequal_s0` to `unequal_s2` hold the unequal-size test at identical ranks (`server_unequal.json`, RTX A6000,
  29 December). The six German and Italian adapters were trained again for it.
* `kaggle_runs/32-kmerge-colors/` holds COLORS in one rank-4 slot (`tools/controls_jobs/colors.json`, T4, 30 December). Its
  `control_colors.csv` lists the error of every stored adapter for each size of the first basis. Both orders of seed 0 start
  with the same task and end in the same slot, so their scores are equal.
* `server_runs/colors_s0` to `colors_s2` hold COLORS at K=1, R=8 and K=2, R=32 (`server_colors.json`, RTX A6000, 30 December).
* `kaggle_runs/35-kmerge-ordinary/` holds the test with ordinary, randomly drawn training setups (T4, 30 December). The rules
  are in `ORDINARY_SETTINGS.md`, committed before the run. `control_ordinary.csv` lists the setup, energy and score of every adapter.
* `kaggle_runs/36-kmerge-tables/` holds the runs for the open table cells (`tools/controls_jobs/tables.json`, T4, 31 December):
  K-Merge, Split and Energy split at rank four in both orders, the errors behind the link to the scores, and the update and
  serving costs of every method. The rules are in `TABLE_RUNS.md`.
* `server_runs/t*` holds the RTX A6000 runs for the same cells (`server_tables.json`, 31 December) and `tll_*` the Llama runs with the
  day of the prompt kept fixed (`server_llama_day.json`, 1 January). See `TABLE_RUNS.md`.
* `public_adapters/` holds the size survey of 547 public LoRA adapters (Kaggle CPU, 29 December, `tools/public_adapters.py`), its
  rules, log and energies. `tools/public_table.py` prints the ratios of the paper from them. `PROTOCOL_MERGE.md` has the
  rules of the merge test on the same adapters (`tools/public_merge.py`).
* `qa_span_mask.csv` marks the QA test items whose reference answer is still in the translated passage.
* `eval_cache.jsonl.gz` holds the per-example statistics of every evaluation (edit counts for grammar correction,
  per-example ROUGE-L or F1 otherwise). The bootstrap intervals are computed from them.
* `run_log.json.gz` is the run's log as Kaggle recorded it: package versions, self-test results, timings.
* `code_provenance.json` gives each run's `RUN_MODE`, its inputs and the MD5 of each code cell (first eight hex
  digits, cell source stripped of surrounding whitespace). `kmerge-ksplit-q3b1` is the code that
  `notebooks/kmerge_ksplit.ipynb` was cleaned from; earlier runs used earlier versions of the notebook, which added
  methods over time. The second-revision runs (`i-a1` to `i-l`) ran `notebooks/kmerge_ksplit.ipynb` at commit
  8f43483 with only `RUN_MODE` set, so their ten cells match apart from the first.
  The worksheet runs (`j-a`, `j-b`) ran it at commit 30a7eb5 in the same way.
* `pair_slots.csv`: size and SHA-256 of the twelve final slots that the worksheet runs saved
  (`pair_slots/` in their Kaggle output, about 4.5 MB each, not copied here).
* `paper_contrasts_recomputed.csv`: twelve main paired differences of the paper, recomputed from these files with
  `tools/pool_contrasts.py`; all twelve agree with the printed values to 0.1 points.
* `blackhole_sim/blackhole_sim.json` is the output of `tools/blackhole_sim.py` (Proposition 1 in simulation).
* `cpu_checks/` holds the logs of the CPU checks described in `../VERIFICATION.md`.
* `kaggle_smoke_clean/` is a run of the cleaned notebook in `NEW_SMOKE` mode on a fresh Kaggle session (18 December):
  result tables, versions, data checksums and its log.

Not included: the adapters (about 35 MB each), the task data and the machine translations (SAMSum's licence
does not allow sharing derivatives), and the model outputs on the test sets.

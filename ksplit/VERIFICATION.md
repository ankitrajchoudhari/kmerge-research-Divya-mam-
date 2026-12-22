# Verification of the benchmark notebook

Checked on 18 December 2026; S2b, R4, R5 and the lab test bed (R7) re-checked on 19 December; the five
second-revision runs checked on 20 December (section 9). "Original" is the code that ran on Kaggle for the last run (`kmerge-ksplit-q3b1`,
pulled back through the Kaggle API; its nine code cells are recorded in `proof/code_provenance.json`).
"Cleaned" is `notebooks/kmerge_ksplit.ipynb`. Each line says PASS, FAIL or NOT VERIFIED and the evidence.

## 1. Technical checks

| # | Check | Result | Evidence |
|---|---|---|---|
| T1 | Static analysis (pyflakes) of every code cell | PASS | Cleaned: no warnings. Original: two unused imports (`gc`, `io`) and the name `_h` reused for two different things (text hashing in the data cell, Gram statistics in the adapter cell). |
| T2 | Notebook file format | PASS | Valid nbformat 4.5 with cell ids. |
| T3 | All cells run in order in a fresh interpreter | PASS (CPU) | Tiny Qwen2 model, generated data, a test mode covering every reported method: all nine code cells ran in 2.1 minutes. Log: `proof/cpu_checks/cleaned_notebook_log.txt`. |
| T4 | Same slots as the original | PASS | 25 slot types × slot ranks 32, 8, 4 × slots of 1, 2, 5 and 12 tasks: 18,000 factor tensors, largest difference 0.0 (`proof/cpu_checks/slot_comparison.txt`). |
| T5 | Same results as the original, end to end | PASS | Both notebooks run on the same adapters: 16,918 values identical (scores, normalised scores, kept energy, storage, predictions, per-example caches, bootstrap tables, K-Merge++, routing, black-hole tables; `proof/cpu_checks/summary.txt`). |
| T6 | Training reproducible run to run | PASS | Cleaned notebook trained the 12 adapters twice: largest difference 0.0. The original set no global seed before training, so LoRA dropout depended on whatever the self-tests had last drawn. |
| T7 | Built-in self-tests | PASS | Cleaned: 20/20 slot, 12/12 K-Split+, 7/7 baselines, 5/5 ablations. All 21 Kaggle runs: 31/31 and 12/12 (and 7/7, 5/5 where present), read from their logs. |
| T8 | Fresh Kaggle session with real data on a T4 (`NEW_SMOKE`) | PASS | Kaggle notebook `kmerge-ksplit-clean-smoke`, 18 Dec, no attached inputs: data downloaded and translated, 12 adapters trained, all cells finished in 105 minutes without an error. Self-tests 20/20, 12/12, 7/7, 5/5. Results: 17 methods × 2 orders × 12 tasks in the stream and 17 methods × 2 slot ranks (8, 4) × 12 tasks in the crowded slot, none missing; K-Merge++ (24 rows), routing with both rules (96 rows), black-hole analysis (26 orders); every storage-exact slot at most one LoRA. Same versions as the paper's runs (Python 3.13.16, PyTorch 2.11.0, Transformers 5.20.2, PEFT 0.21.2, Tesla T4). Files: `proof/kaggle_smoke_clean/`. With 24 training and 10 test examples per task the scores only show that the pipeline works. |
| T9 | GPU memory | PASS for Qwen2.5-1.5B | The smoke run used the full model, rank and number of adapters on a 15 GB T4. The Llama and Qwen2.5-3B modes were not re-run with the cleaned notebook; the original completed them on the same GPU type (logs), and nothing that changed touches tensors on the GPU. |
| T10 | Pinned dependencies | FAIL (mitigated) | Kaggle's image is not pinned and the notebook installs peft only if it is missing. Each run now writes `environment_<mode>.json` (Python, torch, transformers, peft, numpy, pandas, GPU). The original runs' versions were read from their logs (see README). |
| T11 | Data provenance | FAIL (mitigated) | Hugging Face files are read from `resolve/main`, not a fixed revision. Each run now writes SHA-256 checksums of the raw files and the task file (`data_checksums.json`). Across the original runs the task file was identical except in `q3b1` (59 of 11,400 examples re-translated, no test reference changed, as the paper states). |

## 2. Scientific checks

| # | Check | Result | Evidence and consequence |
|---|---|---|---|
| S1 | Metrics match the paper | PARTIAL | Grammar F0.5 (difflib word edits, pooled over the test set) and QA token F1 (punctuation and articles removed) match the description. ROUGE-L tokenises with `\w+|[^\w\s]`, so punctuation marks count as tokens; the paper says "word tokens". The same metric is used for every method, so comparisons hold, but the description should be corrected. |
| S2 | Train/test separation | PASS (by construction) | English: BEA-2019 train vs. dev; German: fm-train vs. fm-test; Spanish: COWS-L2H train vs. test; Italian: split by learner essay (hash of the essay id), so no essay is in both; SAMSum train vs. test; SQuAD train vs. validation. Translated test sets are translations of the English test sets. |
| S2b | No duplicates across splits | PASS, one note | Checked on the task file of run h-b (`kmerge_real/data/tasks_tr800-te150.json`, MD5 e2751227, SHA-256 6de18510; the same file as every run except q3b1, see T11) with `tools/split_overlap.py` (Jaccard of character 5-grams). No test item of any task equals a training item. Italian grammar: 7 of 150 test sentences have a near-identical training sentence (similarity at least 0.85; 4 identical after lowercasing and removing punctuation; indices 26, 36, 66, 68, 91, 104, 124), all formulaic greetings and closings. Leaving them out changes no reported 12-task mean by more than 0.11 points (the Italian grammar score by at most 1.34, for K-Merge (code) in the crowded slot) and the listed paired differences by at most 0.053 (`tools/drop_items.py`). Every other task: highest similarity 0.69 (German grammar), at most 0.17 for summarization and QA; no QA test context occurs in training. The translated summarization test sets are parallel to the English test set (150 of 150 dialogues with the same speakers) and none matches an English training dialogue. In the translated QA test sets the reference answer occurs verbatim in the context for 62.0% (German), 60.0% (Spanish) and 55.3% (Italian) of questions (English 100%). Files: `proof/split_overlap/`. |
| S3 | No test information used for tuning | FAIL (minor) | The grammar output cap is the longest *test reference* plus 12 tokens (at most 160). It is the same for every method, so no method gains, but the sentence "No hyperparameter was tuned on test data" needs this qualification. Left unchanged, because changing it would change the results. |
| S4 | Fair comparisons | PASS, with notes | Every method uses the slot assignment K-Merge produces on the same stream. Merges use scaling coefficient 1 (stated). When tasks outnumber directions, split gives the spare directions to the first tasks of the slot, and slots list grammar tasks first; the paper should state this order. |
| S5 | Statistics | PASS (scope must be stated) | Paired bootstrap over test examples (2,000 draws) and Holm's step-down correction are implemented correctly. Seeds, orders and tasks are fixed, so the intervals cover test-set sampling only. |
| S6 | Seeds | PASS | Data sampling (`DATA_SEED`), A initialisation, shuffling, DARE masks, arrival orders and the black-hole orders all use explicit seeds. Training dropout is now seeded too (T6). |
| S7 | Storage accounting | PASS | The self-test reproduces K-Share's extra storage (1.97%, 3.95%, 7.89% at r = 4, 8, 16, as in Table 2). In the slot logs of all runs, all 223 storage-exact fits (K-Split+ offline and online, full cores, ablations) store at most one LoRA (largest ratio 1.0000). The only fits above 1 are, by design, K-Share refitted online (up to 1.079) and the "weights on top" ablation (1.005). |
| S8 | Bias and data quality | NOTE | German, Spanish and Italian summarization and QA are machine translations; QA answers are translated separately from their contexts and may not occur in them. Learner corpora are anonymised by their creators. |
| S9 | The code tests the paper's hypothesis | PASS | It tests slot construction under a fixed slot assignment and, since the second revision, routing from the online slots' own stored state (`own_route_results.csv`): with cosine routing online K-Split+ chose K-Merge's slots in all 72 rows of the six K = 2 streams, and a least-loaded control is run beside it. |

## 3. Reviewer-level checks against the paper

| # | Check | Result | Evidence |
|---|---|---|---|
| R1 | Result files are the ones recorded when the paper's numbers were made | PASS | 63 of 63 MD5 checksums (evaluation cache, stream and stress results of 21 runs) equal the evidence ledger. |
| R2 | Main differences recomputed from the raw files | PASS | 12 of 12 paired differences and their 95% intervals match the paper to 0.1 points (`proof/paper_contrasts_recomputed.csv`). |
| R3 | Software versions in the appendix | PASS | Logs: Python 3.13.16, PyTorch 2.11.0, Transformers 5.20.2, PEFT 0.21.2 on a Tesla T4; the earlier run Transformers 5.16.1, PEFT 0.20.0. |
| R4 | Compute | PASS | 60.2 GPU hours over 25 Kaggle runs, from the run logs: the 21 benchmark runs 49.3 h, the two merge-lab runs 1.96 h and 8.10 h, the development run 0.88 h and the unit-test run 43 s. |
| R5 | Every run used the same method code | PASS | The 21 runs used six notebook versions. Each version was pulled back from Kaggle and its cells matched the MD5s in `proof/code_provenance.json`. Versions 1, 2 and 4 were run on the CPU test setting against the cleaned notebook (`tests/compare_slots.py`, after the mechanical patches in `proof/older_versions/patches.json` that make them run there): 12, 12 and 16 methods, 8,640, 8,640 and 11,520 factor tensors, largest difference 0.0 (`proof/older_versions/*.log`). Version 3 is version 4 without the K-Merge (code) block; version 5 differs from version 6 only in the summary cell; version 6 is the code of T4/T5. The oldest run (`kmerge-real-benchmark`) has the same method code as version 4 apart from the slot builder's signature and the online branches, and the same training and data cells. 2,246 cached evaluations stored by more than one run have identical values. Two things differ between versions without touching the methods: length-sorted generation batches (on for Qwen seed 2, Llama and 3B; the same for every method of a seed) and the random draw of the grouped arrival orders in the black-hole analysis, so grouped-order percentages differ by draw (100.0% vs 90.7% in the first runs, 98.8% vs 87.0% in the last). |
| R6 | Pooling script | NOTE | `tools/pool_contrasts.py` is the 23 November version. The version used for the final 3B re-pooling (MD5 071c1117) is not in this folder. The 23 November version reproduces the twelve contrasts in R2. |
| R7 | Lab test bed (Table 1) | PASS | All 24 values of Table 1 and the 5 numbers of the text about it recomputed from `data/kaggle_outputs/lab05` and `lab15` with `tools/table1_lab.py` (`proof/table1/table1_check.txt`). The 20 lab15 files equal the latest Kaggle output of the merge-lab notebook (MD5); the lab05 files equal its version 4 output (sequence results, sequence summary, results summary). Version 4's log: full mode, Qwen2.5-0.5B-Instruct, rank 8, alpha 16, q and v projections, 3 epochs, learning rate 5e-4, batch size 8, exact-match scoring. |

## 4. What changed, cell by cell

No line that computes a slot, a score or a statistic was changed. Every check above compares the cleaned notebook
with the original.

| Cell | Changes |
|---|---|
| Setup | Imports one per line; unused `gc` and `io` removed. Pre-flight messages shortened. Run modes that no run used (`SMOKE`, `QUICK`, `FULL`, `NEW_A`, `NEW_B`, `LLAMA_A`, `H_BASE`, `H_BASE2`, `H_ABL`, `H_ABL2`) removed; every mode behind a reported run kept unchanged. `NEW_SMOKE` now also covers RegMean, the 2025 merges and the ablations. Writes `environment_<mode>.json`. |
| Data | Helper names spelled out (`text_key`, `sample_rows`, `keep_gec_pair`, `split_speaker`); an unused French branch removed. Writes `data_checksums.json`. |
| Model, training, metrics | Training seeds the global generator per task and seed, so dropout is reproducible. The grammar output cap is documented where it is computed. Helper names spelled out. |
| Slot representations | Three exploratory slot types that the paper does not report (`adaptive_fair`, `wsplit`, `wadaptive`) removed with their helpers. Group labels corrected: split and K-Share are prior work, energy split is a baseline. `ip`/`_energy` renamed `frob_inner`/`frob_energy`. |
| Self-tests | Checks of the removed slot types dropped. Any failing check now stops the run; before, some failures only removed methods from the run. The baseline test uses its own random generator. |
| Adapters, stream, routing | Variable names (`_h`, `nz`, the second closure `get`) made distinct. The routing loop's method check simplified (same behaviour when the self-tests pass). |
| Results | Contrasts of the removed methods dropped; summary heading and final message reworded; figure legend lists the method groups used. |
| Markdown | Section notes added; no internal notebook names or account details. |

## 5. Where each claim of the paper comes from

| Claim (paper) | Runs | Files | Re-checked here |
|---|---|---|---|
| Split, K-Split+ vs K-Merge, K = 2 and 4; K-Split+ vs K-Share (Sec. 5.2, Table 3) | real-benchmark, a-stream, b-seed2m, e-koff-a/b, f-ow2, g-ow4a/b | `stream_results.csv`, `eval_cache.jsonl` | R2 |
| Crowded slot, Qwen (Sec. 5.3, Table 4, Figure 3) | a-stress, b-seed2s, c-online, d-online-s, e-koff-a/b | `stress_results.csv`, `eval_cache.jsonl`, `slot_log.csv` | R2 |
| Online refits (Sec. 5.3, 6, App. D) | a-stream, a-stress, c-online, d-online-s/m, e-koff-b/l, f-ow2, g-ow4a/b | as above | R2 (plain refit, R = 4) |
| Llama-3.2-1B (Sec. 5.5, Tables 4, 8) | l-main, l-seed1, l-seed2, e-koff-l | as above | R1 |
| Black-hole slot, K-Merge++, routing (Sec. 3, 5.4, Figure 2b) | black hole: a-stream, b-seed2s, l-main, q3b; K-Merge++: a-stream, b-seed2m, e-koff-a/b; routing: a-stress | `blackhole_*.csv`, `kmpp_results.csv`, `routing_results.csv` | R1 |
| 2025 merges, ablations, new orders (Tables 9-11) | h-a, h-b | `stream_results.csv`, `stress_results.csv` | R1, R2 (two rows) |
| Qwen2.5-3B (Table 12) | q3b, q3b1 | as above | R1 |
| Lab test bed (Table 1) | merge-lab runs, folder `data/kaggle_outputs/lab05`, `lab15` at the top of this repository | `sequence_summary.csv` | R7 |

## 6. How to reproduce

* **On a CPU (minutes):** `bash tests/run_all_checks.sh <original notebook> notebooks/kmerge_ksplit.ipynb <work dir>`.
* **The paper's contrasts from the stored outputs (seconds):** decompress the evaluation caches under
  `proof/kaggle_runs/*/kmerge_real/<config>/`, take the union of the stream and stress results (later runs
  replace earlier rows with the same seed, K, order, method and task), keep the orders `random` and `clustered`
  for the main table, and run `tools/pool_contrasts.py ... --common`.
* **Table 1 (seconds):** `python tools/table1_lab.py ../data/kaggle_outputs/lab05 ../data/kaggle_outputs/lab15`.
* **Train/test overlap (a minute):** `python tools/split_overlap.py <task file>`; the effect of leaving items out:
  `python tools/drop_items.py --runs proof/kaggle_runs --task gec_it --drop 26 36 66 68 91 104 124`.
* **From scratch on Kaggle:** run the modes in the README's table in order, attaching each finished run as input to
  the next. A rerun gives close but not bit-identical numbers: GPU kernels are not deterministic, and the Kaggle
  image and the Hugging Face files may have changed (compare with `environment_<mode>.json` and
  `data_checksums.json`).

## 7. Limits of this verification

* The cleaned notebook ran end to end on a CPU with a tiny model and generated data (T3-T6), on Kaggle with real
  data at smoke size (T8), and at full size for the five second-revision runs (section 9). The earlier results were
  not rerun with it.
* Equality with the original was shown on that CPU setting. On a GPU, both versions run the same operations in the
  same order.
* Nothing here re-trains the paper's adapters. The paper's numbers are checked from the stored outputs (R1, R2).
* The task file behind S2b is not stored here, because of the corpora's licences; the check names its checksums,
  and it can be downloaded from the output of the h-b run.

## 8. Records

* **External code.** The methods are implemented from the cited papers' descriptions. "K-Merge (code)" reproduces
  the scaling of PEFT's `add_weighted_adapter`, as used in K-Merge's released code.
* **Licences** of data and models: see the README.
* **AI assistance.** An AI assistant helped with code, analysis scripts and the cleanup and checks recorded here;
  the authors checked them. The paper discloses this in its Ethics Statement.

## 9. Second revision (20 December 2026)

| ID | Check | Result | Evidence |
|---|---|---|---|
| V1 | The five new runs (`i-a1`, `i-b`, `i-c`, `i-a2`, `i-l`) ran the repository notebook | PASS | Their code was pulled back through the Kaggle API: cells 2-10 match `notebooks/kmerge_ksplit.ipynb` at commit 8f43483 exactly and cell 1 differs only in `RUN_MODE` (`proof/code_provenance.json`). |
| V2 | Self-tests | PASS | Every log shows the slot (20/20), basic (12/12), baseline (7/7), ablation (7/7) and revision (7/7) self-tests passing, and no traceback. |
| V3 | The new runs change no earlier result | PASS | Loading all runs with and without each new run gives identical stream and crowded-slot rows for every earlier seed of the three models and identical cached evaluations. Files that a run carried over from its inputs unchanged are stored once (`proof/MANIFEST.csv`). |
| V4 | Tables rebuild from the stored outputs | PASS | `tools/build_tables.py` rebuilds the main table, the crowded-slot table, the contrasts, the distinct-initialisation table and the black-hole counts; `tools/controls.py` rebuilds every control, the held-out rank and scale checks and the grammar edits of the scaled K-Merge slot. |
| V5 | Numbers in the revised paper | PASS | A separate script recomputed 108 numbers of the revised text and tables from the per-example statistics and found each one; four values that had been rounded by hand were corrected first. |
| V6 | Repeat runs | PASS | K-Merge (code) rerun on seed 0's two K = 2 slots, and the current-energy online refit rerun at R = 4, give the same score on every task as the earlier runs. |
| V7 | Distinct initialisation | PASS | Seed 10 reuses seed 0's data, dropout masks and orders (the notebook maps seed 10 to seed 0 for these) with its own A initialisation per task; its adapters score 0.5% below seed 0's on average. |
| V8 | Run time | PASS | From the logs: `i-a1` 3.93 h, `i-b` 2.90 h, `i-c` 2.01 h, `i-a2` 3.65 h, `i-l` 1.44 h; all 26 runs 63.2 GPU hours. |

## 10. Worksheet pairs (22 December 2026)

Qwen2.5-1.5B, one slot of rank 4, twelve tasks, seeds 0-2, the grouped and the random order: the current-energy (C)
and original-energy (O) refits, twelve merge runs in all (runs `j-a` for seeds 0-1 and `j-b` for seed 2).

| ID | Check | Result | Evidence |
|---|---|---|---|
| W1 | Both runs ran the repository notebook | PASS | Cells 2-10 pulled back through the Kaggle API match `notebooks/kmerge_ksplit.ipynb` at commit 30a7eb5 and cell 1 differs only in `RUN_MODE` (`proof/code_provenance.json`). Same Kaggle image, T4, PyTorch 2.11.0, Transformers 5.20.2 and PEFT 0.21.2 as the second-revision runs. |
| W2 | Self-tests | PASS | Both logs show all five self-tests passing and no traceback. |
| W3 | Same adapters, test items and decoding | PASS | Every task's individual and base score equals the earlier runs'. The six random-order merge runs, evaluated again under new cache keys, give the same score on every task as the stored runs (largest difference 0). Seed 2 kept `fast_eval`, as in its earlier runs. The two runs' summary tables list only the methods of their run mode; their other result files are unchanged copies (`proof/MANIFEST.csv`). |
| W4 | Storage after every arrival | PASS | After each of the 144 arrivals the slot was saved and a fresh Python process loaded it, counted every stored number (factors, one weight per task and direction and, for O, one energy per task and module from the first task on) and rebuilt each member. Largest count 1,089,536 of 1,089,536 (C after the first arrival, the lone task's factors); O at most 1,089,421; none over the cap. The count equals the fit's own count at every arrival and the rebuilt members differ from the evaluated ones by at most 1.2e-7 (relative Frobenius error). The twelve final slots were downloaded and recounted, with the same counts and module ranks (`proof/pair_slots.csv`). |
| W5 | The six pairs | PASS | `tools/pairs.py` rebuilds the worksheet rows: O minus C is +5.1 points of mean retention on average (+3.8 to +5.7 per pair; paired interval +3.9 to +6.4 from 2,000 resamples of the test items). O is higher on mean and gain in all six pairs and on worst-task retention in five (not on seed 2, grouped). Tasks arriving fifth or later gain in all 48 cases (+8.7 on average); 16 of the 24 tasks in the first four positions lose (-2.1 on average). |
| W6 | CPU check | PASS | `CPU_PAIRS` runs all ten cells; on the same slots the pairs code gives the same task scores as the crowded-slot code and the same kept energy per member and arrival as the arrival log (largest difference 0) (`proof/cpu_checks/pairs_cpu_log.txt`, `pairs_equivalence.txt`). |
| W7 | Run time | PASS | From the logs: `j-a` 1.16 h, `j-b` 0.52 h; all 28 runs 64.9 GPU hours. |

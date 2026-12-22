# K-Split+ and the K-Merge analysis: code, checks and run records

This folder holds the second stage of the study: the benchmark notebook behind every K-Split+ number, a NumPy
reference implementation, CPU checks of the notebook, and the outputs of the 28 Kaggle runs together with their
logs and checksums.

| Path | Contents |
|---|---|
| `notebooks/kmerge_ksplit.ipynb` | The benchmark: data, one LoRA per task, all merging and task-conditional slots, the crowded slot, K-Merge++, routing and the black-hole analysis. Runs on one Kaggle T4. |
| `reference/` | NumPy implementation of the slot types (no GPU, no torch) and its tests: `python reference/test_ksplit.py` |
| `tools/build_tables.py` | Rebuilds the main table, the crowded-slot table, the paired contrasts, the distinct-initialisation table and the black-hole counts from the stored run outputs |
| `tools/controls.py` | The second-revision controls (mean weights, permuted factors, drop rules, rotated split, K-Merge++ at 0.028, Llama online rules), the held-out rank and scale checks, and the grammar edits of the scaled K-Merge slot |
| `tools/pairs.py` | The worksheet pairs (current against original energy in one rank-4 slot, both orders, seeds 0-2): the six rows and their average, per-task changes, stored counts and the paired interval |
| `tools/blackhole_sim.py` | The seeded simulation behind Proposition 1: averaged updates against averaged factors |
| `tools/pool_contrasts.py` | Pools the per-run evaluation caches and recomputes the paired bootstrap contrasts over all seeds |
| `tests/` | CPU checks: a tiny model, a runner that executes the notebook's cells in order, and comparisons with the code that produced the runs |
| `proof/` | Outputs, logs and checksums of the Kaggle runs (see `proof/README.md`) |
| `VERIFICATION.md` | What was checked, how, and what the checks found |

## Running the benchmark on Kaggle

1. Create a notebook from `notebooks/kmerge_ksplit.ipynb`, set the accelerator to a T4 GPU and turn internet on.
2. Set `RUN_MODE` in the first code cell. `NEW_SMOKE` (24 training and 10 test examples per task, seed 0) checks
   every method family end to end. Every other mode reproduces one of the runs below.
3. Run all cells. Results go to `kmerge_real/<config>/`. To continue a study in a new session, attach the
   earlier run's output as input; finished adapters and evaluations are reused.

| Kaggle run | `RUN_MODE` | Model | Seeds | What it adds |
|---|---|---|---|---|
| kmerge-real-benchmark | earlier notebook, same methods as `FULL_A` | Qwen2.5-1.5B | 0-1 | adapters, K-Merge and the merges, split, K-Share, energy split |
| kmerge-ksplit-a-stream | `A_STREAM` | Qwen2.5-1.5B | 0-1 | K-Split+ in the K = 2 and 4 streams, K-Merge++, black-hole analysis |
| kmerge-ksplit-a-stress | `A_STRESS` | Qwen2.5-1.5B | 0-1 | crowded slot (R = 16, 8, 4), capacity-aware routing |
| kmerge-ksplit-l-main | `L_MAIN` | Llama-3.2-1B | 0 | stream and crowded slot |
| kmerge-ksplit-b-seed2s / -b-seed2m | `B_SEED2S`, `B_SEED2M` | Qwen2.5-1.5B | 2 | seed 2: crowded slot, then the streams |
| kmerge-ksplit-c-online | `C_ONLINE` | Qwen2.5-1.5B | 0-1 | K-Share refitted online (control) |
| kmerge-ksplit-d-online-s / -m | `D_ONLINE_S`, `D_ONLINE_M` | Qwen2.5-1.5B | 0-1 | online refits: stored energies, frozen members, best of both |
| kmerge-ksplit-e-koff-a / -b / -l | `E_KOFF_A`, `E_KOFF_B`, `E_KOFF_L` | Qwen2.5-1.5B, Llama | 0-2 | K-Merge with the scaling of its released code |
| kmerge-ksplit-f-ow2 | `F_OW2` | Qwen2.5-1.5B | 2 | stored-energy refit on the K = 2 stream |
| kmerge-ksplit-l-seed1 / -l-seed2 | `L_S1`, `L_S2` | Llama-3.2-1B | 1, 2 | the Llama rows for seeds 1 and 2 |
| kmerge-ksplit-g-ow4a / -g-ow4b | `G_OW4A`, `G_OW4B` | Qwen2.5-1.5B | 0-2 | stored-energy refit on the K = 4 stream |
| kmerge-ksplit-h-a / -h-b | `H_A`, `H_B` | Qwen2.5-1.5B | 0-2 | merging methods of 2025, K-Split+ ablations, two more random orders |
| kmerge-ksplit-q3b / -q3b1 | `Q3B`, `Q3B1` | Qwen2.5-3B | 0, 1 | main methods on a larger model |
| kmerge-ksplit-i-a1 / -i-a2 / -i-b | `I_A1`, `I_A2`, `I_B` | Qwen2.5-1.5B | 0-2 | second revision: online refits under three weightings with the cap checked at every arrival, scores after each arrival, slots chosen from the stored state, controls (random and fixed drops, rotating split, shared mean weights, permuted factors, scaled merges, dilution, rank sweep), K-Merge++ at 0.028, the PEFT check and timing |
| kmerge-ksplit-i-l | `I_L` | Llama-3.2-1B | 0-2 | the three online weightings in the crowded slot |
| kmerge-ksplit-i-c | `I_C` | Qwen2.5-1.5B | 10 | seed 0's data, dropout and order with a different A initialisation for every task |
| kmerge-ksplit-j-a / -j-b | `J_A`, `J_B` | Qwen2.5-1.5B | 0-2 | the worksheet pairs: current- and original-energy refits in one rank-4 slot on the grouped and random orders, the slot saved after every arrival and counted and rebuilt in a fresh process |

All runs used one Tesla T4, Python 3.13, PyTorch 2.11, Transformers 5.20 and PEFT 0.21 (the earlier benchmark
run: Transformers 5.16 and PEFT 0.20), as their logs in `proof/` show. The 28 runs took 64.9 GPU hours, 13.9 of them
for the five second-revision runs and 1.7 for the two worksheet runs.

## Checking the notebook on a CPU

No GPU or internet is needed; a tiny randomly initialised model and generated data stand in for the real ones.

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers peft pandas matplotlib tokenizers pyflakes
bash tests/run_all_checks.sh ORIGINAL_NOTEBOOK notebooks/kmerge_ksplit.ipynb /tmp/ksplit-checks
```

`ORIGINAL_NOTEBOOK` is the code that produced the runs (the `kmerge-ksplit-q3b1` notebook on Kaggle). The
script compares every slot type built by both versions, runs both notebooks from the first cell to the last
and compares every output, then trains the adapters twice to check that training is reproducible.

The second-revision code has its own CPU mode, which runs every new section once:

```
KM_TEST_MODE=CPU_REV python tests/run_cells.py notebooks/kmerge_ksplit.ipynb /tmp/ksplit-rev /tmp/ksplit-checks/tiny-qwen
```

`tools/peft_merge_versions.py` repeats K-Merge's PEFT merge step on random factors under several PEFT versions.

## Recomputing the paper's tables from the run outputs

```
python tools/build_tables.py proof/kaggle_runs tables
```

This writes `main_table.csv`, `crowded_table.csv` and `contrasts.csv` (seeds 0-2), `distinct_init.csv` (seed 10
against seed 0 on the same test items) and `blackhole_events.csv`. `python tools/controls.py proof/kaggle_runs tables`
adds `controls.csv` and `held_out.csv` with the same loader and bootstrap. Every score is recomputed from the per-example
statistics; `--grouped` resamples the four translations of a summarisation or QA item together. The older pooling
script gives the same contrasts:

```
python tools/pool_contrasts.py --cache <eval caches> --stream <stream csv> --stress <stress csv> --out pooled --common
```

`proof/README.md` explains how the run outputs fit together; `proof/paper_contrasts_recomputed.csv` lists the
twelve main contrasts recomputed this way next to the printed values.

## Data and licences

The notebook downloads the corpora at run time and translates SAMSum and SQuAD with OPUS-MT. No data, translation
or model output is stored here.

| Source | Use | Licence |
|---|---|---|
| W&I+LOCNESS v2.1 (BEA-2019) | English grammar correction | non-commercial use only |
| Falko-MERLIN GEC corpus | German grammar correction | Falko CC BY 3.0, MERLIN CC BY-SA 4.0 |
| COWS-L2H (cleaned GEC version on the Hugging Face Hub) | Spanish grammar correction | Apache 2.0 |
| MERLIN | Italian grammar correction | CC BY-SA 4.0 |
| SAMSum | dialogue summarization | CC BY-NC-ND 4.0: translations are not redistributed |
| SQuAD v1.1 | extractive QA | CC BY-SA 4.0 |
| OPUS-MT en-de, en-es, en-it | translation | CC BY 4.0 |
| Qwen2.5-1.5B-Instruct | base model | Apache 2.0 |
| Qwen2.5-3B-Instruct | base model | Qwen Research License |
| Llama-3.2-1B-Instruct | base model | Llama 3.2 Community License |

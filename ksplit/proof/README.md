# Run records

Everything here comes from Kaggle's own output of the 21 benchmark runs, downloaded through the Kaggle API on
18 December 2026.

* `kaggle_runs/NN-<run>/` holds the files a run wrote. Each run starts from the outputs of the runs attached to it,
  so most of its files are unchanged copies. A file is stored once, under the first run that wrote that version;
  `MANIFEST.csv` lists every file of every run (size, MD5, and where the stored copy is).
* `eval_cache.jsonl.gz` holds the per-example statistics of every evaluation (edit counts for grammar correction,
  per-example ROUGE-L or F1 otherwise). The bootstrap intervals are computed from them.
* `run_log.json.gz` is the run's log as Kaggle recorded it: package versions, self-test results, timings.
* `code_provenance.json` gives each run's `RUN_MODE` and the MD5 of each of its nine code cells. The last run
  (`kmerge-ksplit-q3b1`) is the code that `notebooks/kmerge_ksplit.ipynb` was cleaned from; earlier runs used
  earlier versions of the notebook, which added methods over time.
* `paper_contrasts_recomputed.csv`: twelve main paired differences of the paper, recomputed from these files with
  `tools/pool_contrasts.py`; all twelve agree with the printed values to 0.1 points.
* `cpu_checks/` holds the logs of the CPU checks described in `../VERIFICATION.md`.
* `kaggle_smoke_clean/` is a run of the cleaned notebook in `NEW_SMOKE` mode on a fresh Kaggle session (18 December):
  result tables, versions, data checksums and its log.

Not included: the adapters (about 35 MB each), the task data and the machine translations (SAMSum's licence
does not allow sharing derivatives), and the model outputs on the test sets.

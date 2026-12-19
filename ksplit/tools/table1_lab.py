"""Table 1 of the paper (who or how) from the lab runs' sequence summaries.

    python table1_lab.py ../../data/kaggle_outputs/lab05 ../../data/kaggle_outputs/lab15

lab05 is Qwen2.5-0.5B-Instruct, lab15 Qwen2.5-1.5B-Instruct; four languages, K=2, 24 orders x 3 seeds.
"""
import argparse

import pandas as pd

ROWS = (("K-Merge", "kmerge", "kmerge"),
        ("most similar pair", "kmerge", "global_cos"),
        ("oracle (labelled)", "kmerge", "oracle"),
        ("Eq. 3 on dW", "delta_avg", "kmerge"),
        ("TIES", "ties", "kmerge"),
        ("RegMean-style", "gramU", "kmerge"),
        ("split (no avg.)", "split", "kmerge"),
        ("K-Share (no avg.)", "kshare", "kmerge"))


def load(folder):
    d = pd.read_csv(f"{folder}/sequence_summary.csv")
    return d[d["set"] == "4lang"].set_index(["rule", "policy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("small")
    ap.add_argument("large")
    args = ap.parse_args()
    a, b = load(args.small), load(args.large)
    t = pd.DataFrame([{"changed rule": name,
                       "weakest 0.5B": 100 * a.loc[(rule, policy), "worst_normEM"],
                       "weakest 1.5B": 100 * b.loc[(rule, policy), "worst_normEM"],
                       "s.d. of mean 0.5B": 100 * a.loc[(rule, policy), "order_spread_std"],
                       "runs": int(a.loc[(rule, policy), "runs"])} for name, rule, policy in ROWS]).set_index("changed rule")
    print(t.round(1).to_string())
    k = t.loc["K-Merge"]
    who = t.loc[["most similar pair", "oracle (labelled)"]]
    print(f"\nbetter partners: +{who['weakest 0.5B'].max() - k['weakest 0.5B']:.2f} (0.5B), "
          f"+{who['weakest 1.5B'].max() - k['weakest 1.5B']:.2f} (1.5B)")
    print(f"RegMean-style: +{t.loc['RegMean-style', 'weakest 0.5B'] - k['weakest 0.5B']:.2f}; "
          f"split: +{t.loc['split (no avg.)', 'weakest 0.5B'] - k['weakest 0.5B']:.2f} (0.5B)")
    print(f"s.d. of the mean score over the runs: {k['s.d. of mean 0.5B']:.2f} (K-Merge) -> "
          f"{t.loc['split (no avg.)', 's.d. of mean 0.5B']:.2f} (split)")


if __name__ == "__main__":
    main()

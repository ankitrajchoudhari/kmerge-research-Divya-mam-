"""Train/test overlap in the task file of the real benchmark.

    python split_overlap.py kmerge_real/data/tasks_tr800-te150.json --out split_overlap.json

Writes counts, indices and hashes only, no text from the data.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter

LANGS = ("en", "de", "es", "it")


def norm(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def shingles(s, n=5):
    s = norm(s)
    return {s[i:i + n] for i in range(len(s) - n + 1)} or {s}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def key(task, ex):
    return ex["src"] + " || " + ex["q"] if task.startswith("qa") else ex["src"]


def speakers(dialogue):
    return tuple(m.group(1).strip() for m in re.finditer(r"(?m)^([^:\n]{1,40}):", dialogue))


def overlap(task, train, test):
    tr_raw = {key(task, e) for e in train}
    tr_norm = {norm(key(task, e)) for e in train}
    tr_sh = [shingles(key(task, e)) for e in train]
    best = []
    for e in test:
        sh = shingles(key(task, e))
        best.append(max(jaccard(sh, t) for t in tr_sh))
    out = {
        "n_train": len(train),
        "n_test": len(test),
        "exact_raw": sum(key(task, e) in tr_raw for e in test),
        "exact_normalized": [i for i, e in enumerate(test) if norm(key(task, e)) in tr_norm],
        "near_0.80": sum(b >= 0.80 for b in best),
        "near_0.85": [i for i, b in enumerate(best) if b >= 0.85],
        "near_0.90": sum(b >= 0.90 for b in best),
        "max_similarity": round(max(best), 3),
    }
    if task.startswith("qa"):
        ctx = {norm(e["src"]) for e in train}
        out["test_contexts_in_train"] = sum(norm(e["src"]) in ctx for e in test)
        cs = Counter(e["tgt"] in e["src"] for e in test)
        ci = Counter(e["tgt"].lower() in e["src"].lower() for e in test)
        out["answer_in_context"] = round(cs[True] / len(test), 3)
        out["answer_in_context_ignore_case"] = round(ci[True] / len(test), 3)
    return out


def parallel_summaries(tasks):
    en_test = [speakers(e["src"]) for e in tasks["sum_en"]["test"]]
    en_train = Counter(speakers(e["src"]) for e in tasks["sum_en"]["train"])
    out = {}
    for lang in LANGS[1:]:
        test = [speakers(e["src"]) for e in tasks[f"sum_{lang}"]["test"]]
        out[f"sum_{lang}"] = {
            "same_speakers_as_english_test_item": sum(a == b for a, b in zip(test, en_test)),
            "speakers_match_an_english_train_item": sum(s in en_train for s in test),
            "of_which_also_match_their_english_test_item": sum(s in en_train and s == b for s, b in zip(test, en_test)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--out", default="split_overlap.json")
    args = ap.parse_args()
    raw = open(args.tasks, "rb").read()
    tasks = json.loads(raw)
    report = {
        "file": {"md5": hashlib.md5(raw).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest()},
        "similarity": "Jaccard of character 5-grams after lowercasing and removing punctuation; QA uses context + question",
        "tasks": {t: overlap(t, v["train"], v["test"]) for t, v in tasks.items()},
        "translated_summaries": parallel_summaries(tasks),
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    for t, r in report["tasks"].items():
        extra = f"  answer in context {r['answer_in_context']:.3f}" if "answer_in_context" in r else ""
        print(f"{t:7s} exact {r['exact_raw']}  normalized {len(r['exact_normalized'])}  "
              f">=0.85 {len(r['near_0.85'])}  max {r['max_similarity']:.3f}{extra}")
    print(json.dumps(report["translated_summaries"]))


if __name__ == "__main__":
    main()

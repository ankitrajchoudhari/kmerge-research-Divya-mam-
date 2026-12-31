"""Runs a list of control jobs on every GPU of the machine, one process per job group.

usage: run_controls.py BENCH.py JOBS.json HOURS
A group is {"name", "seed", "fast", "input", "model"?, "jobs", "audit"?, "ranks"?, "trace"?, "keep"?, "adapters"?, "date"?}; "input" is the
earlier run whose adapters and scores it starts from, "ranks" the run whose recorded ranks are replayed. "trace" logs
every removed direction, "keep" keeps the final slots and the adapters that the group trained, "adapters" takes them over
from a finished group. Every group writes to
parts/<name>; adapters, data and scores known before are not kept.
Outside Kaggle set KM_WORK (output folder), KM_SOURCES (earlier runs), KM_GPUS ("0" or "0,1") and KM_PER_GPU.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

bench, spec, hours = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), float(sys.argv[3])
gpus = [l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.strip()]
ids = os.environ.get("KM_GPUS", ",".join(str(i) for i in range(max(len(gpus), 1)))).split(",")
start, root = time.time(), Path(os.environ.get("KM_WORK", "/kaggle/working")) / "parts"
SOURCES = Path(os.environ.get("KM_SOURCES", "/kaggle/input"))
NEW = ("ctl_", "arr_", "step_", "offpre", "swap_", "rot", "solo|", "base|")
print(gpus, flush=True)


def find_input(slug):
    return next(p for p in SOURCES.rglob("kmerge_real") if slug in str(p)).parent


def find_run(slug):
    """Top folder of an earlier run whose recorded ranks are replayed."""
    p = next(p for p in SOURCES.rglob("control_ranks.csv") if slug in str(p))
    return next(q for q in reversed(p.parents) if slug in str(q))


def launch(group, gpu):
    out = root / group["name"]
    out.mkdir(parents=True, exist_ok=True)
    if group.get("adapters"):
        for d in (root / group["adapters"]).rglob("adapters/uneven*"):
            shutil.copytree(d, out / "kmerge_real" / "adapters" / d.name, dirs_exist_ok=True)
    day = {"KM_DATE": group["date"]} if group.get("date") else {}
    env = {**os.environ, **day, "CUDA_VISIBLE_DEVICES": str(gpu), "KM_MODE": "CONTROLS", "KM_SEED": str(group["seed"]),
           "KM_FAST": "1" if group["fast"] else "0", "KM_OUT": str(out / "kmerge_real"),
           "KM_INPUT": str(find_input(group["input"])), "KM_STOP": str(start + 3600 * hours),
           "KM_JOBS": json.dumps({"jobs": group["jobs"], "audit": group.get("audit", False),
                                  "ranks_from": str(find_run(group["ranks"])) if group.get("ranks") else "",
                                  "trace": group.get("trace", False), "keep": group.get("keep", False)})}
    if group.get("model"):
        env["KM_MODEL"] = group["model"]
    logf = open(out / "log.txt", "w")
    print(f"[{(time.time() - start) / 60:6.1f} min] {group['name']} on GPU {gpu}", flush=True)
    return subprocess.Popen([sys.executable, bench], env=env, stdout=logf, stderr=subprocess.STDOUT), group, gpu


def tidy(group):
    out = root / group["name"]
    shutil.rmtree(out / "kmerge_real" / "data", ignore_errors=True)
    for f in (out / "kmerge_real").rglob("adapters/*"):
        if not (group.get("keep") and f.name.startswith("uneven")):
            shutil.rmtree(f) if f.is_dir() and not f.is_symlink() else f.unlink()
    for cache in out.rglob("eval_cache.jsonl"):
        lines = [l for l in open(cache, encoding="utf-8") if json.loads(l)["k"].startswith(NEW)]
        cache.write_text("".join(lines), encoding="utf-8")
    keep = ("control_", "one_step", "implementation", "offline_pre", "code_swaps", "rotation", "device", "serving", "update_costs", "error_ranks",
            "eval_cache", "environment", "adapter_quality", "predictions")
    for f in (out / "kmerge_real").rglob("*"):
        if f.is_file() and not f.name.startswith(keep) and not (group.get("keep") and f.parent.name.startswith(("uneven", "slots"))):
            f.unlink()


# a group that already finished is skipped, so the same command continues an interrupted list
queue, running = [g for g in spec if not (root / g["name"] / "finished").exists()], []
free = ids * int(os.environ.get("KM_PER_GPU", "1"))
while queue or running:
    while free and queue:
        running.append(launch(queue.pop(0), free.pop(0)))
        time.sleep(20)
    time.sleep(10)
    for item in list(running):
        proc, group, gpu = item
        if proc.poll() is None:
            continue
        running.remove(item)
        free.append(gpu)
        text = (root / group["name"] / "log.txt").read_text(errors="replace")
        print(f"[{(time.time() - start) / 60:6.1f} min] {group['name']} ended with code {proc.returncode}\n"
              + "\n".join(text.splitlines()[-60:]), flush=True)
        if proc.returncode == 0 and " FAILED: " not in text:
            tidy(group)
            (root / group["name"] / "finished").touch()
print(f"[{(time.time() - start) / 60:6.1f} min] all groups done")

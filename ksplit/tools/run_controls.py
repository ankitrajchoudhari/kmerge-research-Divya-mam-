"""Runs a list of control jobs on every GPU of the machine, one process per job group.

usage: run_controls.py BENCH.py JOBS.json HOURS
A group is {"name", "seed", "fast", "input", "model"?, "jobs", "audit"?}; "input" is the earlier run whose adapters and
scores it starts from. Every group writes to parts/<name>; adapters, data and scores known before are not kept.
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
start, root = time.time(), Path("/kaggle/working/parts")
NEW = ("ctl_", "step_", "offpre", "swap_", "rot", "solo|", "base|")
print(gpus, flush=True)


def find_input(slug):
    return next(p for p in Path("/kaggle/input").rglob("kmerge_real") if slug in str(p)).parent


def launch(group, gpu):
    out = root / group["name"]
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "KM_MODE": "CONTROLS", "KM_SEED": str(group["seed"]),
           "KM_FAST": "1" if group["fast"] else "0", "KM_OUT": str(out / "kmerge_real"),
           "KM_INPUT": str(find_input(group["input"])), "KM_STOP": str(start + 3600 * hours),
           "KM_JOBS": json.dumps({"jobs": group["jobs"], "audit": group.get("audit", False)})}
    if group.get("model"):
        env["KM_MODEL"] = group["model"]
    logf = open(out / "log.txt", "w")
    print(f"[{(time.time() - start) / 60:6.1f} min] {group['name']} on GPU {gpu}", flush=True)
    return subprocess.Popen([sys.executable, bench], env=env, stdout=logf, stderr=subprocess.STDOUT), group, gpu


def tidy(group):
    out = root / group["name"]
    for d in ("adapters", "data"):
        shutil.rmtree(out / "kmerge_real" / d, ignore_errors=True)
    for cache in out.rglob("eval_cache.jsonl"):
        lines = [l for l in open(cache, encoding="utf-8") if json.loads(l)["k"].startswith(NEW)]
        cache.write_text("".join(lines), encoding="utf-8")
    keep = ("control_", "one_step", "implementation", "offline_pre", "code_swaps", "rotation", "device", "serving",
            "eval_cache", "environment", "adapter_quality", "predictions")
    for f in (out / "kmerge_real").rglob("*"):
        if f.is_file() and not f.name.startswith(keep):
            f.unlink()


queue, running = list(spec), []
free = list(range(max(len(gpus), 1)))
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
        tidy(group)
print(f"[{(time.time() - start) / 60:6.1f} min] all groups done")

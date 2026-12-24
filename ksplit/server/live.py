"""Live progress of the server run. It only reads. usage: python3 live.py [once]     Ctrl+C closes it"""
import glob
import json
import os
import re
import subprocess
import sys
import time

work = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
jobs = json.load(open(os.path.join(work, "repo/ksplit/tools/controls_jobs/server.json")))
if not os.path.isdir(os.path.join(work, "sources/kmerge-ksplit-i-l/kmerge_real/adapters")):
    jobs = [g for g in jobs if not g.get("model")]
size = {g["name"]: sum(len(j[3]) * len(j[4]) for j in g["jobs"]) for g in jobs}
label = {"llama": "Llama", "r8": "Rank 8", "r16": "Rank 16", "k2": "Two slots", "rows8": "Removal rules", "indep": "Other init"}
G, Y, R, D, B, X = ("\033[%sm" % c for c in ("92", "93", "91", "90", "1", "0"))


def bar(part, width=34, colour=G):
    n = int(width * min(max(part, 0), 1))
    return colour + "#" * n + D + "." * (width - n) + X


def read(path):
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""


def screen():
    done, rows, last, bad = {}, [], [], []
    for name, n in size.items():
        folder = os.path.join(work, "results/parts", name)
        text = read(os.path.join(folder, "log.txt"))
        lines = re.findall(r"\] (\S+)\s+seed (\d+) K=(\d) r=(\d+)\s+(\w+)\s*: mean (\S+) worst (\S+)", text)
        done[name] = n if os.path.exists(os.path.join(folder, "finished")) else min(len(lines), n)
        bad += re.findall(r"^.*(?:FAILED|not started|Traceback|OutOfMemory).*$", text, re.M)
        if text:
            last = lines or last
    alive = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", work + "/bench.py"], capture_output=True).returncode == 0
    total, now = sum(size.values()), sum(done.values())
    logs = [p for p in glob.glob(work + "/results/parts/*/log.txt") if "check_" not in p]
    state = G + "RUNNING" if alive else (G + "FINISHED" if now == total else R + "NOT RUNNING")
    rows += [f"{B}K-SPLIT+ SERVER RUN{X}    {B}{state}{X}    server time {time.strftime('%H:%M:%S')}", ""]
    rows += [f"  Total  {bar(now / total, 44)} {100 * now / total:5.1f}%   {now} of {total} tests", ""]
    groups = {}
    for name in size:
        k = name.rsplit("_", 1)[0]
        a, b = groups.get(k, (0, 0))
        groups[k] = (a + done[name], b + size[name])
    for k, (a, b) in groups.items():
        rows.append(f"  {label.get(k, k):14s} {bar(a / b, 30, G if a == b else Y)} {a:3d} of {b}")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    rows.append("")
    for g in gpu:
        i, use, mem, cap, temp = [v.strip() for v in g.split(",")]
        rows.append(f"  GPU {i}  {bar(int(use) / 100, 20, Y)} {use:>3s}% busy   {int(mem) / 1024:4.1f} of {int(cap) / 1024:.0f} GB   {temp} C" + ("   <- ours" if i == "1" else ""))
    if last:
        m, s, k, r, o, mean, worst = last[-1]
        rows += ["", f"  Newest result: {m} (seed {s}, {k} slot{'s' if k != '1' else ''}, rank {r}, {o})  mean {mean}  worst {worst}"]
    if logs:
        age = (time.time() - max(os.path.getmtime(p) for p in logs)) / 60
        rows.append(f"  Last log line: {age:.0f} min ago")
    rows.append(f"  Problems: {R + bad[0][:110] + X if bad else 'none'}")
    return rows


once = "once" in sys.argv
try:
    while True:
        out = screen()
        if not once:
            print("\033[2J\033[H", end="")
        print("\n".join(out), flush=True)
        if once:
            break
        print(f"\n  {D}refreshes every 10 seconds. Ctrl+C closes this screen, the run goes on{X}", flush=True)
        time.sleep(10)
except KeyboardInterrupt:
    print("\nclosed. The run was not touched.")

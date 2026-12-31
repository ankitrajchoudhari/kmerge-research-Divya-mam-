"""Live screen of the server run. It only reads. usage: python3 live.py [once]     Ctrl+C closes it"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque

work = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
ours = os.environ.get("KM_GPUS", "1").split(",")[0]
lists = os.path.join(work, "repo/ksplit/tools/controls_jobs/server%s.json")
jobs, more = json.load(open(lists % "")), json.load(open(lists % "_more"))
if any(os.path.isdir(os.path.join(work, "results/parts", g["name"])) for g in more):
    jobs += more
for name in ("_last", "_unequal", "_colors", "_tables", "_llama_day", "_v063"):                       # the newest list that was started
    newer = json.load(open(lists % name))
    if any(os.path.isdir(os.path.join(work, "results/parts", g["name"])) for g in newer):
        jobs = newer
if not os.path.isdir(os.path.join(work, "sources/kmerge-ksplit-i-l/kmerge_real/adapters")):
    jobs = [g for g in jobs if not g.get("model")]
size = {g["name"]: sum(len(j[3]) * len(j[4]) for j in g["jobs"] if j[0] in ("slot", "capacity", "uneven"))
        + sum(len(j[2]) * len(j[3]) for j in g["jobs"] if j[0] in ("rotated", "arrivals")) for g in jobs}
label = {"llama": "Llama", "r8": "Rank 8", "r16": "Rank 16", "k2": "Two slots", "rows8": "Removal rules", "indep": "Other init",
         "rules4": "Rules, rank 4", "lbase": "Llama table", "qbase": "Qwen table", "rand": "Random module",
         "init": "Init table", "uneven": "Unequal sizes", "lsize": "Llama, equal",
         "last": "Slot choice", "un8": "Sizes, rank 8", "unl": "Sizes, Llama", "unx": "Sizes, en+es", "q3b": "Qwen 3B", "unequal": "Same ranks",
         "tq4": "Qwen, rank 4", "tl4": "Llama, rank 4", "tuq": "First saved", "tq8": "Qwen, rank 8", "tm8": "Fixed, Qwen 8", "tml": "Fixed, Llama",
         "tk2": "Two slots", "trot": "Rotated", "tarr": "Every arrival", "tll": "Llama, one day", "one": "One energy", "rev": "Reversed", "arc": "Arrivals C, U"}
G, Y, R, C, D, B, X = ("\033[%sm" % c for c in ("92", "93", "91", "96", "90", "1", "0"))
WIDTH, HEIGHT, EVERY = 44, 5, 2
busy, memory = deque(maxlen=WIDTH), deque(maxlen=WIDTH)
FIELDS = "index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm"


def bar(part, width, colour=G):
    n = int(width * min(max(part, 0), 1))
    return colour + "#" * n + D + "." * (width - n) + X


def graph(values, top, colour):
    """HEIGHT lines, newest value on the right"""
    levels = [round(HEIGHT * min(v / top, 1)) if v <= 0 else max(1, round(HEIGHT * min(v / top, 1))) for v in values]
    levels = [0] * (WIDTH - len(levels)) + levels
    return [f"{top * h / HEIGHT:4.0f} |" + colour + "".join("#" if v >= h else " " for v in levels) + X for h in range(HEIGHT, 0, -1)]


def number(text):
    try:
        return float(text)
    except ValueError:
        return 0.0


def read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def progress():
    done, last, bad, minutes = {}, [], [], 0.0
    for name, n in size.items():
        folder = os.path.join(work, "results/parts", name)
        text = read(os.path.join(folder, "log.txt"))
        lines = re.findall(r"\] (\S+)\s+seed (\d+) K=(\d) r=(\d+)\s+(\w+)\s*: mean (\S+) worst (\S+)", text)
        done[name] = n if os.path.exists(os.path.join(folder, "finished")) else min(len(lines), n)
        stamps = re.findall(r"^\[\s*([\d.]+) min\]", text, re.M)
        minutes += float(stamps[-1]) if stamps else 0
        bad += re.findall(r"^.*(?:FAILED|not started|Traceback|OutOfMemory).*$", text, re.M)
        last = lines or last
    return done, last, bad, minutes


def screen():
    done, last, bad, minutes = progress()
    alive = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", work + "/bench.py"], capture_output=True).returncode == 0
    total, now = sum(size.values()), sum(done.values())
    state = G + "RUNNING" if alive else (G + "FINISHED" if now == total else R + "NOT RUNNING")
    rows = [f"{B}K-SPLIT+ SERVER RUN   {state}{X}   server time {time.strftime('%H:%M:%S')}",
            f" Total {bar(now / total, 50)} {100 * now / total:5.1f}%  {now} of {total} tests"]
    speed = 60 * now / minutes if minutes and now else 0
    rows.append(f" Speed {speed:.1f} tests per hour so far, about {(total - now) / speed:.1f} hours left (rough)" if speed
                else " Speed not known yet, waiting for the first result")
    groups = {}
    for name in size:
        k = name.rsplit("_", 1)[0]
        a, b = groups.get(k, (0, 0))
        groups[k] = (a + done[name], b + size[name])
    cells = [f" {label.get(k, k):13s} {bar(a / b, 18, G if a == b else Y)} {a:3d} of {b:<3d}" for k, (a, b) in groups.items()]
    rows += ["  ".join(cells[i:i + 2]) for i in range(0, len(cells), 2)]
    rows.append("")
    out = subprocess.run(["nvidia-smi", "--query-gpu=" + FIELDS, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    for g in out.strip().splitlines():
        i, use, mem, cap, temp, watt, limit, clock = [v.strip() for v in g.split(",")]
        use, mem, cap = number(use), number(mem) / 1024, number(cap) / 1024 or 1
        rows.append(f" GPU {i} {bar(use / 100, 16, Y)} {use:3.0f}% busy  memory {mem:.1f} used, {cap - mem:.1f} free of {cap:.0f} GB  "
                    f"{temp} C  {number(watt):.0f}/{number(limit):.0f} W  {clock} MHz" + (f"  {C}<- ours{X}" if i == ours else ""))
        if i == ours:
            busy.append(use)
            memory.append(mem)
            top = cap
    if busy:
        rows += ["", f" {'GPU ' + ours + ' busy, %':{WIDTH + 7}s}GPU {ours} memory, GB"]
        rows += [f"{a}  {b}" for a, b in zip(graph(busy, 100, G), graph(memory, top, C))]
        rows.append(f" {D}{'<- last ' + str(WIDTH * EVERY) + ' seconds, newest on the right':{WIDTH + 7}s}{X}")
    disk = shutil.disk_usage(work)
    rows.append(f" Disk  {bar(1 - disk.free / disk.total, 30, R if disk.free < 2e10 else Y)} {disk.free / 2**30:.0f} GB free of {disk.total / 2**30:.0f} GB")
    if last:
        m, s, k, r, o, mean, worst = last[-1]
        rows.append(f" Newest result: {m}, seed {s}, {k} slot{'s' if k != '1' else ''}, rank {r}, {o}: mean {mean}, worst {worst}")
    logs = [p for p in glob.glob(work + "/results/parts/*/log.txt") if "check_" not in p]
    age = f"{(time.time() - max(map(os.path.getmtime, logs))) / 60:.0f} min ago" if logs else "none"
    rows.append(f" Last log line: {age}    Problems: {R + bad[0][:90] + X if bad else 'none'}")
    return rows


if "once" in sys.argv:
    print("\n".join(screen()))
    sys.exit()
try:
    print("\033[2J", end="")
    while True:
        rows = screen() + [f" {D}refreshes every {EVERY} seconds. Ctrl+C closes this screen, the run goes on{X}"]
        print("\033[H" + "\n".join(r + "\033[K" for r in rows) + "\033[J", end="", flush=True)
        time.sleep(EVERY)
except KeyboardInterrupt:
    print("\nclosed. The run was not touched.")

"""Energy of public LoRA adapters on the Hugging Face hub. Rules: proof/public_adapters/PROTOCOL.md

usage: public_adapters.py OUT_FOLDER [accounts per backbone]
Writes listing.csv (what was drawn), adapters.csv (one row per adapter), modules.csv (attention projections per layer).
"""
import csv
import json
import re
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASES = {"Qwen/Qwen2.5-1.5B-Instruct": dict(layers=28, q=(1536, 1536), v=(1536, 256)),        # (in, out)
         "meta-llama/Llama-3.2-1B-Instruct": dict(layers=16, q=(2048, 2048), v=(2048, 512))}
LIMIT = 1.5e9
KEY = re.compile(r"layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight$")
lock = threading.Lock()


def get(url, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "adapter-size-survey"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or i == tries - 1:
                raise
            time.sleep(20 * (i + 1) if e.code == 429 else 3)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3)


def listing(base):
    url = "https://huggingface.co/api/models?limit=1000&full=true&filter=" + urllib.parse.quote("base_model:adapter:" + base, safe="")
    out = []
    while url:
        body, head = get(url)
        out += json.loads(body)
        m = re.search(r'<([^>]+)>; rel="next"', head.get("Link") or "")
        url = m.group(1) if m else None
    return out


def tensors(blob):
    n = struct.unpack("<Q", blob[:8])[0]
    for k, t in json.loads(blob[8:8 + n]).items():
        if k == "__metadata__":
            continue
        a, b = t["data_offsets"]
        raw = blob[8 + n + a:8 + n + b]
        if t["dtype"] == "BF16":
            x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
        elif t["dtype"] in ("F16", "F32", "F64"):
            x = np.frombuffer(raw, {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[t["dtype"]])
        else:
            raise ValueError("dtype " + t["dtype"])
        yield k, x.reshape(t["shape"]).astype(np.float64)


def measure(base, m):
    cfg = json.loads(get(f"https://huggingface.co/{m['id']}/resolve/main/adapter_config.json")[0])
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        return "not a plain LoRA"
    name = re.sub(r"[-_](unsloth|bnb|4bit)", "", str(cfg.get("base_model_name_or_path", "")).lower()).rstrip("/").split("/")[-1]
    if name != base.lower().split("/")[-1]:
        return "other base model in the config"
    blob, _ = get(f"https://huggingface.co/{m['id']}/resolve/main/adapter_model.safetensors")
    pairs, odd = {}, 0
    for k, x in tensors(blob):
        hit = KEY.search(k)
        if hit:
            pairs.setdefault((int(hit[1]), hit[2]), {})[hit[3]] = x
        elif "lora_" in k:
            odd += 1
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale2 = alpha ** 2 / r if cfg.get("use_rslora") else (alpha / r) ** 2
    E = {}
    for (layer, mod), p in pairs.items():
        if set(p) != {"A", "B"} or p["A"].ndim != 2:
            return "incomplete factors"
        E[layer, mod.split(".")[-1]] = scale2 * float(((p["B"].T @ p["B"]) * (p["A"] @ p["A"].T)).sum())
    want = BASES[base]
    for i in range(want["layers"]):
        for q in "qv":
            p = pairs.get((i, f"self_attn.{q}_proj"))
            if p is None:
                return "q_proj or v_proj not adapted in every layer"
            if (p["A"].shape[1], p["B"].shape[0]) != want[q]:
                return "other shapes"
    if not all(np.isfinite(e) for e in E.values()):
        return "not finite"
    qv = {k: e for k, e in E.items() if k[1] in ("q_proj", "v_proj")}
    att = {k: e for k, e in E.items() if k[1] in ("q_proj", "k_proj", "v_proj", "o_proj")}
    if min(qv.values()) <= 0:
        return "zero energy"
    return dict(repo=m["id"], base=base, downloads=m.get("downloads", 0), created=m.get("createdAt", "")[:10], rank=r, alpha=alpha,
                rslora=bool(cfg.get("use_rslora")), modules="+".join(sorted({k[1] for k in E})), other_tensors=odd,
                energy_qkvo=sum(att.values()) if len(att) == 4 * want["layers"] else float("nan"),
                energy_qv=sum(qv.values()), energy_all=sum(E.values())), att


def main():
    out, per_base = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 300
    out.mkdir(parents=True, exist_ok=True)
    fa, fm, fl = (open(out / f"{n}.csv", "w", newline="") for n in ("adapters", "modules", "listing"))
    wa, wm, wl = None, csv.writer(fm), csv.writer(fl)
    wm.writerow(["repo", "layer", "module", "energy"])
    wl.writerow(["base", "repo", "downloads", "result"])
    for base in BASES:
        found = listing(base)
        ok = [m for m in found if not m.get("gated") and not m.get("private")
              and {"adapter_config.json", "adapter_model.safetensors"} <= {s["rfilename"] for s in m.get("siblings", [])}]
        best = {}
        for m in sorted(ok, key=lambda m: (-m.get("downloads", 0), m["id"])):
            best.setdefault(m["id"].split("/")[0], m)
        names = sorted(best)
        draw = [names[i] for i in np.random.default_rng(0).permutation(len(names))[:per_base]]
        print(f"{base}: {len(found)} listed, {len(ok)} with files, {len(names)} accounts, {len(draw)} drawn", flush=True)
        why = Counter()

        def one(who):
            nonlocal wa
            m = best[who]
            try:
                size = int(urllib.request.urlopen(urllib.request.Request(
                    f"https://huggingface.co/{m['id']}/resolve/main/adapter_model.safetensors", method="HEAD"), timeout=60).headers["Content-Length"])
                res = "too large" if size > LIMIT else measure(base, m)
            except Exception as e:
                res = f"not readable: {type(e).__name__}"
            with lock:
                why[res if isinstance(res, str) else "kept"] += 1
                wl.writerow([base, m["id"], m.get("downloads", 0), res if isinstance(res, str) else "kept"])
                if not isinstance(res, str):
                    if wa is None:
                        wa = csv.DictWriter(fa, list(res[0]))
                        wa.writeheader()
                    wa.writerow(res[0])
                    wm.writerows([m["id"], i, mod, e] for (i, mod), e in sorted(res[1].items()))
                for f in (fa, fm, fl):
                    f.flush()
                if sum(why.values()) % 25 == 0:
                    print(sum(why.values()), dict(why), flush=True)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, draw))
        print(base, dict(why), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()

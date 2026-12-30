"""Public adapters in one slot. Rules: proof/public_adapters/PROTOCOL_MERGE.md

usage: public_merge.py NOTEBOOK ADAPTERS.csv OUT_FOLDER [part of parts, such as 0/2, or groups, such as 3,7] [screen.csv of an earlier run]
Uses the fitting functions of the notebook as they are. Writes screen.csv, scores.csv and slots.csv.
"""
import ast
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_adapters import KEY, get, tensors  # noqa: E402

BASE = os.environ.get("KM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MODULES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
SLOT, SIZE, GROUPS, PROMPTS, NEW, MAX_LOSS = 4, 12, int(os.environ.get("KM_GROUPS", 8)), 64, 48, 4
KINDS = [("O", "o_o"), ("U", "u_at_o"), ("C", "c_at_o"), ("U_free", "u_c_free")]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
start = time.time()


def log(*a):
    print(f"[{(time.time() - start) / 60:6.1f} min]", *a, flush=True)


single = torch.linalg.eigh
fallbacks = []


def eigh(M, *a, **k):
    """Double precision on the CPU where the usual routine does not converge."""
    try:
        return single(M, *a, **k)
    except torch._C._LinAlgError:
        fallbacks.append(tuple(M.shape))
        e, Q = single(M.double().cpu(), *a, **k)
        return e.to(M), Q.to(M)


torch.linalg.eigh = eigh


def notebook_functions(path):
    """Imports, functions and plain settings of the notebook, without running it."""
    g = {"__name__": "bench", "DEVICE": DEVICE, "SLOT_FILE": os.path.join(tempfile.mkdtemp(), "slot.pt"), "R": SLOT, "LORA_R": 32,
         "log": log, "FAC": {}}
    want = {"RULES", "CORE_COST", "STORED", "REFITS", "KSP", "SCHEDULES"}
    for c in json.loads(Path(path).read_text())["cells"]:
        if c["cell_type"] != "code":
            continue
        tree = ast.parse("".join(l for l in c["source"] if not l.lstrip().startswith(("!", "%"))))
        for n in tree.body:
            names = {t.id for t in getattr(n, "targets", []) if isinstance(t, ast.Name)}
            if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef)) or names & want:
                try:
                    exec(compile(ast.Module([n], []), path, "exec"), g)
                except ImportError:
                    pass
    g["DEVICE"], g["log"] = DEVICE, log
    return g


def load_adapter(repo):
    cfg = json.loads(get(f"https://huggingface.co/{repo}/resolve/main/adapter_config.json")[0])
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / r ** 0.5 if cfg.get("use_rslora") else alpha / r
    parts = {}
    for k, x in tensors(get(f"https://huggingface.co/{repo}/resolve/main/adapter_model.safetensors")[0]):
        hit = KEY.search(k)
        if hit and hit[2].split(".")[-1] in MODULES:
            parts.setdefault(f"layers.{hit[1]}.{hit[2]}", {})[hit[3]] = torch.from_numpy(x.astype(np.float32))
    return {mk: (p["B"] * scale, p["A"]) for mk, p in sorted(parts.items(), key=lambda kv: (int(kv[0].split(".")[1]), kv[0]))}


class Model:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
        self.net = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
                                                        attn_implementation="sdpa").to(DEVICE).eval()
        self.now, self.shape = None, {}
        for name, m in self.net.named_modules():
            if name.split(".")[-1] in MODULES:
                mk = name[name.index("layers."):]
                self.shape[mk] = (m.out_features, m.in_features)
                m.register_forward_hook(self.hook(mk))

    def hook(self, mk):
        def add(_, args, out):
            if self.now is None:
                return out
            B, A = self.now[mk]
            return out + ((args[0].float() @ A.T) @ B.T).to(out.dtype)
        return add

    def use(self, rep):
        self.now = None if rep is None else {mk: (B.to(DEVICE).float(), A.to(DEVICE).float()) for mk, (B, A) in rep.items()}

    @torch.no_grad()
    def answers(self, prompts, batch=32):
        out = []
        for i in range(0, len(prompts), batch):
            enc = self.tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            gen = self.net.generate(**enc, max_new_tokens=NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    repetition_penalty=1.0, pad_token_id=self.tok.pad_token_id)
            for ids, row in zip(gen[:, enc.input_ids.shape[1]:].tolist(), enc.input_ids):
                stop = [j for j, t in enumerate(ids) if t in STOP]
                out.append(ids[:stop[0] + 1] if stop else ids)
        return out

    @torch.no_grad()
    def logprobs(self, prompts, answers):
        """Log-probabilities at the answer positions, one row per answer token."""
        rows = [self.tok(p, add_special_tokens=False).input_ids for p in prompts]
        width = max(len(p) + len(a) for p, a in zip(rows, answers))
        ids = torch.full((len(rows), width), self.tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for i, (p, a) in enumerate(zip(rows, answers)):
            ids[i, width - len(p) - len(a):] = torch.tensor(p + a)
            mask[i, width - len(p) - len(a):] = 1
        most = max(map(len, answers))
        pos = (mask.cumsum(1) - 1).clamp_min(0)
        logits = self.net(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), position_ids=pos.to(DEVICE),
                          logits_to_keep=most + 1).logits
        return torch.cat([logits[i, -len(a) - 1:-1] for i, a in enumerate(answers)]).float().log_softmax(-1)


def compare(model, prompts, answers, reps, batch=16):
    """Agreement with the first entry of reps, KL from it and the loss of the answers, per entry."""
    total = {k: np.zeros(4) for k in reps}
    for i in range(0, len(prompts), batch):
        ref = None
        flat = torch.tensor([t for a in answers[i:i + batch] for t in a], device=DEVICE)
        for k, rep in reps.items():
            model.use(rep)
            lp = model.logprobs(prompts[i:i + batch], answers[i:i + batch])
            ref = lp if ref is None else ref
            kl = (ref.exp() * (ref - lp)).nan_to_num(0.0).sum()
            total[k] += [float((lp.argmax(-1) == ref.argmax(-1)).sum()), float(kl), float(-lp.gather(1, flat[:, None]).sum()), len(flat)]
    return {k: dict(agree=v[0] / v[3], kl=v[1] / v[3], loss=v[2] / v[3], tokens=int(v[3])) for k, v in total.items()}


def questions(tok):
    path = os.environ.get("KM_PROMPTS")
    text = Path(path).read_text() if path else get("https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl")[0].decode()
    rows = [json.loads(l) for l in text.splitlines() if l.strip()]
    rows = [x["instruction"].strip() for x in rows if not x["context"].strip() and len(x["instruction"]) < 400]
    pick = np.random.default_rng(0).permutation(len(rows))[:PROMPTS]
    return [tok.apply_chat_template([{"role": "user", "content": rows[i]}], tokenize=False, add_generation_prompt=True) for i in pick]


def writer(path, names):
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, names)
    w.writeheader()
    return f, w


def main():
    global STOP
    notebook, table, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    which = sys.argv[4] if len(sys.argv) > 4 else "0/1"
    mine = (lambda g: g % int(which.split("/")[1]) == int(which.split("/")[0])) if "/" in which else (lambda g: str(g) in which.split(","))
    known = [r["repo"] for r in csv.DictReader(open(sys.argv[5])) if r["result"] == "used"] if len(sys.argv) > 5 else None
    out.mkdir(parents=True, exist_ok=True)
    lib, model = notebook_functions(notebook), Model()
    STOP = {model.tok.eos_token_id, model.tok.pad_token_id} | set(np.atleast_1d(model.net.generation_config.eos_token_id or []).tolist())
    prompts = questions(model.tok)
    pool = sorted(r["repo"] for r in csv.DictReader(open(table)) if "Qwen2.5-1.5B" in r["base"] and set(r["modules"].split("+")) == MODULES and int(r["rank"]) <= 32)
    pool = [pool[i] for i in np.random.default_rng(0).permutation(len(pool))]
    if known:
        pool = known
    log(f"{len(pool)} adapters, {len(prompts)} prompts")
    fs, ws = writer(out / "screen.csv", ["repo", "result", "base_agree", "base_loss", "base_kl", "length", "energy"])
    keep, cache = [], Path(tempfile.mkdtemp())
    for repo in pool:
        if len(keep) == GROUPS * SIZE:
            break
        row = {"repo": repo}
        if known and not mine(len(keep) // SIZE):
            keep.append((repo, None, None))
            continue
        try:
            rep = LOAD(repo)
            if {mk: (B.shape[0], A.shape[1]) for mk, (B, A) in rep.items()} != model.shape:
                raise ValueError("shapes")
            model.use(rep)
            text = model.answers(prompts)
            s = compare(model, prompts, text, {"self": rep, "base": None})["base"]
            row.update(base_agree=s["agree"], base_loss=s["loss"], base_kl=s["kl"], length=float(np.mean([len(a) for a in text])),
                       energy=sum(float(lib["frob_energy"](p)) for p in rep.values()))
            row["result"] = ("same as the base model" if s["agree"] > 0.95 else "broken text" if not s["loss"] <= MAX_LOSS
                             else "short answers" if row["length"] < 8 else "used")
        except Exception as e:
            row["result"] = f"not readable: {type(e).__name__}"
        if known and row["result"] != "used":
            raise RuntimeError(f"{repo}: {row['result']}, used before")
        if row["result"] == "used":
            if mine(len(keep) // SIZE):
                torch.save((rep, text), cache / f"{len(keep)}.pt")
            keep.append((repo, row["energy"], s))
        ws.writerow(row)
        fs.flush()
    groups = len(keep) // SIZE
    log(f"{len(keep)} used, {groups} groups")
    fo, wo = writer(out / "scores.csv", ["group", "position", "repo", "energy", "rule", "agree", "kl", "kl_kept", "error", "peak", "base_agree", "tokens"])
    fr, wr = writer(out / "slots.csv", ["group", "rule", "directions", "peak"])
    for g in filter(mine, range(groups)):
        ids = list(range(g * SIZE, (g + 1) * SIZE))
        data = {i: torch.load(cache / f"{i}.pt") for i in ids}
        lib["FAC"][g] = {i: {mk: (B.to(DEVICE), A.to(DEVICE)) for mk, (B, A) in data[i][0].items()} for i in ids}
        cap = SLOT * sum(a + b for a, b in model.shape.values())
        stored, peak, plan = {}, {}, None
        for name, rule in KINDS:
            stored[name], hist, used = lib["codes_stream"](ids, g, rule, plan if lib["RULES"][rule].get("ranks") else None)
            plan = hist if name == "O" else plan
            peak[name] = used / cap
            assert peak[name] <= 1
            wr.writerow({"group": g, "rule": name, "directions": sum(hist[-1].values()), "peak": peak[name]})
            log(f"group {g}: {name} stored, {sum(hist[-1].values())} directions, slot {peak[name]:.4f}")
        fr.flush()
        log(f"group {g}: {len(fallbacks)} eigenvalue problems solved in double precision so far")
        for pos, i in enumerate(ids):
            res = compare(model, prompts, data[i][1], {"self": data[i][0], "base": None, **{n: stored[n][i] for n, _ in KINDS}})
            for n, _ in KINDS:
                err = sum(lib["dist2"](lib["FAC"][g][i][mk], stored[n][i][mk]) for mk in model.shape) / keep[i][1]
                wo.writerow({"group": g, "position": pos + 1, "repo": keep[i][0], "energy": keep[i][1], "rule": n, "agree": res[n]["agree"],
                             "kl": res[n]["kl"], "kl_kept": 1 - res[n]["kl"] / res["base"]["kl"], "error": err, "peak": peak[n],
                             "base_agree": res["base"]["agree"], "tokens": res[n]["tokens"]})
            fo.flush()
        del lib["FAC"][g]
        log(f"group {g} scored")
    log("done")


STOP, LOAD = set(), load_adapter
if __name__ == "__main__":
    main()

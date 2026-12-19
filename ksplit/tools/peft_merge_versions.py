"""K-Merge's merge step under several PEFT versions, on random factors with Qwen2.5-1.5B shapes.

K-Merge's released code (github.com/donaldssh/K-Merge, commit 6c4d531) does not pin PEFT. For each version this
script installs PEFT into its own folder, runs the code's sequence on three adapters (merge the slot with the new
adapter using add_weighted_adapter(..., [1 - 1/m, 1/m], combination_type="linear"), then copy the result back with
weight 1) and compares the stored update with s (B_1 + ... + B_m)(A_1 + ... + A_m) / m, s = alpha / r.

usage: python peft_merge_versions.py WORK_DIR VERSION [VERSION ...]
"""
import json
import os
import subprocess
import sys

STEP = r'''
import json, math, sys, torch
import peft
from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
shapes = {"q_proj": (1536, 1536), "k_proj": (256, 1536), "v_proj": (256, 1536), "o_proj": (1536, 1536)}
r, alpha, m_max = 32, 128, 3


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for name, (o, i) in shapes.items():
            setattr(self, name, torch.nn.Linear(i, o, bias=False))

    def forward(self, x):
        return x


cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=list(shapes))
model = get_peft_model(Toy(), cfg, adapter_name="t0")
facs = []
for k in range(m_max):
    if k:
        model.add_adapter(f"t{k}", cfg)
    f = {}
    for name, (o, i) in shapes.items():
        layer = getattr(model.base_model.model, name)
        B, A = torch.randn(o, r) * 0.01, torch.randn(r, i) / math.sqrt(i)
        layer.lora_B[f"t{k}"].weight.data = B.clone()
        layer.lora_A[f"t{k}"].weight.data = A.clone()
        f[name] = (B, A)
    facs.append(f)
out, slot = [], "t0"
for m in range(2, m_max + 1):
    model.add_weighted_adapter([slot, f"t{m - 1}"], [1 - 1 / m, 1 / m], "temp", combination_type="linear")
    if slot != "t0":
        model.delete_adapter(slot)
    slot = f"cluster_m{m}"
    model.add_weighted_adapter(["temp"], [1.0], slot, combination_type="linear")
    model.delete_adapter("temp")
    for name in shapes:
        layer = getattr(model.base_model.model, name)
        B, A, s = layer.lora_B[slot].weight.data, layer.lora_A[slot].weight.data, layer.scaling[slot]
        sB = sum(f[name][0] for f in facs[:m])
        sA = sum(f[name][1] for f in facs[:m])
        want = (alpha / r) * sB @ sA / m
        got = s * B @ A
        out.append({"peft": peft.__version__, "step": m, "module": name, "scaling": s,
                    "update_err": float((got - want).norm() / want.norm()),
                    "B_coef": float((B * sB).sum() / (sB * sB).sum()), "A_coef": float((A * sA).sum() / (sA * sA).sum())})
print(json.dumps(out))
'''


def main():
    work, versions = sys.argv[1], sys.argv[2:]
    os.makedirs(work, exist_ok=True)
    script = os.path.join(work, "kmerge_step.py")
    with open(script, "w") as f:
        f.write(STEP)
    rows = []
    for v in versions:
        target = os.path.join(work, f"peft-{v}")
        if not os.path.isdir(target):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", target, f"peft=={v}"],
                           check=True)
        env = dict(os.environ, PYTHONPATH=target)
        res = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, cwd=work)
        if res.returncode:
            print(f"peft {v}: failed\n{res.stderr[-800:]}")
            continue
        got = json.loads(res.stdout.strip().splitlines()[-1])
        rows += got
        worst = max(g["update_err"] for g in got)
        print(f"peft {v}: largest relative update error {worst:.2e}; " + "; ".join(
            f"m={g['step']} scaling {g['scaling']:g}, B = {g['B_coef']:.4f} x sum B, A = {g['A_coef']:.4f} x sum A"
            for g in got if g["module"] == "q_proj"))
    with open(os.path.join(work, "peft_merge_versions.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

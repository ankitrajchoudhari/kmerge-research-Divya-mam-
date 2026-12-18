"""Runs the notebook's code cells in order, in one interpreter, on a CPU with the tiny model and generated data.

usage: run_cells.py NOTEBOOK_OR_CELL_DIR OUT_DIR MODEL_DIR [LAST_CELL]

A test-only run mode (CPU_TEST) is added to the MODE table before the cells run; it covers every method
reported in the paper, small sizes, two arrival orders, the crowded slot, K-Merge++, routing and the
black-hole analysis. The notebook files themselves are not modified.
"""
import json
import os
import sys
import time
from pathlib import Path

src, out_dir, model_dir = sys.argv[1:4]
last = int(sys.argv[4]) if len(sys.argv) > 4 else None

CPU_TEST = '''
    "CPU_TEST": dict(seeds=[0], n_train=24, n_test=4, epochs=2, lr=5e-3, micro=4, accum=1, Ks=[2],
                     orders=["random", "random2"],
                     methods=REPORTED + NEW_METHODS + MERGE25 + ABLATIONS,
                     stream_methods=REPORTED + NEW_METHODS + MERGE25, online_K=[2],
                     stress_r=[4], stress_seeds=[0],
                     stress_methods=["kmerge", "regmean", "split", "kshare", "adaptive"] + NEW_METHODS + MERGE25 + ABLATIONS,
                     routing=[(2, 4)], routing_methods=["adaptive", "ksplit_plus"], kmpp=True, kmpp_K=[2],
                     kmpp_methods=["kmerge", "kmerge_off"], bh_orders=20),
'''
REPORTED = 'REPORTED = ["kmerge", "linear", "ties", "dare_ties", "regmean", "split", "kshare", "adaptive"]\n'

path = Path(src)
if path.is_dir():
    cells = [p.read_text() for p in sorted(path.glob("c0[1-9]*"))]
else:
    nb = json.loads(path.read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
setup = next(i for i, c in enumerate(cells) if "\nMODE = {" in c)
cells[setup] = cells[setup].replace("\nMODE = {", "\n" + REPORTED + "MODE = {" + CPU_TEST, 1)

os.environ.update(KM_MODE="CPU_TEST", KM_MODEL=model_dir, KM_FAKE_DATA="1", KM_OUT=out_dir, KM_DTYPE="fp32",
                  KM_INPUT="/nonexistent")
import torch  # noqa: E402

torch.set_num_threads(2)
namespace = {"__name__": "__main__"}
t0 = time.time()
for i, code in enumerate(cells[:last]):
    exec(compile(code, f"<cell {i + 1}>", "exec"), namespace)
    print(f"### cell {i + 1} finished ({time.time() - t0:.0f}s)", flush=True)

"""Packs the benchmark cells, the two-GPU launcher and a job list into one Kaggle notebook.

usage: controls_kernel.py NOTEBOOK LAUNCHER JOBS.json HOURS OUT.ipynb
"""
import json
import sys
from pathlib import Path

notebook, launcher, jobs, hours, out = sys.argv[1:6]
code = ["".join(c["source"]) for c in json.loads(Path(notebook).read_text())["cells"] if c["cell_type"] == "code"]
bench = "\n\n\n".join(c.rstrip() for c in code[:-1]) + "\n"          # everything except the results cell
compile(bench, "bench.py", "exec")


def cell(kind, text):
    extra = {"execution_count": None, "outputs": []} if kind == "code" else {}
    return {"cell_type": kind, "metadata": {}, "source": text, **extra}


cells = [cell("markdown", "# K-Split+ controls\nThe benchmark cells of `kmerge_ksplit.ipynb` in the CONTROLS mode, one process per GPU."),
         cell("code", "%%writefile bench.py\n" + bench),
         cell("code", "%%writefile run_controls.py\n" + Path(launcher).read_text()),
         cell("code", "%%writefile jobs.json\n" + Path(jobs).read_text()),
         cell("code", f"!pip install -q peft sentencepiece 2>&1 | tail -1\n!python run_controls.py bench.py jobs.json {hours}")]
meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
Path(out).write_text(json.dumps({"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 4}))

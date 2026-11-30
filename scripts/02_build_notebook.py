"""Assemble the single analysis notebook from its source stages and (optionally) execute it top to bottom.

Run:
  python scripts/02_build_notebook.py            # build only
  python scripts/02_build_notebook.py --execute  # build + run
Output: notebooks/floods_without_relief_analysis.ipynb (executed in place, outputs kept).
"""
import subprocess, sys
from pathlib import Path
import jupytext, nbformat

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "src"
parts = ["p01_setup_data.py", "p02_indices_partA.py", "p03_case_M1_M2.py", "p04_M3_M4_M5.py",
         "p05_partC_validation.py", "p06_synthesis_figures.py"]
text = "\n\n".join((SRC / p).read_text(encoding="utf-8") for p in parts)
# comment_magics=False: never turn comments such as "# copy ..." into IPython magics
nb = jupytext.reads(text, fmt={"extension": ".py", "format_name": "percent", "comment_magics": False})
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = ROOT / "notebooks" / "floods_without_relief_analysis.ipynb"
nbformat.write(nb, out)
print("wrote", out, len(nb.cells), "cells")

if "--execute" in sys.argv:
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3", str(out)]
    print(" ".join(cmd))
    r = subprocess.run(cmd, cwd=str(ROOT / "notebooks"))
    sys.exit(r.returncode)

"""
Execute DL setup (cell 12) + training (cell 13) from data.ipynb.

- Full training (default): do **not** set SMARTAGRI_QUICK_TRAIN — all epochs
  (EPOCHS_HEAD, EPOCHS_FINETUNE) and full steps per epoch.
- Quick smoke test: set SMARTAGRI_QUICK_TRAIN=1 (1 epoch/phase, few steps).

Usage:
  python run_training_nb_cells.py
  set SMARTAGRI_QUICK_TRAIN=1 & python run_training_nb_cells.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    import nbformat
    from nbclient import NotebookClient
except ImportError as e:
    print("Install: pip install nbclient nbformat", file=sys.stderr)
    raise

ROOT = Path(__file__).resolve().parent
NB = ROOT / "data.ipynb"


def main() -> None:
    if not NB.is_file():
        print(f"Notebook not found: {NB}", file=sys.stderr)
        sys.exit(1)

    nb = nbformat.read(NB, as_version=4)
    if len(nb.cells) < 14:
        print("Notebook too short: expected cells 12–13", file=sys.stderr)
        sys.exit(1)

    sub = nbformat.v4.new_notebook()
    sub.cells = [nb.cells[12], nb.cells[13]]
    sub.metadata = nb.metadata

    timeout = 600 if os.environ.get("SMARTAGRI_QUICK_TRAIN", "").strip() else 86400 * 7
    client = NotebookClient(
        sub,
        timeout=timeout,
        kernel_name="python3",
        allow_errors=False,
    )
    print("Executing data.ipynb cells 12–13 (DL setup + train)...")
    print("SMARTAGRI_QUICK_TRAIN =", repr(os.environ.get("SMARTAGRI_QUICK_TRAIN", "")))
    client.execute()
    out = ROOT / "data_training_executed.ipynb"
    nbformat.write(sub, out)
    print("Done. Outputs saved to:", out)


if __name__ == "__main__":
    main()

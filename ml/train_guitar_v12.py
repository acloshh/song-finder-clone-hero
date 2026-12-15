"""Compatibility entrypoint delegating to `ml/cloud/train_guitar_v12.py`."""
from __future__ import annotations

from pathlib import Path
import sys

_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from cloud.train_guitar_v12 import build_arg_parser, main, run_guitar_v12_training  # noqa: F401

if __name__ == "__main__":
    main()

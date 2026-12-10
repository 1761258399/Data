#!/usr/bin/env python3
"""Evaluate a saved model using the numerical core matching its training data."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code/offline"))
from prepared_gpr_workflow import uses_prepared_training

if uses_prepared_training():
    from prepared_gpr_workflow import main_evaluate
else:
    sys.path.insert(0, str(root / "src"))
    from en3_gpr16.cli import main_evaluate

if __name__ == "__main__":
    main_evaluate()

#!/usr/bin/env python3
"""Train EN3, dispatching prepared32 data to its matching numerical core."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code/offline"))
from prepared_gpr_workflow import uses_prepared_training

if uses_prepared_training():
    from prepared_gpr_workflow import main_train
else:
    sys.path.insert(0, str(root / "src"))
    from en3_gpr16.cli import main_train

if __name__ == "__main__":
    main_train()

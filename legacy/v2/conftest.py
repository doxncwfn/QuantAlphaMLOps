"""Guard: these tests must exercise the frozen copy in legacy/v2/src, never the new src/qam.

The new package is installed in editable mode, so without PYTHONPATH=src the import would
silently resolve to it and the run would test the wrong code.
"""
from pathlib import Path

import qam

LEGACY_V2_ROOT = Path(__file__).resolve().parent
if not Path(qam.__file__).resolve().is_relative_to(LEGACY_V2_ROOT):
    raise RuntimeError(
        f"legacy/v2 tests imported qam from {qam.__file__}; run legacy/v2/run_tests.sh"
    )

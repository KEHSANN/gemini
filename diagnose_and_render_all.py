#!/usr/bin/env python3
"""Root-level entry-point delegating directly to ``contact_rl.scripts.diagnose``.

Keeping this file as a thin wrapper prevents drift against ``contact-diagnose``
(ensuring ``torch.no_grad()``, ``SLOPE_SOFT_TERRAINS_CFG`` terrain pinning, and
``auto_match_actor_cfg_to_checkpoint`` always stay in sync).

Usage:
  uv run --no-sync python diagnose_and_render_all.py --checkpoint latest
  uv run --no-sync contact-diagnose --checkpoint latest
"""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
  sys.path.insert(0, str(_SRC))

from contact_rl.scripts.diagnose import (  # noqa: E402, F401
  CONDITIONS,
  FIG6_DURATIONS,
  FIG7_GRID_N,
  FIG7_VEL_MAX,
  ConditionSpec,
  apply_diagnostic_batch,
  build_arg_parser,
  main,
  run_diagnostics,
)

if __name__ == "__main__":
  main()

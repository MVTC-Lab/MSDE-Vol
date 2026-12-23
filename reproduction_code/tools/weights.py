"""Locate the v10 baseline weights. The main model uses artifacts/model."""

from pathlib import Path
import os


def weights_dir(root):
    configured = os.environ.get("MSDE_BASELINE_WEIGHTS")
    root = Path(root).resolve()
    candidates = (
        [Path(configured).expanduser()]
        if configured
        else [root / "artifacts/baselines", root.parent / "submit_weights_v10"]
    )
    for path in candidates:
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError(
        "Baseline weights missing. Supply ../submit_weights_v10 or set MSDE_BASELINE_WEIGHTS."
    )

"""Thin wrapper delegating local Mac dashboard to scripts/live_dashboard.py."""

from __future__ import annotations

from pathlib import Path
import sys

LOCAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LOCAL_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.live_dashboard import main  # noqa: E402

if __name__ == "__main__":
    main(
        default_dataset="telco",
        default_outputs_root=LOCAL_DIR / "outputs",
        default_state_path=LOCAL_DIR / "live_state.json",
    )

#!/usr/bin/env python3
"""Build final-experiment tool-library and retrieval-case artifacts."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from final_experiment.dataset_builder import main  # noqa: E402


if __name__ == "__main__":
    main()


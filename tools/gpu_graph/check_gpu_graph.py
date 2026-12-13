"""Standalone entry point for the mobile GPU graph checker."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.check_gpu_graph import inspect_graph, main, model_offsets


if __name__ == "__main__":
    sys.exit(main())

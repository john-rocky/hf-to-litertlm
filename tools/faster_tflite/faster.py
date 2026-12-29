# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     'ai-edge-litert==2.5.0',
#     'litert-lm-builder==0.21.0',
#     'numpy==2.5.5',
#     'scipy>=1.9',
# ]
# ///
"""Make a finished .tflite file faster. `uv run faster.py --help` lists the commands."""
import sys

from faster_tflite.cli import main

if __name__ == "__main__":
    sys.exit(main())

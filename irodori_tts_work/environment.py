"""Local paths and process settings shared by the export tools.

`reproduce_rf.sh` sets IRODORI_ROOT to the folder that holds `src/` (the upstream
checkout), `model/`, `codec/` and `work/`.
"""
import os
from pathlib import Path
import sys

ROOT = Path(os.environ["IRODORI_ROOT"]).resolve()
WORK = ROOT / "work"
OUT = WORK / "out"
CHECKPOINT = ROOT / "model" / "model.safetensors"
CODEC = ROOT / "codec" / "weights.pth"
TEXT_LEN = 256
CAPTION_LEN = 128
REF_FRAMES = 750
SAMPLE_RATE = 48000
HOP = 1920

os.environ.update(
    OMP_NUM_THREADS="8",
    MKL_NUM_THREADS="8",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    TMPDIR=str(WORK / "out"),
    XDG_CACHE_HOME=str(WORK / "out" / "cache"),
)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# The PDD cards replace the class before the upstream strict state-dict load.
if os.environ.get("IRODORI_PDD_STEPS"):
    from pdd_reference import install

    install(int(os.environ["IRODORI_PDD_STEPS"]))

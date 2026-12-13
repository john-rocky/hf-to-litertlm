"""Run an LFM2 export script with the ShortConv state zeroed at position 0.

With LiteRT-LM 0.19.2, a reused Engine can hand a new conversation the ShortConv state of the
previous one. `stock_lfm2_conv` in scripts/convert.py makes the exported graph zero that state
whenever a prefill starts at position 0.

    python export_lfm_zeroed.py <export script> <export args...>
"""
import runpy
import sys
from pathlib import Path

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")
sys.path.insert(0, SCRIPTS)
from convert import stock_lfm2_conv  # noqa: E402
sys.path.remove(SCRIPTS)  # the export script must not resolve its imports there
from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv  # noqa: E402


def main(argv):
    script, *args = argv
    stock = Lfm2ShortConv.forward
    with stock_lfm2_conv({"model_type": "lfm2"}):
        if Lfm2ShortConv.forward is stock:
            raise SystemExit("the LFM2 ShortConv patch did not apply")
        print("lfm2 short-conv zeroing at position 0: applied", flush=True)
        sys.argv = [script, *args]
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise


if __name__ == "__main__":
    main(sys.argv[1:])

"""The LFM2 conversion scripts export under the ShortConv zeroing of scripts/convert.py."""
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
LFM_DIR = ROOT / "lfm_work"
sys.path.insert(0, str(LFM_DIR))
import export_lfm_zeroed  # noqa: E402
sys.path.remove(str(LFM_DIR))


class ScriptsRouteExports(unittest.TestCase):
    def test_every_export_goes_through_the_wrapper(self):
        for name in ("convert_lfm2_700m.sh", "convert_lfm25_350m.sh", "convert_lfm2_26b.sh", "convert_lfm2_26b_exp.sh"):
            text = (LFM_DIR / name).read_text()
            exports = re.findall(r'"\$HERE/export_lfm\S*\.py"', text)
            self.assertTrue(exports, name)
            for line in text.splitlines():
                if re.search(r'"\$HERE/export_lfm(2|25)_\S+\.py"', line):
                    self.assertIn('"$HERE/export_lfm_zeroed.py" "$HERE/export_', line, f"{name}: {line}")


class WrapperAppliesThePatch(unittest.TestCase):
    def test_the_export_script_runs_patched_with_its_arguments(self):
        from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv
        stock = Lfm2ShortConv.forward
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "seen.txt"
            script = Path(tmp) / "fake_export.py"
            script.write_text(
                "import json, sys\n"
                "from litert_torch.generative.export_hf.model_ext.lfm2.short_conv import Lfm2ShortConv\n"
                "json.dump([Lfm2ShortConv.forward.__name__, sys.argv[2:], sys.path], open(sys.argv[1], 'w'))\n")
            before = list(sys.path)
            export_lfm_zeroed.main([str(script), str(out), "out_fp", "--fp"])
            name, args, path = json.loads(out.read_text())
            self.assertEqual((name, args), ("conv", ["out_fp", "--fp"]))
            self.assertEqual(path, before)  # the wrapper leaves the import path as it found it
        self.assertIs(Lfm2ShortConv.forward, stock)


if __name__ == "__main__":
    unittest.main()

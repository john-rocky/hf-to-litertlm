"""Report stored scales independently of the choice used for rounding."""
import json

from tests.test_original import Folder, run_model, write_original


class Storage(Folder):
    def test_scale_widths(self):
        path = self.folder / "model.litertlm"
        report = self.folder / "model.json"
        code, text = run_model(write_original(self.folder, "llama"), path, "--bits", 4, "--threads", 1,
                               "--context", 128, "--output-scales", 64, "--json", report)
        self.assertEqual(code, 0, text)
        found = json.loads(report.read_text())
        self.assertEqual(found["stored_scales"]["head"], {"block": 0, "scale_bits": 32})
        self.assertEqual(found["stored_scales"]["0.q"], {"block": 32, "scale_bits": 16})
        self.assertEqual(found["scale_bits"], 32)  # of the output matrix
        self.assertIn("one 32-bit scale a row", text)

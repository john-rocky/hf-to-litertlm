"""One conversion per process so the process high water marks are independent."""
import json
import os
import subprocess
import sys

from test_original import Folder, write_original
from test_expert_weights import checkpoint


class Peaks(Folder):
    def measure(self, bits):
        output = self.folder / "result.litertlm"
        report = self.folder / "result.json"
        done = subprocess.run([sys.executable, "-B", "fast.py", "model", str(self.folder), str(output),
                               "--json", str(report), "--bits", str(bits), "--context", "256", "--prompt-lengths", "16",
                               "--threads", "1", "--no-test", "--no-gpu"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        result = json.loads(report.read_text())
        plan = result["cpu_memory"]
        self.assertEqual(max(plan["stages"].values()), plan["peak_bytes"])
        self.assertTrue(result["same_weights"]["same"])
        if os.environ.get("FAST_MEASURE"):
            with open("peaks.log", "a") as log:
                print(self.id(), plan, result["peak_memory_bytes"], result["process_peaks_bytes"], file=log)

    def test_dense(self):
        write_original(self.folder, "llama")
        self.measure(8)

    def test_mixed(self):
        write_original(self.folder, "qwen3_5_text")
        self.measure(4)

    def test_experts(self):
        checkpoint(self.folder, f=128)
        self.measure(4)

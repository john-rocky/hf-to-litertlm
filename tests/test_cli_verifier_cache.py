"""The CLI verifier keeps compiled CPU weights in memory (--cache memory) and leaves the GPU path uncached."""
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import litert_lm_cli_verifier as v  # noqa: E402


class CacheMode(unittest.TestCase):
    def run_main(self, backend):
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"] = cmd
            return types.SimpleNamespace(returncode=0, stdout="42\n", stderr="")

        with mock.patch.dict("os.environ", {"LITERT_LM_CLI": "/bin/true"}), \
                mock.patch.object(subprocess, "run", side_effect=fake_run):
            v.main(["m.litertlm", "What is 17+25?", "--max-tokens", "64", "--backend", backend])
        cmd = seen["cmd"]
        return cmd[cmd.index("--cache") + 1]

    def test_cpu_uses_memory_cache(self):
        self.assertEqual(self.run_main("cpu"), "memory")

    def test_gpu_stays_uncached(self):
        self.assertEqual(self.run_main("gpu"), "no")


if __name__ == "__main__":
    unittest.main()

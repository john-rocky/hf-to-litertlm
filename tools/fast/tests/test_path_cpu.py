"""`model --path cpu` says that the file can be the slow one on an x86 computer, and only where a file without --path runs with the other library."""
import unittest

from fast.check_conditions import _open
from fast.check_file import File
from fast.contract import newer_library
from test_original import Folder, run_model, write_original

SLOWER = "can write its replies much slower than one written without --path"


class PathCpu(Folder):
    def test_said_where_the_library_changes(self):
        seen = []
        for kind in ("qwen3", "flint", "granite", "lfm2", "qwen3_5_text", "qwen3_moe"):
            with self.subTest(kind=kind):
                write_original(self.folder, kind, **({"sliding_window": 513} if kind == "flint" else {}))
                logs, newer = [], []
                for name, more in (("plain", ()), ("cpu", ("--path", "cpu"))):
                    path = self.folder / f"{kind}-{name}.litertlm"
                    code, log = run_model(self.folder, path, "--bits", "8", "--context", "256", "--threads", "1", "--no-test", *more)
                    self.assertEqual(code, 0, log)
                    logs.append(log)
                    newer.append(newer_library(_open(File(path))))
                seen.append(tuple(newer))
                self.assertNotIn(SLOWER, logs[0])
                self.assertEqual(SLOWER in logs[1], newer == [True, False], newer)
        self.assertEqual(set(seen), {(True, False), (False, False)})  # both cases are here


if __name__ == "__main__":
    unittest.main()

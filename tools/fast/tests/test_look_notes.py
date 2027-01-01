"""`look` tells where a file comes from, even if it cannot rebuild the graph from the file alone."""
import importlib.util
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fast import origin
from fast.recurrent import NeedsOriginal
from test_file import Folder
from tiny_file import write_tiny_file

spec = importlib.util.spec_from_file_location("fast_command", Path(__file__).resolve().parents[1] / "fast.py")
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class Notes(Folder):
    def look(self, path, *words):
        why = NeedsOriginal("The state update needs the original checkpoint to rebuild the decoder.")
        with (patch.object(cli, "check_decoder", return_value=None), patch.object(cli, "plan_of", side_effect=why),
              patch.object(sys, "argv", ["fast.py", "look", str(path), *words]), redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err):
            code = cli.main()
        return code, out.getvalue(), err.getvalue()

    def test_notes(self):
        path = self.folder / "own.litertlm"
        write_tiny_file(path)
        code, out, err = self.look(path)
        self.assertNotEqual(code, 0)
        self.assertIn("original checkpoint", err)
        made = origin.notes("Maker/Model@abc", "model", "--bits", 4)
        with patch.object(cli, "notes", return_value=made):
            code, out, err = self.look(path)
            self.assertEqual((code, err), (0, ""))
            for part in ("made from Maker/Model@abc", "made with model --bits 4", "run the model command again"):
                self.assertIn(part, out)
            code, out, err = self.look(path, "--json")
            self.assertEqual((code, json.loads(out)["made_from"], json.loads(out)["changed"]), (0, "Maker/Model@abc", False))
            self.assertNotEqual(self.look(path, "--form", "attention.one_operator")[0], 0)


if __name__ == "__main__":
    unittest.main()

"""The tool as a package: the same versions as requirements.txt, all of its files, and commands that can be pasted."""
import io
import sys
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import installed  # noqa: E402


def lines(text):
    return [line.strip().replace("'", '"') for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


class InstalledTests(unittest.TestCase):
    def setUp(self):
        self.project = tomllib.loads((HERE / "pyproject.toml").read_text("utf-8"))

    def test_the_versions_are_those_of_the_requirements(self):
        package = [x.replace("'", '"') for x in self.project["project"]["dependencies"]]
        loose = next(x for x in package if x.startswith("tokenizers"))  # one environment with Transformers, which still asks for an older one
        self.assertEqual(loose, "tokenizers>=0.23.1,<1.1")
        self.assertEqual([x.replace(loose, "tokenizers==1.0.1") for x in package], lines((HERE / "requirements.txt").read_text("utf-8")))

    def test_every_file_that_the_package_takes_is_there(self):
        for name in self.project["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]:
            self.assertTrue((HERE / name).exists(), name)

    def test_a_printed_command_can_be_pasted(self):
        out = io.StringIO()
        stream = installed.Renamed(out)
        print("next      python fast.py file OLD NEW", "or uv run fast.py test OLD NEW", "usage: fast.py look FILE", "see fast/forms.json", sep="\n", file=stream, flush=True)
        print("uv run --with torch fast.py tune OLD NEW", end="", file=stream)
        self.assertEqual(out.getvalue().partition("uvx")[1:], ("uvx", f' --with torch --from "{installed.ADDRESS}" litertlm-fast tune OLD NEW'))
        self.assertEqual(out.getvalue().partition("uvx")[0], "next      litertlm-fast file OLD NEW\nor litertlm-fast test OLD NEW\nusage: litertlm-fast look FILE\nsee fast/forms.json\n")


if __name__ == "__main__":
    unittest.main()

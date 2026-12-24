"""The empty places of a prompt chunk: `look` says where the graphs know them by another token than the runtime writes there. A small random
model, no download; a few seconds.

    python -m unittest tests.test_empty_places        or        python tests/test_empty_places.py"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_conv_state import HIDDEN, TODAY, OlderStates  # noqa: E402
from test_inplace import write_sections  # noqa: E402

from fast.container import Container  # noqa: E402
from fast.inplace import plan_edits  # noqa: E402
from fast.pack import notes_about_model  # noqa: E402

BEGIN, END = 256, 257  # <s> and </s> in the small file


def named(old, new, ids=(), text=""):
    """The same file with a note for the empty places."""
    container, sections = Container(old), []
    for s in container.sections:
        data = container.data(s)
        if s.kind == "LlmMetadataProto":
            notes = notes_about_model(s.number, data)
            if text:
                notes.pad_token.token_str = text
            else:
                notes.pad_token.token_ids.ids.extend(ids)
            data = notes.SerializeToString(deterministic=True)
        sections.append((s.number, {k: v for k, v in s.items.items() if k != "sha256"}, data))
    write_sections(new, sections, container.system)
    return new


class EmptyPlaces(unittest.TestCase):
    def test_look(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {}
            for token in END, 0:
                files[token] = Path(folder) / f"{token}.litertlm"
                with mock.patch.object(tiny_file, "_Decoder", OlderStates), mock.patch.object(OlderStates, "other", TODAY | {"empty": token}):
                    tiny_file.write_tiny_file(files[token], hidden=HIDDEN, cache=512, prompts=(16, 4))
            for name, (file, words) in {
                "the graphs look for </s>, and nothing is named": (files[END], "by the token 257, and the file names none for it (pad_token), so the runtime writes the token 0 there"),
                "another number is named": (named(files[END], Path(folder) / "a.litertlm", [BEGIN]), "by the token 257, and the file names the token 256 for it"),
                "another word is named": (named(files[END], Path(folder) / "b.litertlm", text="<s>"), "by the token 257, and the file names the token 256 for it"),
                "the number": (named(files[END], Path(folder) / "c.litertlm", [END]), None),
                "the word": (named(files[END], Path(folder) / "d.litertlm", text="</s>"), None),
                "the graphs look for 0, and nothing is named": (files[0], None),
            }.items():
                with self.subTest(name):
                    said = [fact for fact in plan_edits(Container(file)).facts if "empty place" in fact]
                    self.assertEqual(len(said), bool(words))
                    if words:
                        self.assertIn(words, said[0])


if __name__ == "__main__":
    unittest.main()

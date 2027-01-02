"""made/made.json and made/older.json, the lists of published files that this tool can write again: every line is whole, MADE.md shows the same, a chat
template loses one piece without a change to the rest, and a file that is older than the tool is known by its weights."""
import contextlib
import errno
import importlib.util
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TOP = HERE.parent
sys.path[:0] = [str(TOP), str(HERE)]
from test_original import run_model, tensors, write_original  # noqa: E402
from tiny_file import write_tiny_file  # noqa: E402

from fast.container import Container  # noqa: E402
from fast.pack import notes_about_model  # noqa: E402

script = importlib.util.spec_from_file_location("make_again", TOP / "made/make_again.py")
make_again = importlib.util.module_from_spec(script)
script.loader.exec_module(make_again)


class MadeTest(unittest.TestCase):
    def test_every_line(self):
        rows = make_again.files_made()
        self.assertGreater(len(rows), 10)
        for row in rows:
            with self.subTest(row["file"]):
                self.assertNotIn(None, [*row, *row.values()])
                for name, form in {"file": r"[\w.-]+\.litertlm", "made_from": r"[\w.-]+\.litertlm", "bytes": r"\d{8,}", "sha256": "[0-9a-f]{64}", "made_from_sha256": "[0-9a-f]{64}",
                                   "page": r"[\w.-]+/[\w.-]+", "revision": "[0-9a-f]{40}", "version": "[0-9a-f]{12}", "prompt_graphs": r"(\d+(,\d+)*)?"}.items():
                    self.assertRegex(row[name], f"^{form}$", name)
                self.assertNotEqual(row["sha256"], row["made_from_sha256"])
                self.assertTrue(not row["also"] or row["also"].startswith(make_again.WITHOUT))
        rows += (older := make_again.older_files())
        self.assertGreater(len(older), 30)
        for row in older:
            with self.subTest(row["file"]):
                for name, form in {"file": r"[\w.-]+\.litertlm", "made_from": r"[\w.-]+\.litertlm", "bytes": r"\d{8,}", "sha256": "[0-9a-f]{64}", "made_from_sha256": "[0-9a-f]{64}",
                                   "page": r"[\w.-]+/[\w.-]+", "revision": "[0-9a-f]{40}"}.items():
                    self.assertRegex(row[name], f"^{form}$", name)
                self.assertNotEqual(row["file"], row["made_from"])
        self.assertEqual(len({row["sha256"] for row in rows}), len(rows))

    def test_the_page_shows_the_list(self):
        lines = (TOP / "MADE.md").read_text(encoding="utf-8").splitlines()
        for row in make_again.files_made():
            line = [line for line in lines if row["file"].removesuffix(".litertlm") + "]" in line]
            self.assertEqual(len(line), 1, row["file"])
            for said in (row["page"], f"`{row['sha256'][:8]}`", f"`{row['made_from'].removesuffix('.litertlm')}`", f"| {row['version'][:7]} |", *(row["words"] and [f"`{row['words']}`"])):
                self.assertIn(said, line[0])

        for row in make_again.older_files():
            self.assertEqual(len([line for line in lines if f"| [{row['file'].removesuffix('.litertlm')}](" in line and f"`{row['sha256'][:8]}`" in line]), 1, row["file"])

    def test_a_file_that_is_older_than_the_tool(self):
        """A row of older.json goes through the whole script: beside a file with the same weights, one of 4 bits, and one in which two layers changed places."""
        with tempfile.TemporaryDirectory() as folder:
            files = {name: Path(folder, f"{name}.litertlm") for name in ("plain", "published", "four", "swapped")}
            (original := Path(folder, "original")).mkdir()
            write_original(original, "llama")
            for name, *how in (("plain", "--bits", "8", "--context", "256"), ("published", "--bits", "8", "--context", "128"), ("four", "--bits", "4", "--context", "128")):
                self.assertEqual(run_model(original, files[name], *how, "--no-test")[0], 0)
            weights, (a, b) = tensors("llama"), (f"model.layers.{n}.self_attn.q_proj.weight" for n in (0, 1))
            weights[a], weights[b] = weights[b], weights[a]
            write_original(original, "llama", weights)
            self.assertEqual(run_model(original, files["swapped"], "--bits", "8", "--context", "128", "--no-test")[0], 0)
            row = {"written_by": "", "version": "", "prompt_graphs": "", "also": "", "words": "--form prompt:attention.two_products", "file": "again.litertlm", "made_from": "plain", "sha256": "", "made_from_sha256": ""}
            for published, gap, code, words in (("published", 0.1, 0, "their scores lie 0.10 a token apart in the mean, 0.10 in the text where they differ most\n"),
                                                ("published", 2.0, 1, "their scores lie 2.00 a token apart in the mean, 2.00 in the text"),
                                                ("four", 0, 1, "columns in 8 bits, not 64 in 4"), ("swapped", 0, 1, "other matrices")):
                fetched = lambda row, name, *_: files.get(name, files[published])
                with self.subTest(published), mock.patch.multiple(make_again, files_made=list, older_files=lambda: [row], fetched=fetched, apart=lambda *_, gap=gap: (gap, gap, 200)), \
                        contextlib.redirect_stdout(said := io.StringIO()):
                    with mock.patch.object(sys, "argv", ["make_again.py", "again", "--folder", str(Path(folder, f"{published}-{gap}"))]):
                        self.assertEqual(make_again.main(), code)
                    self.assertIn(words, said.getvalue())

    def test_the_request_for_32_bits_stays(self):
        """Without a word for it today's `file` stops at such a file. A tool from before does not know the word."""
        rows = {r["words"]: r for r in make_again.older_files()}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(make_again.subprocess, "run", return_value=mock.Mock(stdout="")) as run:
            for tool, words, kept in ((TOP, "", True), (TOP, "--form activations.fp16", False), (Path(folder), "", False)):
                with self.subTest(tool=tool, words=words):
                    make_again.write(tool, rows[words], "old", Path(folder, "new.litertlm"))
                    self.assertEqual("activations.fp32" in run.call_args.args[0], kept)

    def test_occupied_outputs(self):
        row = make_again.files_made()[0]
        for suffix in (".litertlm", ".unchecked.litertlm"):
            with self.subTest(suffix), tempfile.TemporaryDirectory() as folder, mock.patch.object(make_again.subprocess, "run") as run:
                new = Path(folder, row["file"])
                existing = new.with_suffix(suffix)
                existing.write_bytes(b"earlier run")
                with self.assertRaisesRegex(make_again.Missing, "--folder"):
                    make_again.write(TOP, row, None, new)
                run.assert_not_called()
                self.assertEqual(existing.read_bytes(), b"earlier run")

    def test_tool_extraction(self):
        import tarfile

        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as archive:
            for name in ("fast.py", "fast/__init__.py"):
                archive.addfile(tarfile.TarInfo("tools/fast/" + name))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(make_again.subprocess, "run") as run:
            root = Path(folder)
            partial = root / "tool-old/tools/fast"
            partial.mkdir(parents=True)
            (partial / "fast.py").write_bytes(b"mine")
            with self.assertRaises(make_again.Missing):
                make_again.tool_at("old", root)
            self.assertEqual((partial / "fast.py").read_bytes(), b"mine")
            run.assert_not_called()
            run.side_effect = [mock.Mock(stdout=""), mock.Mock(returncode=0, stdout=data.getvalue())]
            tool = make_again.tool_at("new", root)
            self.assertTrue((tool / "fast/__init__.py").is_file())
            self.assertEqual(make_again.tool_at("new", root), tool)
            self.assertEqual(run.call_count, 2)

            def interrupted(archive, place, *, filter):
                self.assertEqual(filter, "data")
                archive.extract("tools/fast/fast.py", place, filter=filter)
                raise OSError("disk full")

            run.side_effect = [mock.Mock(stdout=""), mock.Mock(returncode=0, stdout=data.getvalue())]
            with mock.patch.object(tarfile.TarFile, "extractall", interrupted), self.assertRaises(OSError):
                make_again.tool_at("interrupted", root)
            with self.assertRaises(make_again.Missing):
                make_again.tool_at("interrupted", root)

    def test_published_name(self):
        row = dict(words="", prompt_graphs="", also="")
        for suffix in (".litertlm", ".unchecked.litertlm"):
            with self.subTest(suffix), tempfile.TemporaryDirectory(prefix="two words ") as folder:
                old, new = Path(folder, "old.litertlm"), Path(folder, "new.litertlm")
                result = new.with_suffix(suffix)

                def write(command, **kwargs):
                    made = command[command.index("file") + 2].with_suffix(suffix)
                    self.assertNotEqual(made.parent, new.parent)
                    made.write_bytes(b"finished")
                    if race:
                        result.write_bytes(b"earlier run")
                    return mock.Mock(stdout=make_again.test_command(old, made, gpu=suffix != ".litertlm") + "\n")

                with mock.patch.object(make_again.subprocess, "run", write), contextlib.redirect_stdout(said := io.StringIO()), \
                        mock.patch.object(make_again.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "no links")):
                    race = False
                    self.assertEqual(make_again.write(TOP, row, old, new), result)
                    self.assertEqual(result.read_bytes(), b"finished")
                    self.assertEqual(said.getvalue().strip(), make_again.test_command(old, result, gpu=result != new))
                    result.unlink()
                    race = True
                    with self.assertRaises(make_again.Missing):
                        make_again.write(TOP, row, old, new)
                    self.assertEqual(result.read_bytes(), b"earlier run")

    def test_download_names(self):
        row = make_again.files_made()[0]
        wanted = make_again.hashlib.sha256(b"right").hexdigest()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(make_again.urllib.request, "urlopen") as fetch:
            root = Path(folder)
            path = root / f"{wanted[:8]}-model"
            path.write_bytes(b"wrong")
            with self.assertRaisesRegex(make_again.Missing, "--folder"):
                make_again.fetched(row, "model", wanted, root)
            self.assertEqual(path.read_bytes(), b"wrong")
            path.write_bytes(b"right")
            self.assertEqual(make_again.fetched(row, "model", wanted, root), path)
            fetch.assert_not_called()

            def appeared(*args, **kwargs):
                (root / f"{wanted[:8]}-other").write_bytes(b"mine")
                return io.BytesIO(b"right")

            fetch.side_effect = appeared
            with self.assertRaisesRegex(make_again.Missing, "--folder"):
                make_again.fetched(row, "other", wanted, root)
            self.assertEqual((root / f"{wanted[:8]}-other").read_bytes(), b"mine")

    def test_how_far_apart_two_files_read(self):
        def read(path, pieces, cpu, threads):
            self.assertEqual(([p["id"] for p in pieces], cpu), (["English", "Chinese", "Python", "long"], True))
            self.assertTrue(all(len(p["given"]) > 40 and len(p["rest"]) > 40 for p in pieces), pieces)
            self.assertEqual(len(pieces[-1]["given"]), 4000)
            return {"pieces": [{"front": [9, "a"], "rest": [2, path], "scores": [-1.0, {"new": -2.0, "old": -2.5}[path]]} for _ in pieces]}

        with mock.patch.object(make_again.reading, "read", read):
            with self.assertRaisesRegex(make_again.Unusable, "other tokens"):
                make_again.apart("old", "new")
        alike = lambda *args, **more: {"pieces": [p | {"rest": [2, "b"]} for p in read(*args, **more)["pieces"]]}
        with mock.patch.object(make_again.reading, "read", alike):
            self.assertEqual(make_again.apart("old", "new"), (0.25, 0.25, 8))
        far = lambda path, pieces, **more: {"pieces": [{"front": 1, "rest": 1, "scores": [0.0, -float(p["id"] == "long" and path == "new")]} for p in pieces]}
        with mock.patch.object(make_again.reading, "read", far):
            self.assertEqual(make_again.apart("old", "new"), (0.125, 0.5, 8))

    def test_the_exit_code_says_what_happened(self):
        row = {"written_by": "", "version": "", "prompt_graphs": "", "also": "", "words": "", "page": "a/b", "revision": "0", "bytes": "1",
               "file": "again.litertlm", "made_from": "plain.litertlm", "sha256": "0" * 64, "made_from_sha256": "1" * 64}
        broken = mock.Mock(side_effect=make_again.http.client.IncompleteRead(b""))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(sys, "argv", ["make_again.py", "again", "--folder", folder, "--tool", folder]):
            made = Path(folder, "made.litertlm")
            made.write_bytes(b"other bytes")
            ran = mock.patch.multiple(make_again, files_made=lambda: [row | {"version": "0"}], older_files=list, write=lambda *_: made, fetched=lambda *_: made)
            silent = mock.patch.object(make_again, "parts", side_effect=OSError("no page"))
            older = mock.patch.multiple(make_again, files_made=list, older_files=lambda: [row])
            damaged = mock.patch.multiple(make_again, write=lambda *_: made, fetched=lambda *_: made, same_weights=mock.Mock(side_effect=ValueError("cut")))
            asked = mock.patch.object(make_again.urllib.request, "urlopen", broken)
            for patches, code, words in (((ran, silent), 1, "other bytes .*stays open: no page"), ((older, damaged), 3, "can not be compared: ValueError"),
                                         ((older, asked), 2, "did not come: IncompleteRead")):
                said = io.StringIO()
                with self.subTest(words), contextlib.redirect_stdout(said), contextlib.redirect_stderr(said), contextlib.ExitStack() as stack:
                    for patch in patches:
                        stack.enter_context(patch)
                    self.assertEqual(make_again.main(), code)
                    self.assertRegex(said.getvalue(), re.compile(words, re.S))

    def test_its_packages_are_those_of_the_tool(self):
        """`uv run` reads them at the head of a script. Where fast.py names packages there too, they are the same."""
        block = lambda path: re.search(r"^# /// script\n.*?^# ///\n", path.read_text(encoding="utf-8"), re.S | re.M)
        mine, tool = block(TOP / "made/make_again.py"), block(TOP / "fast.py")
        self.assertEqual(mine[0], tool[0] if tool else mine[0])

    def test_a_piece_of_the_template_goes(self):
        with tempfile.TemporaryDirectory() as folder:
            write_tiny_file(path := Path(folder, "tiny.litertlm"))
            before = Container(path)
            text = {s.kind: before.data(s) for s in before.sections}
            template = notes_about_model("LlmMetadataProto", text["LlmMetadataProto"]).jinja_prompt_template
            piece = re.search(r"\w{4,}", template)[0]
            make_again.take_out(piece, path)
            after = Container(path)
            after.check_hashes()
            self.assertEqual(notes_about_model("LlmMetadataProto", after.data(next(s for s in after.sections if s.kind == "LlmMetadataProto"))).jinja_prompt_template, template.replace(piece, "", 1))
            self.assertEqual([(s.kind, s.begin) for s in before.sections], [(s.kind, s.begin) for s in after.sections])


if __name__ == "__main__":
    unittest.main()

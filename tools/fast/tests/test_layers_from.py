"""A second model file must have the bytes of a fresh rounding."""
import hashlib
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_expert_weights import checkpoint
from tests.test_file import fast
from tests.test_nemotron_experts import make
from tests.test_original import Folder, TEMPLATE, run_model, tensors, write_original

from fast import by_inputs, check_written, layers_from, model, model_rounding, origin, progress, text_inputs
from fast.check_stopped import NotFinished
from fast.errors import Refused, Unusable
from fast.container import Container
from fast.read_lm import read

TEXT = "--bits", 4, "--rounding", "text"
SPREAD = *TEXT, "--spread", "--scales", "row"
DENSE = "--form", "experts.with_dense"
GATE = "--form", "router.with_gate"


def small(folder, kind="llama", tied=False, weights=None):
    weights = {k: w for k, w in (weights or tensors(kind)).items() if not k.startswith("model.layers.") or k.startswith("model.layers.0.")}
    if tied:
        del weights["lm_head.weight"]
    write_original(folder, kind, weights, num_hidden_layers=1, tie_word_embeddings=tied)


class Layers(Folder):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.object(origin, "tool", return_value=origin.tool()))

    def setUp(self):
        super().setUp()
        self.enterContext(patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4))
        # Keep the graph proof and the writer. Stand in for the two runtime subprocesses.
        self.enterContext(patch.object(model, "check_template", return_value=("checked", True, None)))
        self.enterContext(patch.object(model, "LENGTHS", (16,)))
        self.enterContext(patch.object(by_inputs, "ROWS", 64))
        self.enterContext(patch.object(text_inputs, "read_talks", return_value=[["a question", "an answer"]] * 8))

        def tokens(folder, config, template, talks):
            return [[ord(ch) % 128 for ch in talk] for talk in talks]

        for module in (model_rounding, layers_from):
            self.enterContext(patch.object(module, "tokens_of", tokens))
        self.old = self.folder / "old.litertlm"
        self.new = self.folder / "new.litertlm"
        self.alone = self.folder / "alone.litertlm"
        self.report = self.folder / "report.json"

    def write(self, path, *args):
        code, said = run_model(self.folder, path, "--threads", 1, "--context", 128, *args)
        self.assertEqual(code, 0, said)
        return said

    def same(self, *args, head=False):
        self.write(self.alone, *args)
        with patch.object(text_inputs, "Sum", wraps=text_inputs.Sum) as sums:
            said = self.write(self.new, *args, "--layers-from", self.old, "--json", self.report)
        self.assertEqual(sums.call_count, int(head), said)
        self.assertTrue(self.new.read_bytes() == self.alone.read_bytes(), said)
        self.assertIn("Compared up to 16 rows of each matrix", said)
        self.assertNotIn("--layers-from", Container(self.new).system["made_with"])
        result = json.loads(self.report.read_text())
        self.assertEqual(result["layers_from"], dict(path=str(self.old), sha256=hashlib.sha256(self.old.read_bytes()).hexdigest(), compared=False))
        self.assertTrue(result["same_weights"]["same"])
        self.assertEqual(result["rounded_by"], "a text" if "text" in args else "the numbers alone")
        for path in (self.alone, self.new, self.report):
            path.unlink()

    def test_steps(self):
        small(self.folder)
        seen = {}

        def watch(module, name):
            method = getattr(module, name)

            def watched(*args, **kwargs):
                seen.setdefault(name, progress._step.name)
                return method(*args, **kwargs)

            self.enterContext(patch.object(module, name, watched))

        watch(model.read_hf, "read_model")
        watch(model_rounding.Rounded, "scales")
        watch(model.pack, "write_file")
        watch(model.pack, "digest_of")
        watch(check_written, "compare")
        with patch.object(progress, "step", wraps=progress.step) as steps:
            self.write(self.new, "--bits", 8)
        self.assertEqual(list(seen.items()), [
            ("read_model", "reading the checkpoint"),
            ("scales", "finding the scales of the weights"),
            ("write_file", "writing the new file"),
            ("digest_of", "hashing the new file"),
            ("compare", "reading the numbers again from the new file"),
        ])
        names = [call.args[0] for call in steps.call_args_list]
        self.assertLess(names.index("comparing the new graph with a plain decoder"), names.index("writing the new file"))

    def test_llama(self):
        small(self.folder)
        words = *TEXT, "--scales", "fit", "--output-bits", 4, "--table", 8
        self.write(self.old, *words)
        self.same(*words, "--context", 256)
        self.same(*words, "--table", 4)
        self.same(*words, "--output-bits", 8)
        self.same(*words, "--output-scales", "row", head=True)
        template = self.folder / "another.jinja"
        template.write_text("{# another template #}" + TEMPLATE)
        self.same(*words, "--template", template)
        template.write_text("changed " + TEMPLATE)
        with self.assertRaisesRegex(Refused, "--template"):
            self.write(self.new, *words, "--template", template, "--layers-from", self.old)

    def test_start_token(self):
        small(self.folder)
        (self.folder / "tokenizer_config.json").write_text('{"bos_token":"<unk>"}')
        template = self.folder / "another.jinja"
        body = "{% for x in messages %}{{x.role}}:{{x.content}}{% endfor %}"
        template.write_text("{{bos_token}}" + body)
        self.write(self.old, *TEXT, "--template", template)
        template.write_text(body)
        with self.assertRaisesRegex(Refused, "start token"):
            self.write(self.new, *TEXT, "--template", template, "--layers-from", self.old)
        template.write_text("{# same tokens #}{{bos_token}}" + body)
        self.same(*TEXT, "--template", template)

    def test_one_block_and_one_row(self):
        small(self.folder)
        for before, after in (("64", "row"), ("row", "64")):
            with self.subTest(before=before):
                self.write(self.old, *TEXT, "--output-scales", before)
                self.same(*TEXT, "--output-scales", after, head=True)
                self.old.unlink()

    def test_calibration_tokenizer(self):
        small(self.folder)
        path = self.folder / "tokenizer.json"
        doc = json.loads(path.read_text())
        self.write(self.old, *TEXT)
        reuse = "--layers-from", self.old
        others = {"normalizer": {"type": "NFC"}, "pre_tokenizer": {"type": "WhitespaceSplit"}, "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}}
        for field in ("model", "added_tokens", *others):
            changed = json.loads(json.dumps(doc))
            if field == "model":
                vocab = changed[field]["vocab"]
                a, b = list(vocab)[-2:]
                vocab[a], vocab[b] = vocab[b], vocab[a]
            elif field == "added_tokens":
                changed[field].reverse()
            else:
                changed[field] = others[field]
            path.write_text(json.dumps(changed))
            with self.subTest(field=field), self.assertRaisesRegex(Refused, field + ".*--layers-from"):
                self.write(self.new, *TEXT, *reuse)
            self.assertFalse(self.new.exists())
        path.write_text(json.dumps(doc | {"decoder": {"type": "Fuse"}}, indent=2, sort_keys=True))
        self.write(self.new, *TEXT, *reuse)
        self.write(self.alone, "--bits", 8)
        path.write_text(json.dumps(doc | {"normalizer": {"type": "NFC"}}))
        said = self.write(self.folder / "plain.litertlm", "--bits", 8, "--layers-from", self.alone)
        self.assertIn("16 rows of each matrix", said)
        self.assertIn("The layers of --layers-from were copied and not compared with the original", said)

    def test_form_of_another_version(self):
        """Another version can store another form of the template. The rounding read the author's template all the same."""
        small(self.folder)
        self.write(self.old, *TEXT)
        self.write(self.alone, *TEXT)
        read_metadata = layers_from.metadata.LlmMetadata.FromString

        def older(data):
            meta = read_metadata(data)
            meta.jinja_prompt_template = "older " + meta.jinja_prompt_template
            return meta

        self.enterContext(patch.object(layers_from, "metadata", SimpleNamespace(LlmMetadata=SimpleNamespace(FromString=older))))
        reuse = "--layers-from", self.old
        with self.assertRaisesRegex(Refused, "stored in the file for --layers-from"):
            self.write(self.new, *TEXT, *reuse)  # the template of a folder can have changed since
        with patch.object(layers_from, "check_origin", return_value=False):
            self.write(self.new, *TEXT, *reuse)  # the one of a named revision can not
        self.assertEqual(self.new.read_bytes(), self.alone.read_bytes())

    def test_small_scales_taken_unchanged(self):
        from fast import quantize

        weights = tensors("llama")
        weights["model.layers.0.self_attn.q_proj.weight"][1:4] *= 1e-4
        weights["model.layers.0.mlp.gate_proj.weight"][3:7] *= 1e-4
        small(self.folder, weights=weights)
        with patch.object(quantize, "LEAST_BLOCK_SCALE", 1e-10):
            self.write(self.old, "--bits", 8)
        text = self.write(self.new, "--bits", 8, "--layers-from", self.old, "--json", self.report)
        self.assertIn("look at   7 rows in --layers-from have a scale below 2^-14, the smallest that a GPU keeps with full precision "
                      "(0.q is the first). A new rounding without --layers-from raises them.", text)
        self.assertEqual(json.loads(self.report.read_text())["layers_from"]["rows_below_minimum"], 7)
        for name in ("0.q", "0.gate"):
            a, b = (read(path).matrices[name] for path in (self.old, self.new))
            self.assertEqual(a.scales(0, a.shape[0]), b.scales(0, b.shape[0]))

    def test_raised_scales(self):
        for i, words in enumerate((("--bits", 8), ("--bits", 4), (*TEXT, "--scales", "row"))):
            with self.subTest(words=words):
                weights = tensors("llama")
                weights["model.embed_tokens.weight"][1:4] *= 1e-4
                weights["model.layers.0.self_attn.q_proj.weight"][3:7] *= 1e-4
                weights["model.layers.0.self_attn.q_proj.weight"][8] = 0
                small(self.folder, weights=weights)
                report = self.folder / f"{i}.json"
                text = self.write(self.folder / f"{i}.litertlm", *words, "--json", report)
                self.assertIn("look at   The scales of 7 rows with very small weights were raised to 2^-14, "
                              "the smallest that a GPU keeps with full precision (embed is the first).", text)
                self.assertEqual(json.loads(report.read_text())["rows_raised"], 7)
        small(self.folder)
        self.assertNotIn("were raised to 2^-14", self.write(self.new, "--bits", 8))

    def test_checkpoint_digest(self):
        weights = tensors("llama")
        row = weights["model.embed_tokens.weight"][1]
        row[:] = .4995 * 2**-10
        row[8] = 127 * 2**-10
        small(self.folder, weights=weights)
        self.write(self.old, "--bits", 8)
        notes = Container(self.old).system
        files = [self.folder / n for n in ("config.json", "model.safetensors")]
        lines = "".join(f"{p.name} {p.stat().st_size} {hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in files)
        self.assertEqual(notes["checkpoint_sha256"], hashlib.sha256(lines.encode()).hexdigest())
        with self.assertRaisesRegex(Refused, "no checkpoint digest"):
            layers_from.check_origin({k: v for k, v in notes.items() if k != "checkpoint_sha256"}, notes)
        row[:] = .5005 * 2**-10
        row[8] = 127 * 2**-10
        small(self.folder, weights=weights)
        with patch.object(model, "write_and_test", side_effect=AssertionError), self.assertRaisesRegex(Refused, "checkpoint differs"):
            self.write(self.new, "--bits", 8, "--layers-from", self.old)
        self.assertFalse(self.new.exists())

    def test_folder_changes_while_writing(self):
        import os

        small(self.folder)
        test = model.test
        for index, name in enumerate(("config.json", "model.safetensors", "model.safetensors.index.json")):
            new = self.folder / f"changed{index}.litertlm"

            def change(a, path, matrices, chat, original, report, *args, **more):
                if index == 1 and "first_round" not in report:
                    report["test"] = {"checks": [{"name": "limits", "passed": False, "faults": [{"part": "prompt"}]}]}
                    return False
                result = test(a, path, matrices, chat, original, report, *args, **more)
                file = self.folder / name
                if index == 1:
                    time = file.stat().st_mtime_ns + 1000000000
                    os.utime(file, ns=(time, time))
                else:
                    with file.open("a") as out:
                        out.write(" ")
                return result

            with self.subTest(name=name), patch.object(model, "test", change), patch.object(model, "checkpoint_digest", wraps=model.checkpoint_digest) as hashed:
                with self.assertRaisesRegex(Unusable, "checkpoint changed"):
                    self.write(new, "--bits", 4)
                hashed.assert_called_once()
                self.assertFalse(new.exists())
                self.assertTrue((self.folder / f"changed{index}.unchecked.litertlm").is_file())

    def test_changed_after_writing(self):
        small(self.folder)
        for module, name in ((model, "check_checkpoint"), (model.pack, "digest_of")):
            path = self.folder / f"{name}.litertlm"
            report = path.with_suffix(".json")
            with self.subTest(name=name), patch.object(module, name, side_effect=NotFinished(name)), self.assertRaises(NotFinished):
                self.write(path, "--bits", 4, "--json", report)
            self.assertTrue(path.with_suffix(".unchecked.litertlm").exists())
            self.assertTrue(json.loads(report.read_text())["changed"])

    def test_changed_between_rounds(self):
        small(self.folder)
        write = model.pack.write_file

        def once(*args, **kwargs):
            if written.call_count > 1:
                raise BrokenPipeError
            return write(*args, **kwargs)

        line = {"name": "limits", "passed": False, "faults": [{"part": "prompt"}]}
        with patch.object(model, "low_scores", return_value=line), patch.object(model, "test", return_value=False), patch.object(model.pack, "write_file", side_effect=once) as written:
            with self.assertRaises(BrokenPipeError):
                self.write(self.old, "--bits", 4, "--json", self.report)
        self.assertFalse(list(self.folder.glob("*.litertlm")))
        self.assertFalse(json.loads(self.report.read_text())["changed"])

    def test_not_finite_without_tests(self):
        weights = tensors("llama")
        name = "model.layers.0.self_attn.k_proj.weight"
        weights[name].view("u4")[0, 31] = 0x7fffe000
        small(self.folder, weights=weights)
        for words in (("--bits", 4), TEXT):
            with self.subTest(words=words), self.assertRaisesRegex(Unusable, name):
                self.write(self.new, *words, "--no-test")
            self.assertFalse(self.new.exists())

    def test_default_and_narrow_blocks(self):
        small(self.folder)
        self.write(self.old, "--bits", 4)
        self.write(self.new, "--bits", 4, "--scales", 32)
        self.assertEqual(self.old.read_bytes(), self.new.read_bytes())
        for width in (100, 101):
            weights = tensors("llama")
            for name, w in weights.items():
                if ".mlp." in name:
                    weights[name] = w.take([i % 96 for i in range(width)], axis=int("down" in name))
            write_original(self.folder, "llama", weights, intermediate_size=width)
            if width % 2:
                with self.assertRaisesRegex(Refused, "even width"):
                    self.write(self.alone, *TEXT, "--scales", 32)
                continue
            for scales in (32, 64):
                path = self.folder / f"{scales}.litertlm"
                self.write(path, *TEXT, "--scales", scales)
                self.assertEqual(read(path).matrices["0.down"].block, 0)

    def test_zero_key_projection(self):
        from fast.check_file import File
        from fast.check_model import AgainstTheOriginal

        weights = tensors("llama")
        weights["model.layers.0.self_attn.k_proj.weight"].fill(0)
        write_original(self.folder, "llama", weights)
        self.write(self.old, "--bits", 4)
        logits, control = AgainstTheOriginal(File(self.old), model.read_hf.read_model(self.folder, 128), 1).run()
        self.assertTrue(logits.passed, logits)
        self.assertTrue(control.passed, control)

    def test_interior_rows(self):
        small(self.folder)
        self.write(self.old, "--bits", 8)
        weights = tensors("llama")
        weights["model.layers.0.mlp.down_proj.weight"][1:32] *= -1
        small(self.folder, weights=weights)
        with self.assertRaisesRegex(Refused, "checkpoint differs.*--layers-from"):
            self.write(self.new, "--bits", 8, "--layers-from", self.old, "--no-test")

    def test_shared(self):
        small(self.folder, "qwen3", tied=True)
        self.write(self.old, *SPREAD, "--output-bits", 8)
        self.same(*SPREAD, "--output-bits", 4, head=True)
        self.same(*SPREAD, "--output-bits", 8, "--path", "cpu")

    def test_linear(self):
        write_original(self.folder, "qwen3_5_text")
        self.write(self.old, *SPREAD, "--output-bits", 8)
        self.same(*SPREAD, "--output-bits", 4, head=True)

    def test_twice(self):
        small(self.folder, "nanbeige")
        self.write(self.old, *SPREAD)
        self.same(*SPREAD, "--form", "attention.rows")

    def test_convolution(self):
        write_original(self.folder, "lfm2")
        self.write(self.old, "--bits", 8)
        self.same("--bits", 8, "--context", 256)

    def test_mamba_experts(self):
        make(self.folder, "ME*")
        words = *TEXT, "--scales", 32, "--output-bits", 8
        self.write(self.old, *words)
        self.same(*words, "--output-bits", 4, head=True)
        self.same(*words, *DENSE)

    def test_gated_experts(self):
        checkpoint(self.folder, f=32, s=64)
        words = "--bits", 4
        self.write(self.old, *words)
        self.same(*words, *DENSE)
        self.same(*words, *GATE)
        self.old.unlink()
        self.write(self.old, *words, *GATE)
        for forms in ((), GATE, (*GATE, *DENSE)):
            with self.subTest(forms=forms):
                self.same(*words, *forms)

    def test_move_out(self):
        make(self.folder, "ME*")
        words = "--bits", 4, "--scales", 32
        self.write(self.old, *words, *DENSE)
        self.same(*words)
        self.same(*words, *DENSE, "--context", 256)

    def test_block_changes(self):
        make(self.folder, "ME*")
        words = *TEXT, "--scales", "fit"
        self.write(self.old, *words)
        with self.assertRaisesRegex(Refused, r"1\.up"):
            self.write(self.new, *words, *DENSE, "--layers-from", self.old)

    def test_wrong_model_and_damaged_codes(self):
        small(self.folder)
        self.write(self.old, *TEXT)
        with self.assertRaisesRegex(Unusable, "already"):
            self.write(self.old, *TEXT, "--layers-from", self.old)
        weights = tensors("llama")
        weights["model.layers.0.self_attn.q_proj.weight"] *= -1
        small(self.folder, weights=weights)
        with self.assertRaisesRegex(Refused, "checkpoint differs.*--layers-from"):
            self.write(self.new, *TEXT, "--layers-from", self.old)
        at = read(self.old).matrices["0.q"].at
        with self.old.open("r+b") as f:
            f.seek(at)
            changed = f.read(1)[0] ^ 1
            f.seek(at)
            f.write(bytes([changed]))
        with self.assertRaisesRegex(Unusable, "section .*sha256"):
            self.write(self.new, *TEXT, "--layers-from", self.old)
        self.assertFalse(self.new.exists())

    def test_notes(self):
        small(self.folder)
        one = self.folder / "one.json"
        two = self.folder / "two.json"
        one.write_text(json.dumps([["first", "answer"]] * 8))
        two.write_text(json.dumps([["second", "answer"]] * 8))
        self.write(self.old, *TEXT, "--text", one)
        same = "--layers-from", self.old
        with self.assertRaisesRegex(Refused, "--text"):
            self.write(self.new, *TEXT, *same, "--text", two)
        notes = Container(self.old).system
        for key in ("--bits", "--rounding", "--spread", "--scales", "--loops", "--text"):
            words = notes["made_with"]
            if key == "--spread":
                words += " --spread"
            elif key == "--loops":
                words = re.sub(r"\(on [^)]+\)|--loops \w+", "--loops other", words)
            else:
                words = words.replace(key, "--omitted")
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                layers_from.check_origin(notes | dict(made_with=words), notes)
        for key in ("made_from", "made_by", "made_with"):
            with self.assertRaisesRegex(Refused, key):
                layers_from.check_origin(notes | {key: None}, notes)
        with self.assertRaisesRegex(Refused, "revision"):
            layers_from.check_origin(notes | dict(made_from="org/name@1"), notes | dict(made_from="org/name@2"))

    def test_text_that_came_with_another_version(self):
        """A file of an earlier version says nothing about its text. It was the first one."""
        made = "model --bits 4 --rounding text --scales fit --loops avx"
        notes = dict(made_by="hf-to-litertlm/tools/fast 0.1.0, sha256 0123456789ab", made_from="owner/model@1")
        text = lambda digest: notes | dict(made_with=f"{made} (sample text, sha256 {digest}) --context 4096")
        first, silent = text(layers_from.FIRST_TEXT), notes | dict(made_with=made)
        layers_from.check_origin(silent, first)
        layers_from.check_origin(first, silent)
        for old in (silent, first, notes | dict(made_with=f"{made} --text FILE (sha256 {'5' * 64})")):
            with self.assertRaisesRegex(Refused, "--text differs .* The sample text can change") as failure:
                layers_from.check_origin(old, text("0123456789ab"))
            self.assertIn("Make the file anew without --layers-from, or use the version of the tool that wrote it.", str(failure.exception))
        with self.assertRaisesRegex(Refused, "`file` has changed the file for --layers-from since `model` wrote it. Give the file as `model` wrote it."):
            layers_from.check_origin(first | dict(graph_made_with=made, made_with="file --form text.original"), first)
        plain = made.replace("rounding text", "rounding plain")
        self.assertNotIn("--text", layers_from.choices(plain))
        with self.assertRaisesRegex(Refused, "does not name its sample text"):
            layers_from.check_origin(notes | dict(made_with=f"{made} (sample text, sha256 dead)"), first)

    def test_stop(self):
        small(self.folder)
        self.write(self.old, "--bits", 4)
        before = set(self.folder.iterdir())
        read_range = layers_from.Ranges.read

        def stop(source, at, size):
            if list(self.folder.glob("*.part")):
                raise KeyboardInterrupt
            return read_range(source, at, size)

        with patch.object(layers_from.Ranges, "read", stop), self.assertRaises(KeyboardInterrupt):
            self.write(self.new, "--bits", 4, "--layers-from", self.old)
        self.assertEqual(set(self.folder.iterdir()), before)

    def test_file_command(self):
        small(self.folder)
        self.write(self.old, "--bits", 8)
        code, said = fast("file", self.old, self.alone, "--form", "attention.two_products", "--no-test")
        self.assertEqual(code, 0, said)
        with self.assertRaisesRegex(Refused, "model command"):
            self.write(self.new, "--bits", 8, "--layers-from", self.alone)

    def test_version_and_shape(self):
        small(self.folder)
        with patch("fast.origin.tool", return_value={"version": "0.0.5", "sha256": "a" * 64}):
            self.write(self.old, "--bits", 4)
        said = self.write(self.new, "--bits", 4, "--layers-from", self.old)
        self.assertIn("Another version", said)
        self.new.unlink()
        for key, value in (("bits", 8), ("block", 64), ("shape", (32, 64))):
            old = read(self.old)
            setattr(old.matrices["0.q"], key, value)
            with self.subTest(key=key), patch.object(layers_from, "read", return_value=old), self.assertRaisesRegex(Refused, r"0\.q"):
                self.write(self.new, "--bits", 4, "--layers-from", self.old)

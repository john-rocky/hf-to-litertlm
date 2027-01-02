"""Renew chat settings on small files."""
import hashlib
import json
import runpy
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from fast import line_ends, metadata, pack, text_original
from fast.check_file import Line
from fast.check_template import small_config, tokens_of
from fast.container import Container, KIND
from fast.errors import Refused
from tests.draft_fixture import TOOL, DraftCase, command, draft, drafter_at, model, original_at
from tests.test_original import TEMPLATE, VOCAB
from tests.test_tool_calls import FUNCTION, JSON, template
from tests.tiny_file import VOCABULARY, _tokenizer, write_tiny_file

FORM = "--form", "text.original"
META, TOKENS = "LlmMetadataProto", "HF_Tokenizer_Zlib"
MAIN = runpy.run_path(str(TOOL))["main"]


def run(*words):
    out, err = StringIO(), StringIO()
    with (patch.object(sys, "argv", [str(TOOL), *map(str, words)]), patch("fast.interrupted.listen"),
          redirect_stdout(out), redirect_stderr(err)):
        code = MAIN()
    return SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err.getvalue())


def section(box, kind):
    return bytes(box.data(next(s for s in box.sections if s.kind == kind)))


def about(box):
    return metadata.LlmMetadata.FromString(section(box, META))


def copy(old, path, *, meta=None, system=None, tokenizer=KIND.HF_Tokenizer_Zlib, corrupt=None):
    """The copy error changes a byte and gives the new section its own correct hash."""
    box = Container(old)
    parts = []
    for s in box.sections:
        data = bytes(box.data(s))
        if meta and s.kind == META:
            data = meta.SerializeToString(deterministic=True)
        if s.kind == corrupt:
            data = data[:-1] + bytes([data[-1] ^ 1])
        parts.append((tokenizer if s.kind == TOKENS else s.number, s.items, lambda data=data: [data]))
    pack.write_sections(path, parts, box.system | (system or {}), box.version)
    return path


def update(folder, name, change):
    path = folder / name
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


class Renew(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = original_at(cls.folder, "language")
        cls.old = cls.folder / "old.litertlm"
        cls.fresh = cls.folder / "model.litertlm"
        cls.source = cls.folder / "small"
        (folder / "chat_template.jinja").write_text("{% for m in messages %}{{ m.role + m.content + '<|end|>' }}{% endfor %}")

        def line(doc):
            words = doc["model"]["vocab"]
            words["<0x0A>"] = words.pop("word124")

        update(folder, "tokenizer.json", line)
        for path in (cls.old, cls.fresh):
            if path == cls.fresh:
                (folder / "chat_template.jinja").write_text(template(JSON))
                (folder / "generation_config.json").write_text(json.dumps(dict(do_sample=True, temperature=0.6, top_p=0.9, eos_token_id=[2, 4])))
                update(folder, "tokenizer.json", lambda doc: doc.update(decoder={"type": "ByteFallback"}))
            done = model(cls.folder, folder, path, "--bits", 8)
            if done.returncode:
                raise RuntimeError(done.stdout + done.stderr)
        shutil.copytree(folder, cls.source, ignore=shutil.ignore_patterns("*.safetensors"))
        cls.before = cls.old.read_bytes()

    def setUp(self):
        super().setUp()
        self.new = self.work / "new.litertlm"
        self.report = self.work / "report.json"
        self.small = shutil.copytree(self.source, self.work / "source")
        self.options = (*FORM, "--original", self.small)

    def tearDown(self):
        self.assertEqual(self.old.read_bytes(), self.before)

    def write_text(self, old, *options):
        done = run("file", old, self.new, *self.options, "--no-gpu", "--threads", 1, "--json", self.report, *options)
        self.ended(done, 0)
        return done.stdout, json.loads(self.report.read_text())

    def check_sections(self, old, expected):
        before, after = Container(old), Container(self.new)
        self.assertEqual(after.version, before.version)
        self.assertEqual(after.check_hashes(), len(after.sections))
        for a, b in zip(before.sections, after.sections, strict=True):
            self.assertEqual((a.number, a.model_type), (b.number, b.model_type))
            if a.kind in (META, TOKENS):
                self.assertEqual(after.data(b), section(expected, a.kind))
            else:
                self.assertEqual(a.items, b.items)
                self.assertEqual(before.data(a), after.data(b))
        self.assertEqual(after.system["made_from"], f"{old.name}, sha256 {hashlib.sha256(old.read_bytes()).hexdigest()}")
        self.assertEqual(after.system["made_with"], "file --form text.original --original FOLDER")
        self.assertEqual(after.system.get("graph_made_with"), before.system.get("graph_made_with", before.system.get("made_with")))
        self.assertNotIn(str(self.work), str(after.system))

    def test_other_merges_on_a_cpu(self):
        tiny, old = self.work / "tiny.litertlm", self.work / "old.litertlm"
        write_tiny_file(tiny, cache=512)
        doc = _tokenizer()
        vocab = doc["model"]["vocab"]
        space = next(k for k, i in vocab.items() if i == 32)
        pairs = [[space, "t"], ["t", "h"], [space, "a"], ["e", "r"]]
        for i, (a, b) in enumerate(pairs, 245):
            vocab[a + b] = vocab.pop(next(k for k, n in vocab.items() if n == i))
        before = Container(tiny)
        data = metadata.as_section(json.dumps(doc).encode())
        pack.write_sections(old, [(s.number, s.items, lambda s=s: [data if s.kind == TOKENS else before.data(s)]) for s in before.sections])
        doc["model"]["merges"] = pairs
        (self.small / "tokenizer.json").write_text(json.dumps(doc))
        update(self.small, "config.json", lambda d: d.update(vocab_size=VOCABULARY, eos_token_id=257))
        _, report = self.write_text(old)
        tasks = report["test"]["checks"][-1]["tasks"]
        numbers = [t for t in tasks if t["task"].endswith("number of 24 digits")]
        self.assertEqual(len(numbers), 3)
        self.assertTrue(any(t["tokens"] != t["old_tokens"] for t in numbers))

    def test_gpu_only_advice(self):
        box, old = Container(self.old), self.work / "gpu.litertlm"
        parts = [(s.number, s.items | ({"backend_constraint": "gpu"} if s.kind == "TFLiteModel" else {}), lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(old, parts)
        done = run("file", old, self.new, *self.options, "--no-gpu", "--json", self.report)
        self.ended(done, 0)
        self.assertTrue(self.new.exists())
        self.assertIn("No GPU has run this file. Run the same command with --gpu and a new output name, on a GPU that can open the file.", done.stdout)
        self.assertIn("No GPU has run this file.", json.loads(self.report.read_text())["test"]["verdict"])
        test = json.loads(self.report.read_text())["test"]
        self.assertEqual((test["passed"], test["finished"], test["exit"]), (True, True, 0))
        self.assertNotIn("needs_gpu", test)

    def test_gpu_answer_and_no_test_do_not_need_a_gpu(self):
        for option in ("--gpu", "--no-test"):
            new = self.work / f"{option}.litertlm"
            report = new.with_suffix(".json")
            with self.subTest(option=option), patch("fast.check_answers.compare_answers", return_value=Line(True, "answered", {"gpu": True})):
                self.ended(run("file", self.old, new, *self.options, option, "--threads", 1, "--json", report), 0)
                test = json.loads(report.read_text())["test"]
                self.assertNotIn("needs_gpu", test)
                if option == "--gpu":
                    self.assertTrue(test["passed"] and test["finished"])
                else:
                    self.assertEqual(test, "not run")

    def test_whole_stops(self):
        meta = about(Container(self.fresh))
        meta.stop_tokens.add().token_ids.ids.extend([70, 71])
        meta.stop_tokens.add().token_ids.ids.extend([2, 71])
        meta.stop_tokens.add().token_str = "word9"
        text, report = self.write_text(copy(self.fresh, self.work / "stops.litertlm", meta=meta), "--no-test")
        for words in ("70 (word67), 71 (word68)", "2 (<|end|>), 71 (word68)", "'word9'"):
            sentence = f"OLD also stops at {words}, and the new file does not."
            self.assertIn(sentence, text)
            self.assertIn(sentence, report["look_at"])
        self.assertEqual(list(text_original.lost_stops(meta, meta, {})), [])

    def test_name_survives_graph_changes(self):
        from fast import drafting, origin

        name = "owner/model@1234abcd"
        named = self.work / "named.litertlm"
        box = Container(self.old)
        parts = [(s.number, s.items | ({"prefer_activation_type": "fp32"} if s.kind == "TFLiteModel" else {}),
                  lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(named, parts, box.system | {"made_from": name})
        language = self.folder / "language"
        same = self.work / "models--owner--model" / "snapshots" / "1234abcd"
        shutil.copytree(self.small, same)
        update(self.small, "config.json", lambda d: d.update(_name_or_path="another/model"))
        for i, words in enumerate((("activations.fp16",), ("decode:attention.rows",), ("head.int4", "--original", language),
                                   ("activations.fp16", "--in-place"))):
            with self.subTest(words=words):
                path = self.work / f"a{i}.litertlm"
                half = words[0] == "activations.fp16"
                done = run("file", named, path, "--form", *words, *(() if half else ("--form", "activations.fp32")), "--no-test", "--threads", 1)
                self.ended(done, 1 if half else 0)
                if half:
                    path = path.with_suffix(".unchecked.litertlm")
                self.assertEqual(Container(path).system.get(origin.NAME), name)
                self.ended(run("file", path, self.work / f"b{i}.litertlm", *FORM, "--original", same, "--no-test"), 0)
                self.ended(run("file", path, self.new, *self.options, "--no-test"), 3)
        real = drafting.find_model
        with patch.object(drafting, "find_model", side_effect=lambda n, **kw: real(str(language) if n == name else n, **kw)) as find:
            self.ended(run("draft", self.work / "a1.litertlm", drafter_at(self.work, "drafter"), self.new, "--no-test", "--threads", 1), 0)
            find.assert_any_call(name)
        self.assertEqual(Container(self.new).system[origin.NAME], name)

    def test_name_without_revision_and_explicit_override(self):
        from fast import origin

        before = {"made_with": "file --original owner/model"}
        after = {"made_from": "old.litertlm"}
        self.assertEqual(origin.new_graph(before, after).get(origin.NAME), "owner/model")
        self.assertEqual(origin.new_graph(before, after | {origin.NAME: "another/model"})[origin.NAME], "another/model")
        self.assertNotIn(origin.NAME, origin.new_graph(before, {}))

    def test_other_json_and_only_the_notes(self):
        path = self.small / "tokenizer.json"
        path.write_text(json.dumps(json.loads(path.read_text()), indent=2, sort_keys=True))
        done = run("file", self.fresh, self.new, *self.options, "--no-test")
        self.ended(done, 0)
        self.assertFalse(self.new.exists())
        meta = about(Container(self.fresh))
        meta.pad_token.token_ids.ids.append(0)
        text, report = self.write_text(copy(self.fresh, self.work / "padded.litertlm", meta=meta), "--no-test")
        self.assertEqual(report["text"]["changes"], ["chat metadata encoding"])
        self.assertIn("Nothing that changes a reply. Only the notes are written in another way.", text)
        self.assertEqual(section(Container(self.new), TOKENS), metadata.Tokenizer(self.small, VOCAB).section())

    def test_stops_left_out(self):
        meta = about(Container(self.fresh))
        for i in range(77, 82):
            meta.stop_tokens.add().token_ids.ids.append(i)
        text, report = self.write_text(copy(self.fresh, self.work / "stops.litertlm", meta=meta), "--no-test")
        self.assertEqual(text.count("look at   OLD also stops at"), 4)
        self.assertIn("look at   OLD also stops at 77 (word74), and the new file does not.", text)
        self.assertIn("OLD also stops at 2 more tokens or texts, and the new file does not.", report["look_at"])

    def test_old_type_cannot_read_the_calls(self):
        meta = about(Container(self.old))
        meta.llm_model_type.qwen3.SetInParent()
        (self.small / "chat_template.jinja").write_text(template(FUNCTION))
        self.reject("OLD is of the type qwen3, and with that type the runtime does not read the tool calls of this template. "
                    "Give another template with --template, or make the file anew with `model`.", old=copy(self.old, self.work / "type.litertlm", meta=meta))

    def test_runtime_reason_first(self):
        with patch("fast.model.check_chat", side_effect=Refused("Unknown method. More detail.")):
            self.reject("Unknown method. The released runtime cannot use the new chat template")

    def test_same_as_model_and_cpu_answers(self):
        text, report = self.write_text(self.old)
        self.check_sections(self.old, Container(self.fresh))
        self.assertEqual(report["original"]["weights"], [])
        self.assertTrue(report["same_weights"]["same"])
        self.assertFalse(report["text"]["weights_compared"])
        self.assertIn("not compared", text)
        self.assertIn("released runtime writes", text)
        for change in ("chat template", "thoughts", "tool calls", "stop tokens", "sampling settings", "line ends"):
            self.assertIn(change, report["text"]["changes"])
            self.assertIn(change, text)
        opens, answers = report["test"]["checks"]
        self.assertIsNone(opens["passed"])
        self.assertIn("--no-gpu", opens["sentence"])
        self.assertEqual((answers["name"], answers["backend"]), ("answers", "cpu"))
        self.assertTrue(answers["tasks"])

    def test_draft_keeps_every_other_section(self):
        old = self.work / "draft.litertlm"
        drafter = drafter_at(self.work, "drafter", short=True)
        self.ended(draft(self.work, self.old, drafter, old, "--no-test"), 0)
        text, report = self.write_text(old, "--no-test")
        self.assertEqual(report["test"], "not run")
        self.assertNotIn("head.int4", text)
        expected = about(Container(self.fresh))
        expected.min_runtime_version = "0.21.0"
        self.check_sections(old, Container(copy(self.fresh, self.work / "expected.litertlm", meta=expected)))
        self.assertEqual(Container(self.new).system["drafter"], Container(old).system["drafter"])

    def test_separate_embedder_and_notes_without_hashes(self):
        old = self.work / "vectors.litertlm"
        write_tiny_file(old, vectors=True)
        (self.small / "tokenizer.json").write_text(json.dumps(_tokenizer()))
        update(self.small, "config.json", lambda doc: doc.update(vocab_size=VOCABULARY, eos_token_id=257))
        self.write_text(old, "--no-test")
        before, after = Container(old), Container(self.new)
        self.assertIn("tf_lite_embedder", [s.model_type for s in before.sections])
        for a, b in zip(before.sections, after.sections, strict=True):
            if a.kind not in (META, TOKENS):
                self.assertEqual((a.number, a.items, before.data(a)), (b.number, b.items, after.data(b)))

    def test_unused_row_can_get_a_name(self):
        old = self.work / "spare.litertlm"
        before = Container(self.old)
        doc, _ = line_ends.unpack(section(before, TOKENS))
        del doc["model"]["vocab"]["<0x0A>"]
        data = metadata.as_section(json.dumps(doc).encode())
        parts = [(s.number, s.items, lambda s=s: [data if s.kind == TOKENS else before.data(s)]) for s in before.sections]
        pack.write_sections(old, parts)
        self.write_text(old, "--no-test")
        self.check_sections(old, Container(self.fresh))

    def test_named_type_room_and_graph_settings(self):
        meta = about(Container(self.old))
        meta.max_num_tokens = 192
        meta.llm_model_type.qwen3.SetInParent()
        meta.llm_model_type.qwen3.code_fence_start = "obsolete"
        meta.kv_cache_init_value = 7
        meta.pad_token.token_ids.ids.append(6)
        meta.min_runtime_version = "0.22.0"
        old = copy(self.old, self.work / "named.litertlm", meta=meta)
        self.write_text(old, "--no-test")
        new = about(Container(self.new))
        self.assertEqual((new.max_num_tokens, new.min_runtime_version), (192, "0.22.0"))
        self.assertEqual(new.llm_model_type.WhichOneof("model_type"), "qwen3")
        self.assertEqual(new.llm_model_type.qwen3.code_fence_start, "<tool_call>")
        self.assertEqual((new.kv_cache_init_value, new.pad_token), (7, meta.pad_token))

    def test_padding_with_zero_is_the_default(self):
        meta = about(Container(self.old))
        meta.pad_token.token_ids.ids.append(0)
        self.write_text(copy(self.old, self.work / "padded.litertlm", meta=meta), "--no-test")
        self.assertFalse(about(Container(self.new)).HasField("pad_token"))

    def test_runtime_floor_and_tool_fallback(self):
        meta = about(Container(self.old))
        meta.min_runtime_version = "0.18.0"
        meta.llm_model_type.generic_model.image_tensor_height = 77
        old = copy(self.old, self.work / "early.litertlm", meta=meta)
        with patch("fast.model.check_template", return_value=("tool prompts differ", False, None)):
            text, report = self.write_text(old, "--no-test")
        new = about(Container(self.new))
        self.assertEqual(new.min_runtime_version, pack.OLDEST_RUNTIME)
        self.assertEqual(new.llm_model_type.generic_model.image_tensor_height, 77)
        self.assertFalse(new.supports_function_calling or new.HasField("tool_call_config"))
        self.assertIn(metadata.NO_TOOLS, report["look_at"])

    def test_look_and_no_change(self):
        before = set(self.work.rglob("*"))
        for args in ((), ("--json",)):
            done = command(self.work, "look", self.old, *self.options, *args)
            self.ended(done, 0)
            if args:
                report = json.loads(done.stdout)
                self.assertTrue(report["changed"])
                self.assertEqual(report["asked_for"], ["text.original"])
            else:
                self.assertIn("chat template", done.stdout)
                self.assertIn("not compared", done.stdout)
        for args in (("look", self.fresh), ("file", self.fresh, self.new)):
            done = run(*args, *self.options)
            self.ended(done, 0)
            self.assertIn("already up to date", done.stdout)
            self.assertIn("not compared", done.stdout)
        self.assertEqual(set(self.work.rglob("*")), before)

    def test_another_template(self):
        """The sections are those that `model` would write with this template, and the note has its sum."""
        own = self.work / "own.jinja"
        own.write_text("{{ '<|start|>system\\nUse few words.<|end|>\\n' }}" + (self.small / "chat_template.jinja").read_text())
        text, report = self.write_text(self.old, "--template", own, "--no-test")
        before, after = Container(self.old), Container(self.new)
        self.assertEqual(report["text"]["changes"][0], "chat template")
        self.assertEqual(report["look_at"][0], text_original.OWN)
        self.assertIn(text_original.OWN, text)
        meta = about(after)
        self.assertIn("Use few words.", meta.jinja_prompt_template)
        config = small_config(text_original.table_rows(before), meta.max_num_tokens)
        sections, _, _ = metadata.describe(self.small, config, own.read_text())
        fresh = metadata.LlmMetadata.FromString(sections[0][2])
        fresh.min_runtime_version = meta.min_runtime_version
        self.assertEqual(meta, fresh)
        self.assertEqual(section(after, TOKENS), section(Container(self.fresh), TOKENS))
        for a, b in zip(before.sections, after.sections, strict=True):
            if a.kind not in (META, TOKENS):
                self.assertEqual((a.items, before.data(a)), (b.items, after.data(b)))
        digest = hashlib.sha256(own.read_bytes()).hexdigest()
        self.assertEqual(after.system["made_with"], f"file --form text.original --original FOLDER --template FILE (sha256 {digest})")

    def test_another_template_is_refused(self):
        own = self.work / "own.jinja"
        own.write_text((self.small / "chat_template.jinja").read_text())
        self.reject("together with --form text.original", args=("--template", own), code=2)
        self.reject("can not be read", args=(*self.options, "--template", self.work / "none.jinja"), code=2)
        for words, phrase, code in (
            (" \n", "is empty", 2),
            ("{{ raise_exception('no questions') }}", "so give another one with --template.", 3),
            ((self.small / "chat_template.jinja").read_text().replace("<|start|>assistant", "<|start|>assistant<|end|>"), "on the next turn, so give another one with --template.", 3),
            ("{{ messages[0].role.swapcase() }}" + TEMPLATE, "cannot use the new chat template, so give another one with --template.", 3),
        ):
            with self.subTest(phrase=phrase):
                own.write_text(words)
                self.reject(phrase, args=(*self.options, "--template", own), code=code)

    def reject(self, phrase, *, old=None, args=None, code=3):
        before = set(self.work.rglob("*"))
        done = run("file", old or self.old, self.new, "--no-test", *(self.options if args is None else args))
        self.ended(done, code)
        self.assertIn(phrase, done.stderr)
        self.assertNotIn(";", done.stderr)
        self.assertEqual(set(self.work.rglob("*")), before)

    def test_requires_source_and_stands_alone(self):
        self.reject("--original MODEL", args=FORM, code=2)
        for more in (FORM, ("--form", "tokenizer.line_ends"), ("--form", "head.int4"), ("--in-place",), ("--runtime", "0.21.0"), ("--path", "cpu")):
            self.reject("alone", args=(*self.options, *more), code=2)
        self.reject("Remove --keep-table", args=(*self.options, "--keep-table"), code=2)

    def test_internvl_vocabulary(self):
        source = text_original.find_model(str(self.small), text_only=True)
        settings = dict(model_type="internvl_chat", llm_config=dict(vocab_size=92553))
        (self.small / "config.json").write_text(json.dumps(settings))
        text_original.check_settings(source, {}, 92553)
        with self.assertRaisesRegex(Refused, "92553"):
            text_original.check_settings(source, {}, 92552)

    def test_keep_one_question(self):
        from fast.chat_template import AGAIN, ONE_QUESTION, USER, TemplateError, parts, render

        old = copy(self.old, self.work / "guard.litertlm", system={"graph_made_with": "model --one-question"})
        self.write_text(old, "--no-test")
        with self.assertRaisesRegex(TemplateError, ONE_QUESTION):
            render(about(Container(self.new)).jinja_prompt_template, parts([USER, AGAIN]))

    def test_keep_ocr_markup(self):
        from fast import ocr
        from fast.check_template import small_model
        from tests.ocr_model import checkpoint

        folder = self.work / "ocr"
        folder.mkdir()
        settings, _, _ = checkpoint(folder)
        rows = settings["language_config"]["vocab_size"]
        update(folder, "config.json", lambda d: d.update(vocab_size=rows, architectures=[ocr.QUERY_CLASS]))
        with small_model(folder, small_config(rows, 512), None) as old:
            plan = text_original.TextOriginal(Container(old), str(folder))
            section = next(s for s in plan.container.sections if s.kind == TOKENS)
            section_data = bytes(plan.container.data(section))
            self.assertEqual(plan.replacements[section], section_data)
            words = line_ends.unpack(section_data)[0]["added_tokens"]
            self.assertEqual([w["content"] for w in words if not w["special"]], ocr.MARKS)
            self.assertNotIn("tokenizer", plan.changes)

    def test_vocabulary_size_is_the_table_size(self):
        update(self.small, "config.json", lambda doc: doc.update(vocab_size=VOCAB + 1))
        self.reject("128 rows")

    def test_reassigned_id(self):
        def rename(doc):
            words = doc["model"]["vocab"]
            words["other"] = words.pop("word6")
        update(self.small, "tokenizer.json", rename)
        self.reject("id 9 names 'word6'")

    def test_missing_token(self):
        update(self.small, "tokenizer.json", lambda doc: doc["model"]["vocab"].pop("word6"))
        self.reject("lacks OLD's token 'word6'")

    def test_added_token_conflicts_with_existing_id(self):
        update(self.small, "tokenizer.json", lambda doc: doc["added_tokens"].append({"content": "other", "id": 9}))
        self.reject("the number 9, but the runtime numbers it 128")

    def test_two_words_with_one_id(self):
        update(self.small, "tokenizer.json", lambda doc: doc["model"]["vocab"].update(other=9))
        self.reject("id 9 names both")

    def test_wrong_tokenizer(self):
        old = copy(self.old, self.work / "sp.litertlm", tokenizer=KIND.SP_Tokenizer)
        self.reject("HF_Tokenizer_Zlib", old=old)

    def test_unknown_type(self):
        meta = about(Container(self.old))
        meta.llm_model_type.gemma3.SetInParent()
        self.reject("gemma3", old=copy(self.old, self.work / "type.litertlm", meta=meta))

    def test_refused_by_released_runtime(self):
        (self.small / "chat_template.jinja").write_text("{{ messages[0].role.swapcase() }}" + TEMPLATE)
        self.reject("released runtime")

    def test_repository_identity_and_pinned_download(self):
        old = copy(self.old, self.work / "named.litertlm", system={"made_from": "owner/model@1234abcd"})
        info = SimpleNamespace(sha="5678abcd", last_modified=None, card_data=None, siblings=[])
        with (patch("huggingface_hub.HfApi") as hub, patch("huggingface_hub.snapshot_download", return_value=self.small) as download):
            hub.return_value.model_info.return_value = info
            self.reject("--original owner/model", old=old, args=(*FORM, "--original", "other/model"))
            for name, revision in (("owner/model", "5678abcd"), ("other/model", "1234abcd")):
                info.sha = revision
                path = self.work / (revision + ".litertlm")
                done = run("file", old, path, *FORM, "--original", name + "@tag", "--no-test")
                self.ended(done, 0)
                hub.return_value.model_info.assert_called_with(name, revision="tag", files_metadata=True)
                self.assertIn(f"--original {name}@{revision}", Container(path).system["made_with"])
                self.assertEqual(download.call_args.kwargs["revision"], revision)
                self.assertEqual(set(download.call_args.kwargs["allow_patterns"]), {
                    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                    "added_tokens.json", "special_tokens_map.json", "chat_template.jinja", "chat_template.json",
                })

    def test_draft_parent_and_local_snapshot(self):
        old = copy(self.old, self.work / "parent.litertlm", system={
            "made_from": "old.litertlm, sha256 abc", "old_made_from": "owner/model@1234abcd", "drafter": "other/draft@tag",
        })
        self.reject("--original owner/model", old=old)
        folder = self.work / "models--other--renamed" / "snapshots" / "1234abcd"
        shutil.copytree(self.small, folder)
        done = run("look", old, *FORM, "--original", folder)
        self.ended(done, 0)
        self.assertIn("not compared", done.stdout)

    def test_renew_draft_renew(self):
        forms = ("decode:attention.rows", "rotation.operator", "prompt:attention.two_products")
        options = [word for name in forms for word in ("--form", name)]
        base = self.build(self.folder / "language", "base.litertlm", "--bits", 8, *options)
        box = Container(base)
        # Start with an older tokenizer, before the line-end fix.
        data = metadata.as_section((self.small / "tokenizer.json").read_bytes())
        old, lines = self.work / "named.litertlm", self.work / "lines.litertlm"
        parts = [(s.number, s.items, lambda s=s: [data if s.kind == TOKENS else box.data(s)]) for s in box.sections]
        pack.write_sections(old, parts, box.system | {"made_from": "owner/model@1234"})
        self.ended(run("file", old, lines, "--form", "tokenizer.line_ends", "--no-test"), 0)
        update(self.small, "config.json", lambda d: d.update(_name_or_path="owner/model"))
        update(self.small, "generation_config.json", lambda d: d.update(temperature=0.45))
        self.write_text(lines, "--no-test")
        for path in (lines, self.new):
            self.assertEqual(Container(path).system["graph_made_with"], box.system["made_with"])
        dr = drafter_at(self.work, "drafter")
        update(dr, "config.json", lambda d: d.update(target_model="other/parent"))
        made, report = self.work / "draft.litertlm", self.work / "draft.json"
        done = draft(self.work, self.new, dr, made, "--no-test", "--original", self.folder / "language", "--json", report)
        self.ended(done, 0)
        self.assertIn("OLD names owner/model@1234", done.stdout)
        form = json.loads(report.read_text())["form"]
        self.assertEqual((form["decode"]["attention"], form["decode"]["rotation"], form["prompt"]["attention"]), ("rows", "operator", "two_products"))
        self.assertNotIn("graph_made_with", Container(made).system)
        update(self.small, "generation_config.json", lambda d: d.update(temperature=0.55))
        last = self.work / "last.litertlm"
        self.ended(run("file", made, last, *self.options, "--no-test"), 0)
        self.assertEqual(Container(last).system["old_made_from"], "owner/model@1234")
        update(self.small, "config.json", lambda d: d.update(_name_or_path="another/model"))
        self.new = self.work / "wrong.litertlm"
        self.reject("OLD names owner/model", old=last)

    def test_a_second_renewal_still_knows_the_model(self):
        """The notes of a renewed file name OLD. The model's own name stays beside them."""
        old = copy(self.old, self.work / "named.litertlm", system={"made_from": "owner/model@1234abcd"})
        folder = self.work / "models--owner--model" / "snapshots" / "1234abcd"
        shutil.copytree(self.small, folder)
        first, second = self.work / "first.litertlm", self.work / "second.litertlm"
        self.ended(run("file", old, first, *FORM, "--original", folder, "--no-test"), 0)
        for source in (self.small, folder):
            update(source, "generation_config.json", lambda doc: doc.update(temperature=0.55))
        self.reject("--original owner/model", old=first)
        self.ended(run("file", first, second, *FORM, "--original", folder, "--no-test"), 0)
        for path in (first, second):
            self.assertEqual(Container(path).system["old_made_from"], "owner/model@1234abcd")

    def test_numbers_that_the_model_does_not_have(self):
        """A number outside the token table would stand in the file without a meaning."""
        update(self.small, "generation_config.json", lambda doc: doc.update(eos_token_id=[2, 9999, -1], suppress_tokens=[-1, 5]))
        text, _ = self.write_text(self.old, "--no-test")
        new = about(Container(self.new))
        stops = [i for stop in new.stop_tokens for i in stop.token_ids.ids]
        self.assertIn(2, stops)
        self.assertFalse({9999, -1} & set(stops))
        self.assertEqual(list(new.suppress_tokens.ids), [5])
        self.assertIn("9999, -1 as a stop token", text)
        self.assertIn("-1 as a token never to be written", text)

    def test_added_tokens_in_another_order(self):
        """The runtime numbers added tokens by their order in the list, whatever number stands beside them."""
        path, words = self.small / "tokenizer.json", ("<apple>", "<lemon>")
        plain = path.read_text()
        doc = json.loads(plain)
        rows, like = len(doc["model"]["vocab"]), doc["added_tokens"][0]
        for numbers, moved in (((0, 1), None), ((0, 2), ("<lemon>", rows + 2, rows + 1)), ((1, 0), ("<apple>", rows + 1, rows))):
            with self.subTest(numbers=numbers):
                changed = doc | dict(added_tokens=doc["added_tokens"] + [like | dict(id=rows + i, content=word) for i, word in zip(numbers, words)])
                path.write_text(json.dumps(changed))
                self.assertEqual(line_ends.renumbered(changed), moved)
                with patch.object(line_ends, "renumbered", return_value=None):  # what the released runtime does with this list
                    self.assertEqual(tokens_of(self.small, small_config(rows + 3, 256), None, words), [[rows], [rows + 1]])
                if moved:
                    with self.assertRaisesRegex(Refused, "but the runtime numbers it"):
                        metadata.Tokenizer(self.small, rows + 3)
        path.write_text(plain)
        before, old, data = Container(self.old), self.work / "moved.litertlm", metadata.as_section(json.dumps(changed).encode())
        pack.write_sections(old, [(s.number, s.items, lambda s=s: [data if s.kind == TOKENS else before.data(s)]) for s in before.sections])
        self.reject("OLD's tokenizer gives '<apple>' the number 129, and the runtime 128. This form cannot mend that, so make the file anew with `model`.", old=old)

    def test_refusal_in_both_json_reports(self):
        update(self.small, "tokenizer.json", lambda doc: doc["model"]["vocab"].pop("word42"))
        look = run("look", self.old, *self.options, "--json")
        self.ended(look, 3)
        file = run("file", self.old, self.new, *self.options, "--json", self.report)
        self.ended(file, 3)
        for report in (json.loads(look.stdout), json.loads(self.report.read_text())):
            self.assertEqual((report["changed"], report["exit"]), (False, 3))
            self.assertIn("word42", report["why_not"])
        self.assertFalse(any(self.work.glob("*.litertlm*")))

    def test_corrupt_executor_with_correct_hash_fails(self):
        from fast.plans import CopySections

        write = CopySections.write

        def wrong(plan, path, origin):
            good = self.work / "good.litertlm"
            result = write(plan, good, origin)
            copy(good, path, corrupt="ExecutorMetadataProto")
            return result
        with patch.object(CopySections, "write", wrong):
            done = run("file", self.old, self.new, *self.options, "--no-test")
        self.ended(done, 1)
        self.assertIn("ExecutorMetadataProto", done.stdout)
        self.assertFalse(self.new.exists())
        self.assertTrue((self.work / "new.failed.litertlm").is_file())

    def test_failed_answer_leaves_failed_file(self):
        with patch("fast.check_answers.cpu_answers", return_value=Line(False, "wrong answer")):
            done = run("file", self.old, self.new, *self.options, "--no-gpu")
        self.ended(done, 1)
        self.assertIn("wrong answer", done.stdout)
        self.assertFalse(self.new.exists())
        self.assertTrue((self.work / "new.failed.litertlm").is_file())

    def test_stopped_answers_keep_waiting_name(self):
        def stop(old, new, *args):
            self.assertFalse(self.new.exists())
            self.assertTrue(str(new.path).endswith(".unchecked.litertlm"))
            return Line(False, "stopped", {"finished": False})
        with patch("fast.check_answers.cpu_answers", stop):
            done = run("file", self.old, self.new, *self.options, "--no-gpu")
        self.ended(done, 1)
        self.assertFalse(self.new.exists())
        self.assertTrue((self.work / "new.unchecked.litertlm").is_file())
        self.assertIn("unchecked stopped", done.stdout)

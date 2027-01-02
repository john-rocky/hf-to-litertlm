"""Last checks when the finished decoder is bigger than available memory."""
import json
import shlex
import subprocess
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import check, check_memory, check_opens, check_original, check_products, metadata, model, pack, parallel, progress, report
from fast.check_file import File, layers
from fast.check_text import ordinary_tokens
from fast.container import Container
from fast.errors import Refused
from fast.names import test_command, waiting_name
from tests.test_expert_products import calibration, checkpoint, fitted
from tests.test_original import Folder, write_original


class Memory(Folder):
    def setUp(self):
        super().setUp()
        small = patch.object(check_memory, "LARGE", 0)
        small.start()
        self.addCleanup(small.stop)

    def command(self, name, *options):
        new = self.folder / (name + ".litertlm")
        saved = new.with_suffix(".json")
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", str(self.folder), str(new), "--json", str(saved), "--threads", "1", *options])
        with redirect_stdout(StringIO()) as text:
            code = args.run(args)
        result = json.loads(saved.read_text())
        self.assertEqual(code, result["exit"])
        return new, result, text.getvalue()

    def test_tune_has_no_file_to_test_after_a_stop(self):
        space = dict(available_bytes=1, runtime_bytes=100)
        path = self.folder / ".tune-temporary" / "new.litertlm"
        file = SimpleNamespace(path=path, decoder=SimpleNamespace(slots=lambda: 64), passes=None, spread=False,
                               rounding="plain", only_on_a_gpu=False, model_command="")
        for stage in ("answers", "opens"):
            lines = [] if stage == "opens" else [("answers", check_memory.stopped(space, self.folder, path, "answers"))]
            with (self.subTest(stage=stage), patch.object(check_original.check_checkpoint, "original"),
                  patch.object(check_original, "checks", return_value=lines), patch.object(check_memory, "shortage", return_value=space)):
                [(name, line)] = check_original.checkpoint_lines(self.folder, file, False, 1, tuned=True)
                self.assertEqual(name, stage)
                self.assertNotIn(str(path), str(line))
                self.assertIn("run the same command", line.sentence)

    def test_model_retry_keeps_example(self):
        write_original(self.folder, "llama")
        example = self.folder / "somebody's question.txt"
        example.write_text("Tell me more.")
        with patch.object(check_memory, "parallel", SimpleNamespace(available=lambda: 0)):
            new, result, text = self.command("small", "--context", "256", "--bits", "8", "--example", str(example))
        self.assertEqual(result["exit"], 1, text)
        retries = {c["name"]: c["retry"] for c in result["test"]["checks"] if "retry" in c}
        self.assertEqual(set(retries), {"answers", "opens"})
        for name, retry in retries.items():
            expected = test_command(self.folder, waiting_name(new), gpu=name == "opens")
            self.assertEqual(shlex.split(retry), shlex.split(expected) + ["--example", str(example)])
            self.assertIn(retry, text)

    def test_retry_keeps_example(self):
        space = dict(available_bytes=1, runtime_bytes=100)
        example = self.folder / "somebody's question.txt"
        example.write_text("Tell me more.")
        file = SimpleNamespace(path=self.folder / "new.litertlm", decoder=SimpleNamespace(slots=lambda: 64), passes=None, spread=False,
                               rounding="plain", only_on_a_gpu=False, tuned=False, model_command=f"model --example FILE (sha256 {pack.digest_of(example)})")
        for stage in ("answers", "opens"):
            lines = [] if stage == "opens" else [("answers", check_memory.stopped(space, self.folder, file.path, "answers"))]
            with (self.subTest(stage=stage), patch.object(check_original.check_checkpoint, "original"),
                  patch.object(check_original, "checks", return_value=lines), patch.object(check_memory, "shortage", return_value=space)):
                [(name, line)] = check_original.checkpoint_lines(self.folder, file, False, 1, example=example)
                self.assertEqual(name, stage)
                retry = line.details["retry"]
                self.assertIn(retry, line.sentence)
                self.assertEqual(shlex.split(retry), shlex.split(test_command(self.folder, file.path, gpu=stage == "opens")) + ["--example", str(example)])

    def test_tune_retry_needs_another_report(self):
        from fast import tune

        a = SimpleNamespace(old=Path("old"), new=self.folder / "new.litertlm", text=None, device="cpu", threads=1,
                            json=str(self.folder / "report.json"), no_test=False)
        old = SimpleNamespace(container=SimpleNamespace(system={}))
        line = check_memory.stopped(dict(available_bytes=1, runtime_bytes=100), self.folder, None, "answers")
        with (patch.object(tune.tune_file, "fingerprint"), patch.object(tune.tune_file, "write"), patch.object(tune.tune_file, "verify"),
              patch.object(tune, "File"), patch.object(tune, "checkpoint_lines", return_value=[("answers", line)]),
              redirect_stdout(StringIO()) as out):
            self.assertEqual(tune.publish(a, self, old, "digest", ({}, 1, .01)), 1)
        check = json.loads(Path(a.json).read_text())["test"]["checks"][0]
        for words in (out.getvalue(), check["sentence"], check["retry"]):
            self.assertIn("--json", words)
            self.assertIn("new report name", words)

    def test_choice_has_no_final_name_yet(self):
        write_original(self.folder, "llama")
        with patch.object(check_memory, "parallel", SimpleNamespace(available=lambda: 0)):
            new, result, text = self.command("child", "--context", "256", "--bits", "8", "--original-side", str(self.folder / "original"))
        self.assertEqual(result["exit"], 1, text)
        for line in text.splitlines():
            if "STOPPED" in line or line.startswith("unchecked "):
                self.assertNotIn(waiting_name(new), line)
                self.assertIn("run the same command", line)
        self.assertIn("STOPPED", text)

    def test_experts(self):
        before, author = checkpoint(self.folder)
        size = before.stat().st_size
        calls = []
        run = subprocess.run

        def small(command, *args, **kwargs):
            if "-m" in command and command[2] in ("fast.check_original", "fast.check_agreement", "fast.check_texts", "fast.check_template"):
                calls.append(command[2])
                self.assertEqual(layers(File(command[3]).decoder), 1)
            return run(command, *args, **kwargs)

        with (patch.object(check_memory, "parallel", SimpleNamespace(available=lambda: size // 2)), patch.object(check_opens, "_probe") as gpu,
              patch.object(check_original, "judge_answers") as answer, patch.object(subprocess, "run", small)):
            new, result, text = self.command("low memory", "--context", str(author.config.cache), "--bits", "4", "--scales", "32")
            path = Path(waiting_name(new))
            self.assertTrue(path.exists(), text)
            self.assertFalse(new.exists())
            self.assertEqual(str(path), result["output"]["path"])
            self.assertEqual(before.read_bytes(), path.read_bytes())
            self.assertIn(report.tool()["sha256"][:12], Container(path).system["made_by"])
            self.assertEqual(result["exit"], 1)
            self.assertFalse(result["test"]["passed"] or result["test"]["finished"])
            self.assertEqual(result["test"]["not_run"], ["answers", "opens"])
            lines = {row["name"]: row for row in result["test"]["checks"]}
            self.assertEqual(lines["prompts"]["reader"], "one-layer")
            self.assertTrue(lines["prompts"]["second_question_fits"])
            self.assertEqual(lines["agreement"]["reader"], "plain")
            self.assertEqual(lines["agreement"]["places"], 40)
            self.assertGreaterEqual(lines["agreement"]["same"], 20)
            self.assertEqual(lines["sums"]["questions"], 120)
            for name in ("answers", "opens"):
                self.assertFalse(lines[name]["passed"] or lines[name]["finished"] or lines[name]["again"])
                self.assertIn("STOPPED", next(line for line in text.splitlines() if line.startswith(name)))
                self.assertIn(test_command(self.folder, path), lines[name]["sentence"])
            self.assertIn(test_command(self.folder, path), text.splitlines()[-1])
            self.assertNotIn("talk to it", text)
            self.assertIn("fast.check_texts", calls)
            self.assertIn("fast.check_agreement", calls)
            # Text rounding adds products and texts. They must use the finished weights too.
            sums = calibration(author, ordinary_tokens(File(path), check_products.TOKENS))
            rounded = fitted(self.folder / "rounded.litertlm", path, author, sums, 32)
            tested = check.test_report(self.folder, rounded, True, 1, no_sums=True, tell=lambda _: None)
            self.assertEqual(tested["exit"], 1)
            self.assertFalse(tested["finished"] or tested["passed"])
            self.assertIn(test_command(self.folder, rounded, gpu=True), tested["verdict"])
            extra = {row["name"]: row for row in tested["checks"]}
            self.assertTrue(extra["products"]["passed"] and extra["texts"]["passed"])
            self.assertGreater(extra["texts"]["texts"], 1)
            self.assertIn("plain decoder", extra["products"]["sentence"])
            self.assertNotIn("sums", extra)
            answer.assert_not_called()
            gpu.assert_not_called()

    def test_half_products(self):
        from tests.test_nemotron_experts import make

        make(self.folder, "M*E")
        with (patch.object(check_memory, "parallel", SimpleNamespace(available=lambda: 0)), patch("fast.check_half.cpu_path", side_effect=AssertionError),
              patch.object(check_original, "judge_answers", side_effect=AssertionError)):
            new, result, text = self.command("mixed", "--bits", "4", "--context", "256", "--form", "products.fp16", "--no-gpu")
        self.assertEqual(result["exit"], 1, text)
        self.assertTrue(Path(waiting_name(new)).exists(), text)
        checks = {row["name"]: row for row in result["test"]["checks"]}
        for name in ("range", "products", "sums", "control", "limits"):
            self.assertTrue(checks[name]["passed"], text)
        self.assertEqual(result["test"]["not_run"], ["answers"])
        self.assertIn("--gpu", text.splitlines()[-1])

    def test_int8_cache_with_plain_rounding(self):
        from fast import check_agreement
        from tests.test_sums import checkpoint as llama

        llama(self.folder)
        with (patch.object(check_memory, "parallel", SimpleNamespace(available=lambda: 0)),
              patch.object(check_agreement, "decoder", wraps=check_agreement.decoder) as decode):
            new, result, text = self.command("bytes", "--bits", "8", "--kv-cache", "int8", "--context", "256", "--no-gpu")
        self.assertEqual(result["exit"], 1, text)
        self.assertEqual(result["test"]["not_run"], ["answers"], text)
        lines = {row["name"]: row for row in result["test"]["checks"]}
        self.assertEqual(lines["prompts"]["reader"], "one-layer")
        self.assertEqual(lines["agreement"]["reader"], "plain")
        self.assertEqual(lines["texts"]["reader"], "plain")
        self.assertEqual(lines["texts"]["cache_clipping"], result["kv_cache"]["held_out"])
        file = File(waiting_name(new))
        stored, checkpoint = (call.args[0] for call in decode.call_args_list)
        self.assertEqual(stored.kv_scales, tuple(file.kv_scales.values()))
        self.assertFalse(checkpoint.kv_scales)

    def test_fit_and_boundary(self):
        write_original(self.folder, "llama")
        with patch.object(parallel, "available", return_value=8 << 30):
            new, result, text = self.command("fits", "--context", "256", "--bits", "8", "--no-gpu")
        self.assertEqual(result["exit"], 0, text)
        self.assertTrue(result["test"]["passed"])
        self.assertIn("prompts   ok      the released runtime matched", text)
        self.assertIn("answers   ok", text)
        self.assertNotIn("layer by layer", next(row for row in text.splitlines() if row.startswith("agreement ")))
        file = File(new)
        size = new.stat().st_size
        with patch.object(parallel, "available", return_value=size + 1):
            need = check_memory.shortage(file)["runtime_bytes"]
        self.assertGreaterEqual(need, size + report.FOR_TEST)
        for free in (None, need, need - 1):
            with patch.object(parallel, "available", return_value=free):
                self.assertEqual(bool(check_memory.shortage(file)), free == need - 1)
        with patch.object(parallel, "available", return_value=0), patch.object(check_memory, "LARGE", size + 1):
            self.assertIsNone(check_memory.shortage(file))  # a small file is slow, and its checks end

    def test_settings(self):
        write_original(self.folder, "llama")
        new, _, _ = self.command("text", "--context", "256", "--bits", "8", "--no-test")
        config = SimpleNamespace(cache=256, vocab=128)
        stored = {k: data for k, (_, data) in check_memory.sections(new).items()}
        proto = check_memory.ABOUT
        tokens = check_memory.TOKENS
        with patch.object(metadata, "describe", side_effect=AssertionError):
            with check_memory.text_model(new, config, stored, True) as path:
                copied = check_memory.sections(path)
                self.assertEqual(copied[proto][1], stored[proto])
                self.assertEqual(copied[tokens][1], stored[tokens])
                self.assertEqual(File(path).decoder.slots(), config.cache)
        self.assertFalse(path.exists())
        for field in ("template", "start", "stop", "tokenizer"):
            changed = self.folder / f"{field}.litertlm"
            meta = metadata.LlmMetadata.FromString(stored[proto])
            tokenizer = stored[tokens]
            if field == "template":
                meta.jinja_prompt_template += " "
            elif field == "start":
                meta.start_token.token_str = "<|start|>"
            elif field == "stop":
                meta.stop_tokens.add().token_ids.ids.append(3)
            else:
                tokenizer = metadata.as_section(b'{"model":{}}')
            data = stored | {proto: meta.SerializeToString(deterministic=True), tokens: tokenizer}
            # Give the altered sections valid hashes too.
            pack.write_sections(changed, [(kind, {}, lambda value=value: [value]) for kind, value in data.items()])
            with self.subTest(field), self.assertRaises(Refused), check_memory.text_model(changed, config, stored, True):
                self.fail("the wrong text settings passed")

    def test_time(self):
        original = SimpleNamespace(config=SimpleNamespace(mixture=None), weights={"head": SimpleNamespace(shape=(100000, 4096))})
        with patch.object(progress, "say") as say:
            check_memory.estimate(original, 1, 100, "texts")
            say.assert_not_called()
            check_memory.estimate(original, 1, 10000, "texts")
            self.assertIn("minutes", say.call_args.args[0])

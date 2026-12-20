"""Automatic Qwen3.5 task selection, including explicit text builds."""
import datetime
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen35vl_work"))
import convert
import vlm_route
from build_qwen35vl_bundle import JINJA, M_PRE, M_SUF, THINK, U_PRE, U_SUF, session_templates


class SessionTemplates(unittest.TestCase):
    header = M_PRE.removesuffix(THINK)
    closed = THINK.rstrip("\n")

    def template(self, generation, history):
        before, delimiter, gen = JINJA.partition("{%- if add_generation_prompt %}")
        return before.replace(M_PRE, self.header + history) + delimiter + gen.replace(M_PRE, self.header + generation)

    def test_plain_and_two_newline_forms_still_match(self):
        for suffix in ("", THINK):
            with self.subTest(suffix=suffix):
                wrappers = session_templates(self.template(suffix, suffix))
                self.assertEqual(wrappers["user"], (U_PRE, U_SUF))
                self.assertEqual(wrappers["model"], (self.header + suffix, M_SUF))

    def test_closed_block_keeps_exact_generation_spacing(self):
        for n in (0, 1, 2, 4):
            with self.subTest(newlines=n):
                generation = self.closed + "\n" * n
                wrappers = session_templates(self.template(generation, THINK))
                self.assertEqual(wrappers["model"], (self.header + generation, M_SUF))
        wrappers = session_templates(self.template(self.closed + "\n", ""))
        self.assertEqual(wrappers["model"], (self.header + self.closed + "\n", M_SUF))

    def test_turns_without_a_trailing_newline_match(self):
        end = U_SUF.rstrip("\n")
        for block in ("<think></think>", self.closed):
            with self.subTest(block=block):
                wrappers = session_templates(self.template(block, block).replace(U_SUF, end))
                self.assertEqual(wrappers["user"], (U_PRE, end))
                self.assertEqual(wrappers["model"], (self.header + block, end))
                self.assertEqual(wrappers["system"][1], end)

    def test_mixed_turn_ends_are_refused(self):
        before, _, after = self.template(THINK, THINK).rpartition(U_SUF)  # the system turn of the content-parts branch
        template = before + U_SUF.rstrip("\n") + after
        with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
            session_templates(template)

    def test_inline_block_must_match_the_history(self):
        inline = "<think></think>"
        for generation, history in ((THINK, inline), (inline, THINK), (inline, ""), ("", inline)):
            with self.subTest(generation=generation, history=history):
                with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                    session_templates(self.template(generation, history))

    def test_turns_without_a_newline_need_the_same_block_in_history(self):
        template = self.template(THINK, "").replace(U_SUF, U_SUF.rstrip("\n"))
        with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
            session_templates(template)

    def test_newline_only_before_a_later_turn_is_refused(self):
        inline = "<think></think>"
        for end, block in ((U_SUF.rstrip("\n"), THINK), (U_SUF.rstrip("\n"), inline), (U_SUF, inline)):
            for late in ("not loop.last", "not loop.last and loop.nextitem.content != messages[0].content"):
                with self.subTest(end=end, block=block, late=late):
                    template = self.template(block, block).replace(U_SUF, end)
                    marker = "{% elif message.role == 'model' or message.role == 'assistant' %}" + end
                    self.assertIn(marker, template)
                    session_templates(template)
                    template = template.replace(marker, marker + "{% if " + late + " %}{{ '\\n' }}{% endif %}")
                    with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                        session_templates(template)

    def test_other_assistant_content_is_refused_in_both_places(self):
        for bad in ("<think>\n", "<think>\nReasoning\n</think>\n", self.closed + "\nExtra", "extra"):
            for generation, history in ((bad, THINK), (THINK, bad)):
                with self.subTest(generation=generation, history=history):
                    with self.assertRaisesRegex(ValueError, "Session ChatML prefixes and suffixes"):
                        session_templates(self.template(generation, history))


class VlmRoute(unittest.TestCase):
    def test_image_config_candidates(self):
        for family, vision, expected in [
            ("qwen3_5", {"depth": 12}, True),
            ("qwen3_5", {}, False),
            ("qwen3_5_text", None, False),
            ("other", {"depth": 12}, False),
        ]:
            with self.subTest(family=family, vision=vision):
                self.assertEqual(vlm_route.supports({"model_type": family, "vision_config": vision}), expected)

    def test_image_dimensions(self):
        def refuse(report, reason, detail, action):
            raise ValueError(f"{reason}: {detail}")

        cv = SimpleNamespace(refuse=refuse, pick_source_files=lambda files: ["tokenizer.json", "model.safetensors"],
                             write_report=unittest.mock.Mock(), SOURCE_SUFFIXES=(".json",),
                             download_source=unittest.mock.Mock(side_effect=StopIteration))
        args = SimpleNamespace(recipe="int8", model="test/qwen", smoke=False, no_gate=False)
        revision = "a" * 40
        report = {"revision": revision, "decisions": {}}

        def run(size, cache=None, **text):
            args.cache = cache
            args.image_size = size
            vlm_route.run(cv, args, report, SimpleNamespace(siblings=[]), None, Path("."),
                          {"model_type": "qwen3_5", "vision_config": {"depth": 12}, "text_config": text})

        for size in ("512", "0x512", "544x33", "513x512", "-32x32"):
            with self.assertRaisesRegex(ValueError, "image_size"):
                run(size)
        with self.assertRaisesRegex(ValueError, "3073 image tokens"):
            run("32x98336")
        with self.assertRaisesRegex(ValueError, "7169 image tokens.*8192-token cache"):
            run("32x229408", cache=8192)
        with self.assertRaisesRegex(ValueError, "1 image tokens.*1024-token cache"):
            run("32x32", cache=1024)
        for text in ({"layer_types": ["attention"]}, {"layer_types": ["full_attention"]}, {"layer_types": []},
                     {"num_hidden_layers": 1, "full_attention_interval": 1}):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "linear_attention.*carry"):
                run("512x512", **text)
        cv.download_source.assert_not_called()
        with self.assertRaises(StopIteration):
            run("1536x2048", layer_types=["full_attention", "linear_attention"])  # exactly 3072 tokens
        with self.assertRaises(StopIteration):
            run("32x98336", cache=8192, layer_types=["mamba"], num_hidden_layers=1)
        with self.assertRaises(StopIteration):
            run("2048x3584", cache=8192, layer_types=["attention", "mamba"], num_hidden_layers=2)
        self.assertEqual(report["decisions"]["cache"], 8192)
        with self.assertRaises(StopIteration):
            run("544x1216")
        self.assertEqual(report["decisions"]["image_size"], "544x1216")

    def test_route_image_environment_and_lock(self):
        for size, recipe, cache, fixed_pass, raw_pass in (
                (None, "int8", None, True, None), ("512x512", "int8", None, True, None),
                ("512x512", "int4", 8192, True, None), ("544x1216", "int4", None, True, False),
                ("544x1216", "int8", 8192, False, True), ("544x1216", "int8", None, True, None),
                ("544x1216", "int8", None, True, "malformed"), ("544x1216", "int8", None, True, "killed"),
                ("544x1216", "int8", None, True, "missing"), ("544x1216", "int8", None, True, "bad scores")):
            with self.subTest(size=size, cache=cache, raw=raw_pass), tempfile.TemporaryDirectory() as temp:
                self.exercise_route(temp, size, recipe, cache, fixed_pass, raw_pass)

    def test_reference_at_raw_path_survives(self):
        import verify_quality as quality
        from fixtures import IMAGES

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            reference = out / "suite_cpu_raw.json"
            answers = ["42", "Tokyo", "cold", "7", "merci", "56", "0.9", "blue"]
            rows = [dict(messages=[dict(role="user", content=q + quality.SUFFIX)], decoded_text=text)
                    for (_, q, _), text in zip(quality.QUESTIONS, answers)]
            original = json.dumps(dict(dtype="float32", prompts=rows)).encode()
            reference.write_bytes(original)
            self.assertEqual(quality.reference_score(reference)[0], 8)
            # Even a symlink under the old public fixture name must never be followed.
            photos = out / "fixtures_544x1216"
            photos.mkdir()
            (photos / next(iter(IMAGES))).symlink_to(reference)
            self.exercise_route(temp, reference=str(reference))
            self.assertEqual(reference.read_bytes(), original)
            self.assertEqual(json.loads((out / "convert_report.json").read_text())["status"], "converted_pass")

    def test_default_rerun(self):
        for size in (None, "512x512"):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                for _ in range(2):
                    self.exercise_route(temp, size)
                    self.assertEqual({p.name for p in out.iterdir()}, {
                        "gate.json", "convert_report.json", "qwen.lock.json", "qwen-VL_int8.litertlm",
                        "author_fp32.json", "hf_oracle_full.json", "suite_cpu.json"})
                    self.assertTrue(json.loads((out / "gate.json").read_text())["passed"])

    def test_raw_deadline_with_retrofit(self):
        # Shorten only the diagnostic cap. The real supervisor still allows the 60 s margin.
        with tempfile.TemporaryDirectory() as temp:
            code = (f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
                    "from test_vlm_route import VlmRoute, vlm_route; vlm_route.RAW_SECONDS = 0.3; "
                    f"VlmRoute().exercise_route({temp!r}, raw_pass='slow', max_minutes=2)")
            args = SimpleNamespace(model="test/qwen", max_minutes=2, check=False, image_size="544x1216",
                                   gpu_form="retrofit")
            with patch.object(sys, "argv", ["-c", code]):
                self.assertEqual(convert.run_capped(args, Path(temp)), 0)
            report = json.loads((Path(temp) / "convert_report.json").read_text())
            self.assertEqual(report["status"], "converted_pass")
            self.assertEqual(report["gpu_form"]["reason"], "task vlm")
            self.assertEqual(report["image_raw"]["error"], "raw suite timed out")
            self.assertGreaterEqual(report["image_raw"]["seconds"], 0.3)

    def test_raw_budget(self):
        with patch.object(vlm_route, "run_raw_suite", return_value=-9) as run, \
                patch.object(vlm_route.time, "monotonic", return_value=20):
            for limit in (None, "bad", "nan", "109.999"):
                env = {} if limit is None else {vlm_route.RAW_DEADLINE_ENV: limit}
                result = vlm_route.raw_scores([], env, 20, True)
                self.assertIn("skipped", result["error"])
            run.assert_not_called()
            for limit, deadline in ((110, 50), (3000, 1820), (None, 1820)):
                env = {vlm_route.RAW_DEADLINE_ENV: str(limit)}
                vlm_route.raw_scores([], env, 20, bool(limit))
                run.assert_called_with([], env, deadline)

    def test_raw_timeout_kills_group_and_charges_launch_time(self):
        import subprocess
        with patch.object(subprocess, "Popen") as start, patch.object(os, "killpg") as kill, \
                patch.object(vlm_route.time, "monotonic", return_value=25):
            proc = start.return_value.__enter__.return_value
            proc.returncode = None
            proc.wait.side_effect = subprocess.TimeoutExpired("suite", 25)
            with self.assertRaises(subprocess.TimeoutExpired):
                vlm_route.run_raw_suite(["suite"], {}, 50)
            preexec = start.call_args.kwargs.get("preexec_fn")
            self.assertEqual(callable(preexec), sys.platform == "linux")
            start.assert_called_once_with(["suite"], env={}, start_new_session=True, preexec_fn=preexec)
            proc.wait.assert_called_once_with(timeout=25)
            kill.assert_called_once_with(proc.pid, vlm_route.signal.SIGKILL)

    @unittest.skipUnless(sys.platform == "linux", "Linux parent-death signal")
    def test_raw_leader_dies_with_converter(self):
        import select
        import subprocess

        suite = "import os, time; print(os.getpid(), flush=True); time.sleep(30)"
        code = ("import os, sys, time, vlm_route; "
                f"vlm_route.run_raw_suite([sys.executable, '-c', {suite!r}], os.environ, time.monotonic() + 60)")
        with subprocess.Popen([sys.executable, "-c", code], cwd=Path(vlm_route.__file__).parent,
                              stdout=subprocess.PIPE) as converter:
            try:
                self.assertTrue(select.select([converter.stdout], [], [], 10)[0])
                leader = int(converter.stdout.readline())
            finally:
                converter.kill()
                converter.wait()
            # Only the sleeping suite still holds the write end of the pipe.
            if not select.select([converter.stdout], [], [], 3)[0]:
                os.kill(leader, vlm_route.signal.SIGKILL)
                self.fail("raw suite survived converter SIGKILL")
            self.assertEqual(converter.stdout.read(), b"")

    @staticmethod
    def raw_rows(passed):
        from fixtures import IMAGES, PROMPTS

        return [dict(text="answer", rc=0, full=dict(first_div=5 if passed else 1),
                     other_photos={other: dict(first_div=1) for other in IMAGES if other != image},
                     blank=dict(rc=0, text="", first_div=0, exact=False))
                for image in IMAGES for _ in PROMPTS]

    def test_raw_scores_ignore_pass_flag(self):
        for passed in (True, False):
            scores = dict(passed=not passed, cases=self.raw_rows(passed))
            output = Mock()
            output.read_text.return_value = json.dumps(scores)
            with patch.object(vlm_route, "run_raw_suite", return_value=int(passed)):
                raw = vlm_route.raw_scores([output], {}, vlm_route.time.monotonic(), False)
            self.assertIs(raw["would_pass"], passed)
            self.assertIs(raw["passed"], passed)

    def test_malformed_raw_scores(self):
        rows = self.raw_rows(True)
        for cases in ([{}], [], rows[:-1], rows + rows[:1], [{}] * 9,
                      [dict(rows[0], full={}), *rows[1:]], [dict(rows[0], other_photos={}), *rows[1:]],
                      [{k: v for k, v in rows[0].items() if k != "blank"}, *rows[1:]]):
            report, output = {}, Mock()
            output.read_text.return_value = json.dumps(dict(passed=True, cases=cases))
            with self.subTest(cases=cases), patch.object(vlm_route, "run_raw_suite", return_value=0):
                vlm_route.raw_diagnostic(Mock(), report, [output], {}, False)
                self.assertEqual(report["image_raw"]["error"], "malformed raw suite scores")
                self.assertNotIn("would_pass", report["image_raw"])

    def test_raw_late_result(self):
        report, output = {}, Mock()
        output.read_text.return_value = json.dumps(dict(passed=True, cases=self.raw_rows(True)))
        env = {vlm_route.RAW_DEADLINE_ENV: "110.5"}
        with patch.object(vlm_route, "run_raw_suite", return_value=0) as run, \
                patch.object(vlm_route, "time", monotonic=Mock(side_effect=[20, 52, 52])):
            vlm_route.raw_diagnostic(Mock(), report, [output], env, True)
        run.assert_called_once_with([output], env, 50.5)
        self.assertEqual(report["image_raw"], dict(error="raw suite timed out", information_only=True, seconds=32))
        output.read_text.assert_not_called()

    def test_raw_write_failure_keeps_verdict(self):
        with tempfile.TemporaryDirectory() as temp:
            report = dict(output_dir=temp, status="converted_pass")
            convert.write_report(report)
            path = Path(temp) / "convert_report.json"
            original = path.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("cannot publish")):
                vlm_route.raw_diagnostic(convert, report, [], {}, True)
            self.assertIn("skipped", report["image_raw"]["error"])
            self.assertEqual(path.read_bytes(), original)

    def test_supervisor_does_not_accept_a_report_as_an_exit_code(self):
        import subprocess
        for size in (None, "512x512", "544x1216"):
            for timeout in (True, False):
                with self.subTest(size=size, timeout=timeout), tempfile.TemporaryDirectory() as temp:
                    def start(argv, env, **kwargs):
                        raw = dict(run_id=env[convert.CAPPED_CHILD_ENV], information_only=True)
                        convert.write_report(dict(output_dir=temp, model="different", status="converted_pass",
                                                  gate={"passed": False}, image_raw=raw))
                        proc = Mock()
                        proc.wait.side_effect = [subprocess.TimeoutExpired(argv, 6), -9] if timeout else [-9]
                        return proc

                    args = SimpleNamespace(model="test/qwen", max_minutes=0.1, image_size=size)
                    with patch.object(subprocess, "Popen", side_effect=start) as launch, patch.object(os, "killpg"):
                        self.assertEqual(convert.run_capped(args, Path(temp)), 3 if timeout else -9)
                    if timeout:
                        saved = json.loads((Path(temp) / "convert_report.json").read_text())
                        self.assertEqual(saved["status"], "failed")
                    env = launch.call_args.kwargs["env"].copy()
                    env.pop(convert.CAPPED_CHILD_ENV)
                    if size == "544x1216":
                        env.pop(vlm_route.RAW_DEADLINE_ENV)
                    self.assertEqual(env, dict(os.environ))
                    self.assertEqual(launch.call_args.args[0], [sys.executable, *sys.argv])

    def exercise_route(self, temp, size="544x1216", recipe="int8", cache=None, fixed_pass=True, raw_pass=True,
                       reference=None, max_minutes=None):
        import verify_lock
        from fixtures import IMAGES
        from PIL import Image

        ops = {"gather": [], "custom": [], "flex": []}
        revision = "a" * 40
        commit_date = "2026-01-01"
        envs = {}
        hashes = {}

        def child(argv, env=None, **kwargs):
            name = Path(argv[1]).name
            envs[name] = env
            if argv == ["cli", "--version"]:
                return SimpleNamespace(stdout="0.20.1")
            if name == "init":
                argv[-1].mkdir()
            elif name == "fixtures.py":
                argv[-1].mkdir()
                for image in IMAGES:
                    Image.new("RGB", (512, 512), "red").save(argv[-1] / image)
            elif name == "convert_qwen35_vision.py":
                argv[-1].mkdir()
                (argv[-1] / "result.json").write_text(json.dumps(
                    dict(ok=True, end2end_corr=1, enc_ops=ops, adp_ops=ops)))
            elif name == "vision_quant_ab.py":
                (argv[-1] / "quant_ab.json").write_text(json.dumps({"fp16/int8": dict.fromkeys(IMAGES, 1)}))
            elif name == "export_qwen35vl_decoder.py":
                argv[-1].mkdir()
            elif name == "build_qwen35vl_bundle.py":
                (Path(env["OUT_DIR"]) / env["OUT_NAME"]).touch()
                cv.bundle_identity.return_value = {"size": 0, "sha256": "abc", "system_metadata": {
                    "uuid": argv[-2], "creation_timestamp": commit_date}}
            elif name == "hf_oracle_gen.py":
                argv[-1].write_text("{}")
                if "TEXT_REFERENCE" in env:
                    Path(env["TEXT_REFERENCE"]).write_text("{}")
            elif name == "suite_gate_vl.py":
                directory = argv[argv.index("--fixtures") + 1]
                suites.append(directory)
                self.assertEqual(argv[3:-1], ["--backend", "cpu", "--litert-lm", "cli", "--full",
                                              Path(temp) / "hf_oracle_full.json", "--fixtures", directory,
                                              "--tokenizer", Path(temp), "--blank-control", "--out"])
                if len(suites) == 1:
                    hashes.update({n: convert.sha256_file(directory / n) for n in IMAGES})
                passed = fixed_pass if len(suites) == 1 else raw_pass
                if passed == "bad scores":
                    argv[-1].write_text('{"passed": true}')
                    return SimpleNamespace(returncode=0)
                if passed == "malformed":
                    argv[-1].write_text("{")
                    return SimpleNamespace(returncode=0)
                if passed in ("killed", "missing"):
                    return SimpleNamespace(returncode=-9 if passed == "killed" else 3)
                if passed is None:
                    raise OSError("raw process failed")
                cases = [{"text": str(passed)}] if len(suites) == 1 else self.raw_rows(passed)
                argv[-1].write_text(json.dumps({"passed": passed, "cases": cases}))
                return SimpleNamespace(returncode=int(not passed))
            elif name == convert.VERIFY.name:
                if reference:
                    import verify_quality as quality
                    supplied = argv[argv.index("--reference") + 1]
                    self.assertEqual(quality.reference_score(supplied)[0], 8)
                Path(argv[argv.index("--json") + 1]).write_text(json.dumps(
                    dict(passed=True, score=8, of=8, degenerate=False)))
            return SimpleNamespace(returncode=0)

        run_raw = vlm_route.run_raw_suite
        before_raw = {}
        output = io.StringIO()

        def raw(argv, env, deadline):
            out = Path(temp)
            before_raw.update(report=json.loads((out / "convert_report.json").read_text()),
                              verdict=output.getvalue(), gate=(out / "gate.json").read_bytes(),
                              lock=Path(report["lock"]).read_bytes(), scratch=argv[-1])
            if raw_pass == "slow":
                suites.append(argv[argv.index("--fixtures") + 1])
                return run_raw([sys.executable, "-c", "import time; time.sleep(10)"], env, deadline)
            return child(argv, env).returncode

        suites = []
        args = SimpleNamespace(recipe=recipe, model="test/qwen", smoke=False, no_gate=False,
                               reference=reference, check=False, image_size=size, cache=cache,
                               gate_script=None, min_correct=6, max_minutes=max_minutes)
        report = {"revision": revision, "output_dir": temp, "decisions": {"commit_date": commit_date}}
        cv = Mock(SOURCE_SUFFIXES=(".json",), sha256_file=convert.sha256_file,
                  lock_command=convert.lock_command, finish_conversion=convert.finish_conversion,
                  write_report=convert.write_report, write_lock=convert.write_lock, LOCK_VERSION=convert.LOCK_VERSION)
        cv.verify_source.return_value = []
        cv.converter_info.return_value = cv.host_info.return_value = {}
        cv.resolve_litert_lm_cli.return_value = "cli"
        checked = dict(engine="cli", backend="cpu", seconds=1, answer_head="ok", prompt="echo",
                       arithmetic=True, **{"pass": True})
        cv.pick_source_files.return_value = ["tokenizer.json", "model.safetensors"]
        cv.download_source.return_value = (Path(temp), True)
        cv.toolchain_info.return_value = dict(id="test", python="3", pinned_env=True, uv_lock_sha256="abc",
                                             packages={"litert-lm": "0.20.1"})
        cv.read_runtime_renders.return_value = {"live_three_turn": {"passed": True}}
        with patch.dict(os.environ, QWEN35_MROPE="0", CACHE="1", IMG_W="1", IMAGE_H="1"), \
                patch.object(vlm_route, "prepare_vlm_template", return_value=(JINJA, {})), \
                patch.object(vlm_route, "template_cases", return_value={}), \
                patch.object(vlm_route, "bundle_tokenizer", return_value="tokenizer"), \
                patch.object(vlm_route, "run_raw_suite", side_effect=raw), \
                patch.object(vlm_route, "run_child", side_effect=child), \
                patch.object(vlm_route.subprocess, "run", side_effect=child), \
                patch("check_bundle.check", return_value=checked), patch.object(sys, "stdout", output), \
                patch("vision_ops.op_hist", return_value=ops), self.assertRaises(SystemExit) as stop:
            vlm_route.run(cv, args, report, SimpleNamespace(siblings=[]), None, Path(temp),
                          {"model_type": "qwen3_5", "vision_config": {"depth": 12}})
        size = size or "512x512"
        self.assertIn("suite_gate_vl.py", envs)
        self.assertNotIn("POS1D", envs["hf_oracle_gen.py"])
        lock = json.loads(Path(report["lock"]).read_text())
        self.assertEqual(stop.exception.code, int(not fixed_pass))
        self.assertEqual(report["status"], "converted_pass" if fixed_pass else "converted_gate_failed")
        original = Path(envs["convert_qwen35_vision.py"]["FIXTURES"])
        self.assertEqual(original, Path(envs["vision_quant_ab.py"]["FIXTURES"]))
        self.assertEqual(Path(envs["hf_oracle_gen.py"]["FIXTURES"]), suites[0])
        gate = report["image_gate"]
        self.assertIs(gate["passed"], fixed_pass)
        if size == "512x512":
            self.assertFalse(before_raw)
            self.assertEqual(suites, [original])
            self.assertEqual(gate, {"passed": True, "cases": [{"text": "True"}]})
            self.assertNotIn("image_raw", report)
            self.assertFalse(list(Path(temp).glob("fixtures_*")))
            self.assertFalse((Path(temp) / "suite_cpu_raw.json").exists())
        else:
            derived = original.parent / f"fixtures_{size}"
            self.assertFalse(original.parent.exists())
            self.assertEqual(before_raw["scratch"].parent, original.parent)
            self.assertEqual(original.parent.parent, Path(temp))
            self.assertEqual(before_raw["gate"], (Path(temp) / "gate.json").read_bytes())
            self.assertEqual(before_raw["lock"], Path(report["lock"]).read_bytes())
            self.assertEqual(lock["gate"]["sha256"], convert.sha256_file(Path(temp) / "gate.json"))
            self.assertIn(report["status"] + ":", before_raw["verdict"])
            saved = json.loads((Path(temp) / "convert_report.json").read_text())
            saved.pop("image_raw")
            self.assertIn("check", saved)
            self.assertEqual(before_raw["report"], saved)
            self.assertEqual(suites, [derived, original])
            self.assertEqual(gate["comparison"], "fixed input size")
            self.assertEqual(gate["grid_thw"], [1, 76, 34])
            self.assertEqual(gate["merged_grid_hw"], [38, 17])
            self.assertEqual(gate["original_sha256"], lock["recipe"]["fixture_sha256"])
            self.assertEqual(gate["derived_sha256"], hashes)
            self.assertEqual(gate["bundle_sha256"], "abc")
            self.assertEqual(gate["reference_sha256"], convert.sha256_file(Path(temp) / "hf_oracle_full.json"))
            self.assertEqual(gate["runtime"], "0.20.1")
            self.assertIn("bicubic", gate["resizer"])
            raw = report["image_raw"]
            self.assertTrue(raw["information_only"])
            self.assertGreaterEqual(raw["seconds"], 0)
            self.assertEqual(json.loads((Path(temp) / "convert_report.json").read_text())["image_raw"], raw)
            if isinstance(raw_pass, str) or raw_pass is None:
                self.assertNotIn("would_pass", raw)
                errors = {None: "raw process failed", "killed": "signal 9", "missing": "exited 3",
                          "malformed": "JSONDecodeError", "slow": "timed out", "bad scores": "malformed"}
                self.assertIn(errors[raw_pass], raw["error"])
            else:
                self.assertIs(raw["would_pass"], raw_pass)
                self.assertEqual(raw["cases"], self.raw_rows(raw_pass))
        for script in ("convert_qwen35_vision.py", "vision_quant_ab.py", "export_qwen35vl_decoder.py"):
            self.assertEqual(envs[script]["QWEN35_MROPE"], "1")
            self.assertEqual(envs[script]["CACHE"], str(cache or 4096))
            self.assertEqual([envs[script][k] for k in ("IMG_W", "IMG_H")], size.split("x"))
        bundle = envs["build_qwen35vl_bundle.py"]
        self.assertEqual([bundle["IMAGE_W"], bundle["IMAGE_H"]], size.split("x"))
        self.assertEqual(bundle["CACHE"], str(cache or 4096))
        self.assertEqual(lock["recipe"]["export_kwargs"]["cache_length"], cache or 4096)
        self.assertEqual(lock["recipe"]["image_size"], size)
        command = convert.lock_command(args.model, revision, "vlm", recipe, cache=cache)
        if size != "512x512":
            command += " --image-size 544x1216"
            self.assertEqual(verify_lock.conversion_args(lock["command"])[-2:], ["--image-size", size])
        self.assertEqual(lock["command"], command)
        if cache:
            replay = verify_lock.conversion_args(command)
            self.assertEqual(replay[replay.index("--cache") + 1], str(cache))
        self.assertEqual(lock["recipe"]["mrope_sha256"], convert.sha256_file(vlm_route.SCRIPTS / "mrope.py"))
        self.assertEqual(lock["recipe"]["patch_sha256"], convert.sha256_file(vlm_route.PATCH))

    def test_unflagged_command_refuses_weight_only_before_fetch(self):
        revision = "a" * 40
        info = SimpleNamespace(sha=revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename="model.safetensors")], gated=False,
                               pipeline_tag="image-text-to-text")
        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", revision, "--recipe", "int8-wo", "--out", out]
            cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", return_value=json.dumps(cfg)) as metadata, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          return_value=SimpleNamespace(tensors={"model.visual.pos_embed.weight": None})), \
                    patch.object(convert, "download_source") as download, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, 2)
            metadata.assert_called_once_with("test/qwen", "config.json", revision)
            download.assert_not_called()
            report = json.loads((Path(out) / "convert_report.json").read_text())
            self.assertEqual(report["refusal"]["reason"], "vlm_recipe")


class DecoderRecipe(unittest.TestCase):
    def reach(self, family, recipe):
        """Run the route up to its choice of source files: the refusal's text, or None when the recipe passed."""
        def refuse(report, reason, detail, action):
            raise RuntimeError(f"{reason}: {detail}; {action}")

        class Reached(Exception):
            pass

        cv = SimpleNamespace(refuse=refuse, pick_source_files=unittest.mock.Mock(side_effect=Reached))
        with tempfile.TemporaryDirectory() as out:
            try:
                vlm_route.run(cv, SimpleNamespace(recipe=recipe), {"revision": "a" * 40, "decisions": {}},
                              SimpleNamespace(siblings=[]), None, Path(out),
                              {"model_type": family, "vision_config": {"depth": 12}})
            except Reached:
                return None
            except RuntimeError as e:
                return str(e)

    def test_int4_is_for_the_qwen_route_only(self):
        self.assertIsNone(self.reach("qwen3_5", "int8"))
        self.assertIsNone(self.reach("qwen3_5", "int4"))
        self.assertIsNone(self.reach("granite_docling", "int8"))
        self.assertIn("vlm_recipe", self.reach("granite_docling", "int4"))
        self.assertIn("use --recipe int8 or int4", self.reach("qwen3_5", "gpu"))


class PinnedWeightDispatch(unittest.TestCase):
    revision = "a" * 40
    shard = "model-00001-of-00001.safetensors"
    index = "model.safetensors.index.json"
    text_key = "model.language_model.embed_tokens.weight"
    image_key = "model.visual.patch_embed.proj.weight"

    def entry(self, files, metadata, *, options=(), headers=None, image=False, code=0):
        info = SimpleNamespace(sha=self.revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename=name) for name in files], gated=False)
        cfg = {"model_type": "qwen3_5", "vision_config": {"depth": 12}}
        documents = {"config.json": cfg, **metadata}

        def read(repo, filename, revision):
            self.assertEqual((repo, revision), ("test/qwen", self.revision))
            return json.dumps(documents[filename])

        def read_tensors(repo, filename, revision):
            return SimpleNamespace(tensors=headers[filename])

        with tempfile.TemporaryDirectory() as out:
            argv = ["convert.py", "test/qwen", "--revision", "moving-branch", "--out", out, "--check", *options]
            with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                    patch("huggingface_hub.HfApi.model_info", return_value=info), \
                    patch.object(convert, "hub_text", side_effect=read) as read_file, \
                    patch("huggingface_hub.HfApi.parse_safetensors_file_metadata",
                          side_effect=read_tensors) as read_header, \
                    patch.object(convert, "download_source") as download, \
                    patch.object(vlm_route, "run", return_value=0) as image_run, self.assertRaises(SystemExit) as stop:
                convert.main()
            self.assertEqual(stop.exception.code, code)
            self.assertEqual(image_run.called, image)
            self.assertEqual([c.args[1] for c in read_file.call_args_list], list(documents))
            self.assertCountEqual(read_header.call_args_list,
                                  [unittest.mock.call("test/qwen", f, revision=self.revision) for f in headers or {}])
            download.assert_not_called()
            return json.loads((Path(out) / "convert_report.json").read_text())

    def indexed(self, keys, **kwargs):
        return self.entry([self.index, self.shard], {self.index: {"weight_map": dict.fromkeys(keys, self.shard)}},
                          **kwargs)

    def test_auto_index_with_vision_selects_image(self):
        other_shard = "model-other.safetensors"
        text_shard = "model-text.safetensors"
        headers = {self.shard: {self.image_key, "model.visual.norm.weight"},
                   other_shard: {"visual.pos_embed.weight"}}
        weight_map = {key: shard for shard, keys in headers.items() for key in keys}
        weight_map[self.text_key] = text_shard
        self.entry([self.index, *headers, text_shard], {self.index: {"weight_map": weight_map}},
                   headers=headers, image=True)

    def test_stale_vision_index_stops_before_dispatch(self):
        # Even a real vision tensor cannot vouch for another key assigned to its shard.
        for actual_keys in ([self.text_key], [self.text_key, "visual.norm.weight"]):
            with self.subTest(actual_keys=actual_keys):
                report = self.indexed([*actual_keys, self.image_key], headers={self.shard: actual_keys}, code=2)
                failure = report["failure"]
                self.assertEqual(failure["stage"], "fetch")
                self.assertIn("inconsistent checkpoint", failure["line"])
                self.assertIn(self.shard, failure["line"])
                self.assertIn(self.image_key, failure["line"])

    def test_auto_index_without_vision_reports_text(self):
        report = self.indexed([self.text_key, "model.language_model.visualization.weight"])
        self.assertEqual(report["status"], "accepted")
        self.assertIn("no vision tensors", report["decisions"]["task_reason"])
        self.assertEqual(report["decisions"]["task"], "text")

    def test_image_size_requires_vision_weights_in_auto_mode(self):
        for size in ("32x32", "512x512"):
            report = self.indexed([self.text_key], options=["--image-size", size], code=2)
            self.assertIn("--image-size", report["refusal"]["detail"])
            self.assertIn("no vision tensors", report["refusal"]["detail"])
        self.indexed([self.image_key], headers={self.shard: [self.image_key]},
                     options=["--image-size", "32x32"], image=True)

    def test_granite_image_size_refused_before_download(self):
        from test_granite_docling_route import GraniteDoclingRoute
        names = ["config.json", "model.safetensors", "tokenizer.json"]
        info = SimpleNamespace(sha=self.revision, last_modified=datetime.datetime.now(datetime.timezone.utc),
                               siblings=[SimpleNamespace(rfilename=f) for f in names], gated=False)
        header = SimpleNamespace(tensors={self.text_key, "model.vision_model.embeddings.patch_embedding.weight"})
        for options in ([], ["--image-size", "32x32"], ["--image-size", "512x512"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as out:
                argv = ["convert.py", "test/granite", "--task", "vlm", "--out", out, "--check", *options]
                with patch.object(sys, "argv", argv), patch.object(convert, "_REPORT", None), \
                        patch("huggingface_hub.HfApi.model_info", return_value=info), \
                        patch.object(convert, "hub_text", return_value=json.dumps(GraniteDoclingRoute.config)), \
                        patch("huggingface_hub.HfApi.parse_safetensors_file_metadata", return_value=header), \
                        patch.object(convert, "download_source", return_value=(Path(out), True)) as download, \
                        patch.object(convert, "verify_source", return_value=[]), \
                        patch("granite_docling_route.prepare_template", return_value="dummy"), \
                        self.assertRaises(SystemExit) as stop:
                    convert.main()
                report = json.loads((Path(out) / "convert_report.json").read_text())
                if options:
                    self.assertEqual(stop.exception.code, 2)
                    self.assertIn("--image-size", report["refusal"]["detail"])
                    self.assertIn("granite_docling", report["refusal"]["detail"])
                    download.assert_not_called()
                else:
                    self.assertEqual(stop.exception.code, 0)
                    self.assertEqual(report["decisions"]["image_size"], 512)

    def test_bad_image_size_and_conflicts_stop_before_hub(self):
        import trelis_stream_route
        cases = [("test/m", args, size, "positive multiples of 32")
                 for args in ([], ["--task", "vlm"], ["--task", "text"])
                 for size in ("bad", "0x32", "33x64")]
        cases.extend(("test/m", args, "32x32", "Qwen3.5")
                     for args in (["--task", "text"], ["--task", "asr"], ["--curated"]))
        cases.append((trelis_stream_route.MODEL, ["--task", "vlm"], "32x32", "Qwen3.5"))
        for model, args, size, message in cases:
            argv = ["convert.py", model, "--check", *args, "--image-size", size]
            with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                    patch("huggingface_hub.HfApi.model_info") as hub, patch.object(sys, "stderr", io.StringIO()) as err, \
                    self.assertRaises(SystemExit) as stop:
                convert.main()
            hub.assert_not_called()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--image-size", err.getvalue().splitlines()[-1])
            self.assertIn(message, err.getvalue().splitlines()[-1])

    def test_forced_vlm_without_vision_refuses(self):
        report = self.indexed([self.text_key], options=["--task", "vlm"], code=2)
        self.assertIn("no vision tensors", report["refusal"]["detail"])

    def test_invalid_index_stops_before_dispatch(self):
        report = self.entry([self.index, self.shard], {self.index: {}}, code=2)
        self.assertIn("weight_map", report["failure"]["line"])

    def test_single_file_header_decides_route(self):
        for keys, image in [([self.text_key, self.image_key], True), ([self.text_key], False)]:
            with self.subTest(image=image):
                self.entry(["model.safetensors"], {}, headers={"model.safetensors": keys}, image=image)

    def test_forced_text_skips_weight_inspection(self):
        report = self.entry([self.index, self.shard], {}, options=["--task", "text"])
        self.assertEqual(report["status"], "accepted")

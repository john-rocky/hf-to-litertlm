"""The lock command pins the route for manual and verifier rebuilds."""
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import convert
import verify_lock


class LockCommand(unittest.TestCase):
    repo = "test/qwen"
    revision = "a" * 40

    def test_recorded_commands_pin_text_and_image(self):
        for task in ("text", "vlm"):
            with self.subTest(task=task):
                command = convert.lock_command(self.repo, self.revision, task, "int8")
                self.assertEqual(shlex.split(command), [
                    *shlex.split(convert.COMMAND), self.repo, "--revision", self.revision,
                    "--task", task, "--recipe", "int8",
                ])

    def replay(self, command, expected_options, *, recipe=None, task=None, changed_hash=None):
        lock = {"command": command, "source": {"repo": self.repo, "revision": self.revision},
                "recipe": recipe or {"id": "int8"}, "converter": {"sha256": "test"}, "toolchain": {},
                "bundle": {"file": "test.litertlm", "sha256": "fixture", "size": 4}}
        if task:
            lock.update(task=task, artifacts={"test.tflite": {"size": 4, "sha256": "fixture"}})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "qwen.lock.json"
            path.write_text(json.dumps(lock))

            def rebuild(argv):
                self.assertEqual(argv[:2], [sys.executable, str(convert.REPO_ROOT / "scripts/convert.py")])
                out = Path(argv[argv.index("--out") + 1])
                build_args = argv[2:]
                build_args.remove("--no-gate")
                i = build_args.index("--out")
                del build_args[i:i + 2]
                self.assertEqual(build_args[0], expected_options[0])
                self.assertCountEqual(zip(build_args[1::2], build_args[2::2], strict=True),
                                      zip(expected_options[1::2], expected_options[2::2], strict=True))
                rebuilt = json.loads(path.read_text())
                if changed_hash:
                    rebuilt["recipe"][changed_hash] = "changed"
                (out / path.name).write_text(json.dumps(rebuilt))
                return SimpleNamespace(returncode=0)

            result = Path(temp) / "verify.json"
            with patch.object(sys, "argv", ["verify_lock.py", str(path), "--json", str(result)]), \
                    patch.object(convert, "OUT_ROOT", Path(temp)), \
                    patch.object(convert, "toolchain_info", return_value={}), \
                    patch.object(convert, "converter_info", return_value=lock["converter"]), \
                    patch.object(verify_lock.subprocess, "run", side_effect=rebuild) as run:
                self.assertEqual(verify_lock.main(), 0)
                run.assert_called_once()
            return json.loads(result.read_text())

    def test_vlm_replays_cache_and_image_size(self):
        command = convert.lock_command(self.repo, self.revision, "vlm", "int8", cache=8192)
        args = [self.repo, "--revision", self.revision, "--task", "vlm", "--recipe", "int8",
                "--cache", "8192", "--image-size", "544x1216"]
        result = self.replay(command + " --image-size 544x1216", args,
                             recipe={"id": "int8", "image_size": "544x1216", "export_kwargs": {"cache_length": 8192}})
        self.assertEqual(result["verdict"], "MATCH")

    def test_vlm_recipe_hashes(self):
        command = convert.lock_command(self.repo, self.revision, "vlm", "int8")
        args = [self.repo, "--revision", self.revision, "--task", "vlm", "--recipe", "int8"]
        recipe = {"id": "int8", "patch_sha256": "patch", "mrope_sha256": "positions"}
        for key in ("patch_sha256", "mrope_sha256"):
            with self.subTest(key=key):
                result = self.replay(command, args, recipe=recipe, changed_hash=key)
                self.assertTrue(result["recipe_differs"])
                self.assertTrue(result[f"{key}_differs"])
                self.assertEqual(result["verdict"], "MATCH")  # same bundle bytes

    def test_verifier_uses_recorded_route_without_task_field(self):
        for launcher in ("uv run python scripts/convert.py", "hf-to-litertlm"):
            for task in ("text", "vlm"):
                with self.subTest(launcher=launcher, task=task):
                    args = [self.repo, "--revision", self.revision, "--task", task, "--recipe", "int8"]
                    self.replay(f"{launcher} {shlex.join(args)}", args)

    def test_granite_command_replays_both_topk_modes(self):
        for mode in ("native", "exact"):
            command = convert.lock_command(self.repo, self.revision, "text", "gpu", granite_topk=mode)
            self.replay(command, [self.repo, "--revision", self.revision, "--task", "text", "--recipe", "gpu",
                                  "--granite-topk", mode], recipe={"id": "gpu", "granite_topk": mode})

    def test_parler_replays_original_limit_and_recorded_lengths(self):
        command = convert.lock_command(self.repo, self.revision, "parler-tts", "float32")
        args = [self.repo, "--revision", self.revision, "--task", "parler-tts", "--recipe", "float32"]
        for limit in (None, 96, 896):
            with self.subTest(limit=limit):
                recorded = f"{command} --parler-max-length {limit}" if limit else command
                self.replay(recorded, [*args, "--parler-max-length", str(limit or 96)], task="parler-tts")

    def test_overtone_replays_artifacts(self):
        args = [self.repo, "--revision", self.revision, "--task", "overtone", "--recipe", "float32"]
        self.replay(convert.lock_command(self.repo, self.revision, "overtone", "float32"),
                    args, recipe={"id": "float32"}, task="overtone")

    def test_legacy_command_replays_text(self):
        args = [self.repo, "--revision", self.revision, "--recipe", "int8"]
        self.replay(f"uv run python scripts/convert.py {shlex.join(args)}", [*args, "--task", "text"])

    def test_legacy_tts_voice_reaches_rebuild_as_one_argument(self):
        args = [self.repo, "--revision", self.revision, "--task", "tts"]
        for launcher in (convert.REPO_COMMAND, convert.PACKAGE_COMMAND):
            for voice, recipe in [("North Wind", []), ("O'Brien  West", ["--recipe", "int8"]),
                                  ("Voice --recipe int8", []), ("'North Wind'", [])]:
                with self.subTest(launcher=launcher, voice=voice):
                    options = [*args, "--voice", voice, *recipe]
                    self.replay(" ".join([launcher, *options]), options,
                                recipe={"id": "int8" if recipe else "int4", "merge": {"voice": voice}})

    def test_tts_voice_without_merge_metadata(self):
        args = [self.repo, "--revision", self.revision, "--task", "tts", "--voice", "North Wind"]
        for command in (" ".join(args), shlex.join(args)):
            with self.subTest(command=command):
                self.replay(f"{convert.PACKAGE_COMMAND} {command}", args, recipe={"id": "int4"})

    def rebuild_verdict(self, status, code):
        lock = {"command": convert.lock_command(self.repo, self.revision, "text", "int8"),
                "source": {"repo": self.repo, "revision": self.revision}, "recipe": {"id": "int8"},
                "converter": {"sha256": "test"}, "toolchain": {}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "qwen.lock.json"
            result = Path(temp) / "verify.json"
            path.write_text(json.dumps(lock))

            def rebuild(argv):
                if status is not None:
                    out = Path(argv[argv.index("--out") + 1])
                    (out / "convert_report.json").write_text(json.dumps({"status": status}))
                return SimpleNamespace(returncode=code)

            with patch.object(sys, "argv", ["verify_lock.py", str(path), "--json", str(result)]), \
                    patch.object(convert, "OUT_ROOT", Path(temp)), \
                    patch.object(convert, "toolchain_info", return_value={}), \
                    patch.object(convert, "converter_info", return_value=lock["converter"]), \
                    patch.object(verify_lock.subprocess, "run", side_effect=rebuild):
                exit_code = verify_lock.main()
            return exit_code, json.loads(result.read_text())["verdict"]

    def test_a_lock_named_by_recipe_is_found_in_the_rebuild(self):
        import contextlib
        import io

        lock = {"command": convert.lock_command(self.repo, self.revision, "vlm", "int4"),
                "source": {"repo": self.repo, "revision": self.revision}, "recipe": {"id": "int4"},
                "converter": {"sha256": "test"}, "toolchain": {}}
        for inside, found in ((True, True), (False, False)):
            with self.subTest(inside=inside), tempfile.TemporaryDirectory() as temp, \
                    tempfile.TemporaryDirectory() as elsewhere:
                path = Path(temp) / "qwen-VL_int4.lock.json"
                path.write_text(json.dumps(lock))

                def rebuild(argv):
                    out = Path(argv[argv.index("--out") + 1])
                    named = (out if inside else Path(elsewhere)) / "qwen-VL_int4.lock.json"
                    named.write_text(json.dumps(lock))
                    (out / "convert_report.json").write_text(json.dumps({"status": "converted_pass", "lock": str(named)}))
                    return SimpleNamespace(returncode=0)

                shown = io.StringIO()
                with patch.object(sys, "argv", ["verify_lock.py", str(path), "--json", str(Path(temp) / "v.json")]), \
                        patch.object(convert, "OUT_ROOT", Path(temp)), \
                        patch.object(convert, "toolchain_info", return_value={}), \
                        patch.object(convert, "converter_info", return_value=lock["converter"]), \
                        patch.object(verify_lock.subprocess, "run", side_effect=rebuild), \
                        contextlib.redirect_stdout(shown), contextlib.suppress(Exception, SystemExit):
                    verify_lock.main()
                self.assertEqual("FAIL rebuild" not in shown.getvalue(), found, shown.getvalue()[-300:])

    def test_rate_limit_during_rebuild_preserves_exit_75(self):
        self.assertEqual(self.rebuild_verdict("rate_limited", 75), (75, "rate_limited"))

    def test_rebuild_verdict_comes_from_the_report(self):
        for status, code, expected in (("failed", 75, (1, "FAIL")), (None, 75, (1, "FAIL")),
                                       ("rate_limited", 3, (75, "rate_limited"))):
            with self.subTest(status=status, code=code):
                self.assertEqual(self.rebuild_verdict(status, code), expected)

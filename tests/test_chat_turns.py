"""Exercise the live chat check without loading model weights."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chat_turns
import convert
import vlm_route


class Reply(str):
    def __new__(cls, text="", channels=None):
        reply = super().__new__(cls, text)
        reply.channels = channels or {}
        return reply


class Conversation:
    def __init__(self, replies, missing_question=False):
        self.replies = iter(replies)
        self.events = []
        self.missing_question = missing_question

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def render_message_to_string(self, question):
        self.events.append(("render", question))
        return "" if self.missing_question else f"user: {question}\nassistant: "

    def send_message(self, question):
        self.events.append(("send", question))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class ChatTurns(unittest.TestCase):
    def check_chat(self, replies, *, context=4096, missing_question=False, errors_only=False, max_tokens=64):
        conversation = Conversation(replies, missing_question)
        fake = SimpleNamespace(Backend=SimpleNamespace(CPU=lambda: "cpu"), SamplerConfig=dict)
        with patch.object(chat_turns, "packed_llm_metadata", return_value=SimpleNamespace(
                jinja_prompt_template="template", max_num_tokens=context)), \
                patch.dict(sys.modules, litert_lm=fake), patch.object(fake, "Engine", create=True) as engine:
            engine.return_value.__enter__.return_value.create_conversation.return_value = conversation
            result = chat_turns.check_bundle(Path("test.litertlm"), max_tokens, errors_only=errors_only)
        engine.assert_called_once()
        self.assertEqual(engine.call_args.args, ("test.litertlm",))
        self.assertEqual(engine.call_args.kwargs["backend"], "cpu")
        self.assertFalse(Path(engine.call_args.kwargs["cache_dir"]).exists())
        engine.return_value.__enter__.return_value.create_conversation.assert_called_once_with(
            max_output_tokens=result["max_output_tokens"], sampler_config={"top_k": 1, "temperature": 0.0})
        return result, conversation.events

    def test_one_conversation_checks_all_three_turns_in_order(self):
        result, events = self.check_chat([Reply("Paris"), Reply("Osaka"), Reply("France")])
        self.assertTrue(result["passed"])
        self.assertEqual(events, [(op, question) for question, _ in chat_turns.QUESTIONS
                                  for op in ("render", "send")])
        self.assertEqual([turn["mentions_expected_answer"] for turn in result["turns"]], [True, False, True])
        for turn in result["turns"]:
            self.assertEqual(turn["render"], f"user: {turn['question']}\nassistant: ")
            self.assertGreaterEqual(turn["seconds"], 0)
            self.assertIsNone(turn["error"])

    def test_runtime_errors_name_the_turn_and_keep_only_the_first_line(self):
        for number in (2, 3):
            replies = [Reply("answer")] * (number - 1) + [RuntimeError("bad prefix\nwhole history")]
            with self.subTest(number=number):
                result, _ = self.check_chat(replies)
                self.assertFalse(result["passed"])
                self.assertEqual((result["failed_turn"], result["error"]), (number, "bad prefix"))
                self.assertEqual(len(result["turns"]), number)

    def test_empty_reply_fails_and_channel_only_reply_passes(self):
        result, _ = self.check_chat([Reply("answer"), Reply(" "), Reply("answer")])
        self.assertFalse(result["passed"])
        self.assertEqual(result["failed_turn"], 2)
        self.assertIn("no text or channel content", result["turns"][1]["error"])
        result, _ = self.check_chat([Reply(channels={"thought": "Still thinking"})] * 3)
        self.assertTrue(result["passed"])
        self.assertEqual((result["turns"][-1]["text"], result["turns"][-1]["channels"]),
                         ("", {"thought": "Still thinking"}))

    def test_missing_question_fails_unless_it_is_a_base_model(self):
        result, _ = self.check_chat([Reply("something")] * 3, missing_question=True)
        self.assertFalse(result["passed"])
        self.assertIn("missing the question", result["error"])
        result, events = self.check_chat([Reply()] * 3, missing_question=True, errors_only=True)
        self.assertTrue(result["passed"])
        self.assertEqual(len(events), 6)
        result, _ = self.check_chat([Reply(), Reply(), RuntimeError("inference error")], errors_only=True)
        self.assertEqual((result["passed"], result["failed_turn"]), (False, 3))

    def test_cap_leaves_room_for_prompts_and_full_context_is_reported(self):
        result, _ = self.check_chat([Reply("x")] * 3, context=128)
        self.assertEqual((result["passed"], result["max_output_tokens"]), (True, 10))
        result, _ = self.check_chat([Reply("x")] * 3, max_tokens=1)
        self.assertEqual((result["passed"], result["max_output_tokens"]), (True, 1))
        result, _ = self.check_chat(
            [Reply("x"), RuntimeError("INTERNAL: Max number of tokens reached, context window out of bounds")],
            context=128)
        self.assertIsNone(result["passed"])
        self.assertIn("context full at turn 2", result["skipped"])
        self.assertIn("out of bounds", result["turns"][1]["error"])

    def test_legacy_exception_uses_native_diagnostic(self):
        conv = Conversation([])

        def send(_):
            os.write(2, f"E0000 native] Failed to send message: INTERNAL: {chat_turns.PREFIX_ERROR}.\n".encode())
            raise RuntimeError("litert_lm_conversation_send_message failed")

        conv.send_message = send
        with self.assertRaisesRegex(RuntimeError, chat_turns.PREFIX_ERROR):
            chat_turns.run_turn(conv, {"question": "And the capital of Japan?"})

    def test_no_template_needs_no_runtime(self):
        for metadata in (None, SimpleNamespace(jinja_prompt_template="")):
            with patch.object(chat_turns, "packed_llm_metadata", return_value=metadata), \
                    patch.dict(sys.modules, litert_lm=None):
                result = chat_turns.check_bundle(Path("test.litertlm"))
            self.assertEqual(result, chat_turns.skipped("bundle has no Jinja chat template"))

    def test_missing_runtime_package_fails(self):
        with patch.object(chat_turns, "packed_llm_metadata",
                          return_value=SimpleNamespace(jinja_prompt_template="template")), \
                patch.dict(sys.modules, litert_lm=None), tempfile.TemporaryDirectory() as out:
            path = Path(out) / "chat.json"
            with patch.object(sys, "argv", ["chat_turns.py", "test.litertlm", "--json", str(path)]):
                self.assertEqual(chat_turns.main(), 1)
            result = json.loads(path.read_text())
            self.assertFalse(result["passed"])
            self.assertIn("ModuleNotFoundError", result["error"])
            self.assertIn("litert_lm", result["error"])

    def test_child_crash_and_timeout_fail(self):
        proc = subprocess.CompletedProcess([], -signal.SIGSEGV, "", "runtime diagnostic\n")
        with patch.object(subprocess, "run", return_value=proc) as run:
            result = chat_turns.check_in_child(Path("test.litertlm"), errors_only=True)
        self.assertFalse(result["passed"])
        self.assertIn(signal.strsignal(signal.SIGSEGV), result["error"])
        self.assertIn("runtime diagnostic", result["error"])
        cmd, = run.call_args.args
        self.assertEqual(cmd, [sys.executable, str(Path(chat_turns.__file__).resolve()),
                               "test.litertlm", "--errors-only"])
        self.assertEqual(run.call_args.kwargs["timeout"], chat_turns.TIMEOUT)
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd, chat_turns.TIMEOUT)):
            result = chat_turns.check_in_child(Path("test.litertlm"))
        self.assertFalse(result["passed"])
        self.assertIn("timed out", result["error"])

    def test_fake_runtime_crash_cannot_return_a_pass(self):
        with tempfile.TemporaryDirectory() as out:
            folder = Path(out)
            (folder / "litert_lm.py").write_text(
                "import os\n"
                "from types import SimpleNamespace\n"
                "Backend = SimpleNamespace(CPU=lambda: 'cpu')\n"
                "def Engine(*args, **kwargs):\n"
                "    os.write(2, b'fake engine crashed\\n')\n"
                "    os._exit(23)\n"
            )
            driver = folder / "driver.py"
            driver.write_text(
                "import chat_turns\n"
                "from types import SimpleNamespace\n"
                "chat_turns.packed_llm_metadata = lambda bundle: SimpleNamespace(jinja_prompt_template='chat')\n"
                "raise SystemExit(chat_turns.main())\n"
            )
            path = str(Path(chat_turns.__file__).resolve().parent)
            with patch.object(chat_turns, "__file__", str(driver)), patch.dict(os.environ, PYTHONPATH=path):
                result = chat_turns.check_in_child(Path("test.litertlm"))
        self.assertFalse(result["passed"])
        self.assertIn("exit 23", result["error"])
        self.assertIn("fake engine crashed", result["error"])

    def test_vlm_packed_renders_runs_three_live_turns(self):
        conversation = Conversation([Reply("x"), Reply(channels={"thought": "Tokyo"}), Reply("France")])
        fake = SimpleNamespace(Backend=SimpleNamespace(CPU=lambda: "cpu"), SamplerConfig=dict)
        cases = {"text": (["test prompt"], True)}
        with patch.dict(sys.modules, litert_lm=fake), patch.object(fake, "Engine", create=True) as engine, \
                patch.object(vlm_route, "template_cases", return_value=cases), \
                patch.object(vlm_route, "packed_llm_metadata", return_value=SimpleNamespace(max_num_tokens=4096)):
            create = engine.return_value.__enter__.return_value.create_conversation
            create.side_effect = [Conversation([]), conversation]
            result = vlm_route.packed_renders("test.litertlm", "photo.jpg")
        self.assertIn("test prompt", result["text"])
        self.assertTrue(result["live_three_turn"]["passed"])
        self.assertEqual(len(conversation.events), 6)


class ConversionChatTurns(unittest.TestCase):
    def finish(self, *, chat=None, gate_passed=True, echo_passed=True, custom=False, base=False,
               family=False, no_gate=False, smoke=False, task="text"):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            bundle = out / "model.litertlm"
            bundle.touch()
            args = SimpleNamespace(no_gate=no_gate, smoke=smoke, gate_script="custom.py" if custom else None,
                                   min_correct=6, reference=None, model="org/model")
            report = {"output_dir": temp, "bundle_bytes": 0, "decisions": {"params": 1, "task": task}}
            lock_path = out / "lock.json"
            lock = None if family else {}
            events = []

            def gate(cmd, **_):
                events.append("gate")
                if "--json" in cmd:
                    result = {"passed": gate_passed, "score": 8, "of": 8, "degenerate": False}
                    if base:
                        result["kind"] = "continuation"
                    Path(cmd[cmd.index("--json") + 1]).write_text(json.dumps(result))
                return subprocess.CompletedProcess(cmd, int(not gate_passed))

            def echo(*_, **__):
                events.append("echo")
                result = dict.fromkeys(("engine", "backend", "seconds", "prompt", "answer_head", "arithmetic"))
                result["pass"] = echo_passed
                return result

            def live(path, *, errors_only):
                events.append("chat")
                self.assertEqual(path, bundle)
                self.assertEqual(errors_only, base)
                return chat if chat is not None else {"passed": True, "turns": [{}] * 3}

            report.update(model="org/model", revision="pinned")
            with patch.object(convert, "resolve_litert_lm_cli", return_value=None), \
                    patch.object(convert, "source_reference", return_value=None), \
                    patch.object(convert, "converter_info", return_value={"repo_commit": "pinned"}), \
                    patch.object(subprocess, "run", side_effect=gate), \
                    patch("check_bundle.check", side_effect=echo), \
                    patch.object(convert, "check_chat_turns", side_effect=live):
                with self.assertRaises(SystemExit) as stopped:
                    convert.finish_conversion(args, report, out, bundle, lock, lock_path,
                                              continuation_source=out if base else None)
            saved = json.loads((out / "convert_report.json").read_text())
            self.assertEqual(saved["chat_turns"], report["chat_turns"])
            return stopped.exception.code, saved, lock, events

    def test_stock_and_family_custom_gate_check_after_echo(self):
        for family, custom in ((False, False), (True, True)):
            with self.subTest(family=family, custom=custom):
                code, report, lock, events = self.finish(family=family, custom=custom)
                self.assertEqual((code, report["status"]), (0, "converted_pass"))
                self.assertEqual(events, ["gate", "echo", "chat"])
                if lock is not None:
                    self.assertNotIn("chat_turns", lock["check"])

    def test_continuation_uses_errors_only_mode(self):
        code, report, _, events = self.finish(base=True)
        self.assertEqual((code, report["status"], events), (0, "converted_pass", ["gate", "chat"]))

    def test_failure_line_identifies_a_prefix_error(self):
        chat = {"passed": False, "turns": [{}, {}], "failed_turn": 2, "error": chat_turns.PREFIX_ERROR}
        code, report, _, _ = self.finish(chat=chat)
        self.assertEqual((code, report["status"]), (1, "converted_check_failed"))
        self.assertEqual(report["failure"]["line"],
                         f"FAIL generate: turn 2 of a three-turn chat: {chat_turns.PREFIX_ERROR} -> next: "
                         "the chat template renders an earlier reply another way than when it was the latest one; "
                         "see tools/chat_template_prefix/README.md")
        chat["error"] = "runtime refused the input"
        _, report, _, _ = self.finish(chat=chat)
        self.assertIn("runtime refused the input", report["failure"]["line"])
        self.assertNotIn("chat_template_prefix", report["failure"]["hint"])

    def test_skips_non_chat_tasks_and_preserves_earlier_verdicts(self):
        for options, reason in (({"no_gate": True}, "--no-gate"), ({"smoke": True}, "--smoke"),
                                ({"gate_passed": False}, "an earlier gate failed"),
                                ({"gate_passed": False, "custom": True}, "an earlier gate failed"),
                                ({"echo_passed": False}, "the echo check failed"),
                                *[({"task": task}, f"task {task} does not use the text chat check")
                                  for task in ("vlm", "asr", "embedding", "encoder")]):
            with self.subTest(options=options):
                _, report, _, events = self.finish(**options)
                self.assertNotIn("chat", events)
                self.assertEqual(report["chat_turns"]["skipped"], reason)
        code, report, _, _ = self.finish(chat=chat_turns.skipped("bundle has no Jinja chat template"))
        self.assertEqual((code, report["chat_turns"]["skipped"]), (0, "bundle has no Jinja chat template"))

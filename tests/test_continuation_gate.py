"""The base gate checks raw inputs and takes the place of both chat checks."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_bundle
import source_reference as sr
import verify_continuation as vc

PARAGRAPH = dict(tokens=9, perplexity=8.0, bits_per_byte=1.0, max_bits_per_byte=2.0, unreadable=False)


class SentencePieceGate(unittest.TestCase):
    PROMPT = "def fibonacci(n):\n    if n <= 1:"
    REPLY = "\n    if n:\n    if n"

    def setUp(self):
        from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2 as pb
        from transformers import AutoTokenizer

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.snap = Path(temp.name)
        model = pb.ModelProto()
        model.trainer_spec.model_type = pb.TrainerSpec.BPE
        model.normalizer_spec.name = "identity"
        model.normalizer_spec.remove_extra_whitespaces = False
        piece = pb.ModelProto.SentencePiece
        model.pieces.add(piece="<unk>", type=piece.UNKNOWN)
        for special in ("<s>", "</s>"):
            model.pieces.add(piece=special, type=piece.CONTROL)
        # SentencePiece uses scores; the rebuilt BPE uses ID order, merging the spaces before 'if'.
        for spelling, score in (("▁▁", -3), ("▁▁▁", -4), ("▁▁▁▁", -5), ("▁if", -2), ("if", -1)):
            model.pieces.add(piece=spelling, score=score)
        for char in "▁\nabcdefghijklmnopqrstuvwxyz()<=1:":
            model.pieces.add(piece=char, score=-6)
        path = self.snap / "tokenizer.model"
        path.write_bytes(model.SerializeToString())
        (self.snap / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (self.snap / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "LlamaTokenizer"}))
        self.native = SentencePieceProcessor(model_file=str(path))
        self.tok = AutoTokenizer.from_pretrained(self.snap)

    def test_gate_uses_native_ids_for_the_model_replies_restarts_and_measured_rows(self):
        import litert_lm
        import torch

        start = [self.native.bos_id()]
        prompt_ids = start + self.native.encode(self.PROMPT)
        rebuilt_ids = start + self.tok.encode(self.PROMPT, add_special_tokens=False)
        self.assertNotEqual(prompt_ids, rebuilt_ids)
        full = start + self.native.encode(self.PROMPT + self.REPLY)
        new = full[len(prompt_ids):]
        stop = [self.native.eos_id()]
        reference = self.snap / "measured.json"
        row = dict(prompt=self.PROMPT, source_prompt_ids=prompt_ids, source_text=self.REPLY, source_generated_ids=new)
        reference.write_text(json.dumps(dict(prompts=[row], stop=stop, new_tokens=vc.NEW_TOKENS)))

        def source_generate(input_ids, attention_mask, max_new_tokens):
            self.assertEqual(input_ids.tolist(), [prompt_ids])
            self.assertEqual(max_new_tokens, vc.NEW_TOKENS)
            return torch.tensor([full[:len(prompt_ids) + max_new_tokens]])

        engine = SimpleNamespace(bos_token_id=start[0])
        model = SimpleNamespace(generate=source_generate)
        with patch.object(vc, "OPENINGS", (self.PROMPT,)), patch.object(vc, "MIN_PROMPTS", 1), \
                patch.object(litert_lm, "Engine", return_value=nullcontext(engine)), \
                patch.object(vc, "packs_sentencepiece", return_value=True), \
                patch.object(vc.source_text, "measure", return_value=PARAGRAPH), \
                patch.object(vc, "load_model", return_value=model) as load:
            for ref in (None, reference):
                for bad_ids, bad_count in ((False, False), (True, False), (False, True)):
                    with self.subTest(measured=bool(ref), bad_ids=bad_ids, bad_count=bad_count):
                        def generate(engine, text, budget):
                            ids = start + self.native.encode(text)
                            self.assertEqual(ids, full[:len(ids)])
                            rest = self.tok.decode(full[len(ids):len(ids) + budget])
                            return dict(text=text, bundle_prompt_ids=rebuilt_ids if bad_ids and text == self.PROMPT
                                        else ids, prefilled=len(ids) + bad_count, bundle_text=rest)

                        load.reset_mock()
                        with patch.object(vc, "generate", side_effect=generate):
                            result = vc.check("test.litertlm", self.snap, ref)
                        self.assertEqual(load.call_count, int(ref is None))
                        self.assertEqual(result["score"], 1)
                        self.assertEqual(result.get("source_paragraph"), None if ref else PARAGRAPH)
                        self.assertEqual(result["inputs_match"], not (bad_ids or bad_count))
                        self.assertEqual(result["passed"], not (bad_ids or bad_count))
                        checks = result["prompts"][0]["checks"]
                        self.assertEqual(checks[0]["source_reply_ids"], new)
                        self.assertEqual(checks[0]["bundle_reply_ids"], new)
                        self.assertEqual([(r["offset"], r["source_prompt_ids"]) for r in checks],
                                         [(offset, prompt_ids + new[:offset]) for offset in vc.OFFSETS])

    def test_added_and_special_tokens_keep_transformers_encoding(self):
        from tokenizers import AddedToken, normalizers

        sp = sr.rebuilt_sentencepiece(self.snap, self.tok)
        self.assertIsNotNone(sp)
        self.tok.add_tokens([AddedToken("tag", normalized=True, lstrip=True, rstrip=True)])
        self.tok.backend_tokenizer.normalizer = normalizers.Lowercase()
        for text, spelling in ((self.PROMPT + " </s>", "</s>"), (self.PROMPT + "   TAG ", "tag")):
            with self.subTest(spelling=spelling):
                ids = self.tok.encode(text, add_special_tokens=False)
                self.assertIn(self.tok.convert_tokens_to_ids(spelling), ids)
                self.assertNotEqual(ids, self.native.encode(text))
                self.assertEqual(sr.encode_text(self.tok, text, sp), ids)
        self.assertEqual(sr.encode_text(self.tok, self.PROMPT, sp), self.native.encode(self.PROMPT))

    def test_rendered_chat_needs_its_literal_control_tokens(self):
        shown = [{"role": "user", "content": self.PROMPT}]
        self.tok.chat_template = "{{ messages[0].content }}"
        self.assertNotEqual(sr.prompt_ids(self.tok, shown), self.native.encode(self.PROMPT))
        self.tok.chat_template += "{{ eos_token }}"
        rendered = self.tok.apply_chat_template(shown, tokenize=False, add_generation_prompt=True)
        ids = sr.prompt_ids(self.tok, shown)
        self.assertIn(self.tok.eos_token_id, ids)
        self.assertNotIn(self.tok.eos_token_id, self.native.encode(rendered))

    def test_fast_serialization_takes_precedence_over_the_model_file(self):
        from transformers import AutoTokenizer

        self.tok.save_pretrained(self.snap)
        path = self.snap / "tokenizer.json"
        for filename in (path.name, "tokenizer.5.0.0.json"):
            if filename != path.name:
                path.rename(self.snap / filename)
                cfg = self.snap / "tokenizer_config.json"
                config = json.loads(cfg.read_text())
                cfg.write_text(json.dumps(dict(config, fast_tokenizer_files=[filename])))
            with self.subTest(filename=filename):
                tok = AutoTokenizer.from_pretrained(self.snap)
                self.assertIsNone(sr.rebuilt_sentencepiece(self.snap, tok))
                self.assertEqual(sr.encode_text(tok, self.PROMPT), self.tok.encode(self.PROMPT, add_special_tokens=False))

    def test_a_model_file_that_encodes_plain_text_differently_is_not_the_reference(self):
        from transformers import AutoTokenizer

        self.assertIsNotNone(sr.rebuilt_sentencepiece(self.snap, self.tok))
        cfg = self.snap / "tokenizer_config.json"
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()), add_prefix_space=False)))
        tok = AutoTokenizer.from_pretrained(self.snap)
        self.assertNotEqual(tok.encode("if", add_special_tokens=False), self.native.encode("if"))
        self.assertIsNone(sr.rebuilt_sentencepiece(self.snap, tok))

    def test_a_bundle_with_tokenizer_json_is_compared_with_transformers(self):
        import litert_lm

        ids = self.tok.encode(self.PROMPT, add_special_tokens=False)
        seen, rows = [], [dict(input_match=True, matched=True) for _ in vc.OPENINGS]
        with patch.object(litert_lm, "Engine", return_value=nullcontext(SimpleNamespace(bos_token_id=None))), \
                patch.object(vc, "generate", return_value={}), patch.object(vc, "check_prompt"), \
                patch.object(vc, "references", side_effect=lambda snap, tok, start, sp: seen.append(sp) or (rows, [], PARAGRAPH)):
            for packed in (False, True):
                with patch.object(vc, "packs_sentencepiece", return_value=packed):
                    vc.check("test.litertlm", self.snap)
        self.assertIsNone(seen[0])
        self.assertEqual(sr.encode_text(self.tok, self.PROMPT, seen[0]), ids)
        self.assertIsNotNone(seen[1])

    def test_skips_a_tokenizer_with_a_different_vocab_file(self):
        other = self.snap / "other.model"
        other.write_bytes((self.snap / "tokenizer.model").read_bytes())
        self.tok.vocab_file = str(other)
        self.assertIsNone(sr.rebuilt_sentencepiece(self.snap, self.tok))


class ContinuationGate(unittest.TestCase):
    def test_reply_agreement_cannot_hide_a_different_input(self):
        tok = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()), decode=bytes)
        actual = dict(bundle_prompt_ids=[1, 12], prefilled=2, bundle_text="abc")
        for ids, count, same in (([1, 12], 2, True), ([1, 13], 2, False), ([1, 12], 3, False)):
            with self.subTest(ids=ids, count=count):
                result = vc.compare(dict(actual, prefilled=count), tok, ids, "abd")
                self.assertEqual(result["common_prefix"], 2)
                self.assertEqual(result["input_match"], same)

    def test_restart_credit_requires_a_nonblank_initial_reply(self):
        tok = SimpleNamespace(encode=lambda text, **kw: list(text.encode()),
                              decode=lambda ids, **kw: bytes(ids).decode())
        expected = "\n    if n <= "
        ids = tok.encode("code:")

        def result(text, reply):
            return dict(text=text, bundle_text=reply, bundle_prompt_ids=tok.encode(text),
                        prefilled=len(tok.encode(text)))

        def restart(engine, text, budget):
            offset = len(text) - len("code:")
            return result(text, expected[offset:offset + budget])

        for raw, matched in (("\t\n   ", False), ("", False), ("\n    return", True)):
            with self.subTest(raw=raw), patch.object(vc, "generate", side_effect=restart):
                row = dict(prompt="code:", source_prompt_ids=ids, source_text=expected,
                           source_generated_ids=tok.encode(expected))
                vc.check_prompt(None, tok, row, [], [], result("code:", raw))
                self.assertGreaterEqual(row["credit"], vc.MIN_CREDIT)
                self.assertEqual(row["matched"], matched)
                self.assertEqual(row["checks"][0]["bundle_text"], raw)

    def test_exit_uses_the_continuations_and_requires_a_fresh_verdict(self):
        import convert

        args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6)
        for writes_result in (True, False):
            with self.subTest(writes_result=writes_result), TemporaryDirectory() as temp:
                out = Path(temp)
                bundle, source = out / "model.litertlm", out / "snapshot"
                report = dict(output_dir=temp, revision="pinned", bundle_bytes=0,
                              decisions={"params": convert.SOURCE_REFERENCE_UNCONDITIONAL_PARAMS})
                bundle.touch()
                gate_json = out / "gate.json"
                gate_json.write_text('{"passed": true}')

                def run(cmd, **kwargs):
                    self.assertEqual(Path(cmd[1]).name, "verify_continuation.py")
                    self.assertEqual(cmd[2:-1], [str(bundle), str(source), "--revision", "pinned", "--json"])
                    if writes_result:
                        Path(cmd[-1]).write_text(json.dumps(dict(kind="continuation", passed=True, prompts=[])))
                    return subprocess.CompletedProcess(cmd, 0)

                lock = {}
                with patch.object(subprocess, "run", side_effect=run), patch.object(check_bundle, "check") as echo, \
                        patch.object(convert, "check_chat_turns", return_value=convert.skip_chat_turns("no template")):
                    with self.assertRaises(SystemExit) as stopped:
                        convert.finish_conversion(args, report, out, bundle, lock, out / "lock.json",
                                                  continuation_source=source)
                echo.assert_not_called()
                self.assertEqual(stopped.exception.code, 0 if writes_result else 1)
                self.assertEqual(report["check"]["pass"], writes_result)
                self.assertEqual(lock["check"], report["check"])
                self.assertEqual(gate_json.exists(), writes_result)
                saved = json.loads((out / "lock.json").read_text())
                if writes_result:
                    self.assertEqual(saved.pop("gate"), {"file": gate_json.name,
                                                         "sha256": hashlib.sha256(gate_json.read_bytes()).hexdigest()})
                self.assertEqual(saved, {"check": report["check"]})

    def test_large_remote_checkpoint_uses_its_measured_reference(self):
        import convert

        with TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "model.litertlm").touch()
            reference = "olala_work/reference_base_continuations.json"
            args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6,
                                   reference=str(convert.REPO_ROOT / reference))
            report = dict(output_dir=temp, model="org/model", revision="pinned", bundle_bytes=0,
                          decisions=dict(params=6_773_124_144, remote_recipe={"model_type": "olala"},
                                         reference=reference))

            def run(cmd, **kwargs):
                self.assertEqual(Path(cmd[1]).name, "verify_continuation.py")
                self.assertEqual(cmd[-2:], ["--reference", str(convert.REPO_ROOT / reference)])
                Path(cmd[cmd.index("--json") + 1]).write_text('{"passed": true}')
                return subprocess.CompletedProcess(cmd, 0)

            with patch.object(convert, "converter_info", return_value={"repo_commit": "commit"}), \
                    patch.object(convert, "check_chat_turns", return_value=convert.skip_chat_turns("no template")), \
                    patch.object(subprocess, "run", side_effect=run) as verifier, self.assertRaises(SystemExit) as stopped:
                convert.finish_conversion(args, report, out, out / "model.litertlm", None, None,
                                          continuation_source=out / "snapshot")
            saved = json.loads((out / "model.lock.json").read_text())
            self.assertEqual(saved["gate"], {"file": "gate.json",
                                             "sha256": hashlib.sha256((out / "gate.json").read_bytes()).hexdigest()})
            verifier.assert_called_once()
            self.assertEqual(stopped.exception.code, 0)

    def test_source_size_limit_stops_before_launching_the_verifier(self):
        import convert

        args = SimpleNamespace(no_gate=False, smoke=False, gate_script=None, min_correct=6)
        for params, why in ((4_000_000_001, "4,000,000,001 parameters"), (None, "parameter count unavailable")):
            with self.subTest(params=params), TemporaryDirectory() as temp:
                out = Path(temp)
                report = dict(output_dir=temp, revision="pinned", bundle_bytes=0, decisions={"params": params})
                (out / "model.litertlm").touch()
                lock = {"check": None}
                (out / "gate.json").write_text('{"passed": true}')
                with (patch.object(subprocess, "run") as run, patch.object(check_bundle, "check") as echo,
                      patch.object(convert, "available_source_memory", return_value=None)):
                    with self.assertRaises(SystemExit) as stopped:
                        convert.finish_conversion(args, report, out, out / "model.litertlm", lock, out / "lock.json",
                                                  continuation_source=out / "snapshot")
                run.assert_not_called()
                echo.assert_not_called()
                self.assertEqual(stopped.exception.code, 1)
                saved = json.loads((out / "convert_report.json").read_text())
                self.assertEqual(saved["status"], "converted_gate_failed")
                self.assertFalse(saved["gate"]["passed"])
                self.assertIsNone(saved["check"])
                self.assertIsNone(lock["check"])
                self.assertFalse((out / "gate.json").exists())
                line = saved["failure"]["line"]
                self.assertIn(f"FAIL generate: continuation source size limit: {why}", line)
                self.assertIn("available memory unreadable", line)
                self.assertIn("scripts/verify_continuation.py", line)
                self.assertIn("enough RAM", line)

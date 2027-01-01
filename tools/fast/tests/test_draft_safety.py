"""Faults inserted before packing or after it, without changing the expected decoder."""
import json
import tempfile
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_draft_source as source, check_drafts, drafting, metadata, pack, prove_hand_out, prove_verify
from fast.check_file import File, Line
from fast.check_stopped import Stopped
from fast.container import Container, Source
from fast.drafted import Drafted
from fast.errors import Refused, Unusable
from fast.find_model import find_model
from fast.graph import BOOL, OP, tfl
from fast.hand_out import DRAFTER, EMBEDDER, sections
from fast.old_graph import Model
from fast.prove import LIMIT, Weights
from fast.prove_drafts import stand_ins
from tests.draft_fixture import drafter_at, model, original_at
from tests.test_draft_kinds import arguments
from tests.test_drafted import DSPARK, LANGUAGE, made, shapes
from tests.test_original import tensors


def fault(condition):
    result = Drafted.result

    def changed(call, name, value):
        if call.kind == "verify" and name == "logits":
            g = call.g
            pos = g.slice(call.input_pos, [0], [1])
            bias = np.zeros((1, call.t, call.c.vocab))
            bias[0, 0, 17] = 1000
            value = g.select(condition(call, pos), g.add(value, g.constant(bias, list(bias.shape))), value)
        return result(call, name, value)

    return patch.object(Drafted, "result", changed)


def above(n):
    return lambda call, pos: call.g.op(OP.GREATER, [pos, call.g.integers([n])], [1], BOOL)


class Trials(unittest.TestCase):
    def test_wrapped_noise_is_private(self):
        from fast import prove

        name = "kv_cache_v_1"
        with patch.object(prove, "NOISE", np.arange(37, dtype="f8")):
            at = zlib.crc32(name.encode()) % 37
            for n in (1, 37 - at, 38 - at, 74 - at, 273):
                want = np.resize(np.roll(prove.NOISE, -at), (1, n))
                make = prove.cache(name, (1, n))
                make().fill(-1)
                np.testing.assert_array_equal(make(), want)

    def test_damage_only_before_the_live_rows(self):
        result = Drafted.result

        def overwrite(call, name, value):
            if call.kind == "verify" and name == "kv_cache_v_0":
                g = call.g
                value = g.update(value, g.number(123., [1, 1, 1, 1]), g.integers([0] * 4))
            result(call, name, value)

        with patch.object(Drafted, "result", overwrite):
            graph = Model(Source(made()))
        with self.assertRaisesRegex(Refused, "kv_cache_v_0 differs in verify"):
            prove_verify.trials(graph, LANGUAGE, DSPARK, 4, stand_ins(Weights(shapes(LANGUAGE)), DSPARK), LIMIT)

    def test_filter_channel_scales_order_and_padding(self):
        raw = np.array([[-3, 1], [-1, 2], [3, 4], [5, -2]], "i1")
        scales = np.array([0.5, 0.25], "<f4")
        padded = np.array([[0, 0], [-1.5, 0.25], [-0.5, 0.5], [1.5, 1], [2.5, -0.5]], "<f4")
        stored = SimpleNamespace(type=source.TYPE.FLOAT32, shape=(1, 5, 2))
        expected = source.filter_rows(stored, padded.ravel().view("u1"), None)
        for shape in ((1, 4, 1, 2), (1, 1, 4, 2)):
            tensor = SimpleNamespace(type=source.TYPE.INT8, shape=shape)
            source.filter_rows(tensor, raw.ravel().view("u1"), scales).compare(expected, "0.filter")
        padded[0, 1] = 1
        with self.assertRaisesRegex(Refused, "first filter tap"):
            source.filter_rows(stored, padded.ravel().view("u1"), None)

    def test_negative_rates(self):
        language = SimpleNamespace(config=SimpleNamespace(conv_layers=[0], linear_heads=2, log_rate=False, token_lift=()), matrices={})
        old = {"0.rate": source.floats([-1, -2])}
        for second in (np.log(2.), 0.):
            new = old | {"0.a_log": source.floats([0., second])}
            with patch.object(source, "weights", side_effect=[old.copy(), new]):
                if second:
                    self.assertEqual(source.compare_weights(None, None, language), 2)
                else:
                    with self.assertRaisesRegex(Refused, "0.a_log"):
                        source.compare_weights(None, None, language)

    def test_every_live_width_and_both_final_positions(self):
        def equal(place):
            def condition(call, pos):
                g = call.g
                end = g.slice(g.reshape(call.inputs["param_tensor"], [7]), [1], [1])
                count = g.subtract(end, pos)
                return g.op(OP.EQUAL, [count if place < 5 else pos, g.integers([place])], [1], BOOL)
            return condition

        for place in (1, 2, 3, 4, 250, 251):
            with self.subTest(place), fault(equal(place)):
                graph = Model(Source(made()))
                with self.assertRaisesRegex(Refused, "logits"):
                    prove_verify.trials(graph, LANGUAGE, DSPARK, 4, stand_ins(Weights(shapes(LANGUAGE)), DSPARK), LIMIT)

    def test_one_draft(self):
        from fast.drafted import width

        self.assertEqual([width(n) for n in range(1, 7)], [2, 4, 8, 8, 16, 16])
        for stride in (2, 4):
            with self.subTest(stride=stride), patch("fast.hand_out.width", return_value=stride):
                models = {notes["model_type"]: Model(Source(data)) for _, notes, data in sections(1300, 1)}
                prove_hand_out.prove(models, 1300, 1, stride=stride)
                with self.assertRaises(Refused):
                    prove_hand_out.prove(models, 1300, 1, stride=6 - stride)

    def test_helpers(self):
        for change in ("repeat", "lookup", "table"):
            models = {}
            for _, notes, data in sections(128, 4):
                name = notes["model_type"]
                model = tfl.ModelT.InitFromPackedBuf(data, 0)
                for buf in model.buffers:
                    if buf.data is None:
                        continue
                    data = buf.data.copy()
                    if name == DRAFTER and change == "repeat" and np.array_equal(data.view("<i4"), [0, 0, 10]):
                        data.view("<i4")[2] = 8
                    if name == DRAFTER and change == "lookup" and data.size == 512:
                        row = data.view("<f4")
                        row[64], row[65] = row[65], row[64]
                    if name == EMBEDDER and change == "table":
                        data.view("<f4")[0] = 1
                    buf.data = data
                models[name] = Model(Source(pack.packed(model, b"TFL3")))
            with self.subTest(change), self.assertRaisesRegex(Refused, "hand-off|token table"):
                prove_hand_out.prove(models, 128, 4)


class Endings(unittest.TestCase):
    def test_copy_against_old(self):
        def ask(path, backend, threads, mode):
            token = 2 if path == "old" else 3
            row = dict(prompt=[1], tokens=[token], text=str(token), stop=["max_tokens", 1], right=False, passes=1, kept=2)
            return [row] * len(check_drafts.COPY_TASKS), None, None

        for gap, passed in ((2, False), (0.5, True)):
            scores = np.array([[0, 0, gap, 0]])
            with (self.subTest(gap=gap), patch.object(check_drafts, "ask", side_effect=ask) as replies,
                  patch.object(check_drafts, "scores_behind", return_value=scores) as judge):
                line = check_drafts.compare_replies("new", "cpu", 1, 3, old="old", copy=True)
                self.assertIs(line.passed, passed, line.sentence)
                replies.assert_any_call("old", "cpu", 1, "copy_off")
                judge.assert_called_with("old", [1, 3], 0, 1)
                self.assertEqual(set(line.details["replies"]), {"old", "off", "on"})

    def test_copy_on_against_off(self):
        """The new file may answer otherwise with drafts than without them only where two tokens score about the same."""
        def ask(path, backend, threads, mode):
            token = 3 if mode == "copy_on" else 2
            row = dict(prompt=[1], tokens=[token], text=str(token), stop=["max_tokens", 1], right=False, passes=1, kept=2)
            return [row] * len(check_drafts.COPY_TASKS), None, None

        for gap, passed in ((2, False), (0.5, True)):
            with (self.subTest(gap=gap), patch.object(check_drafts, "ask", side_effect=ask),
                  patch.object(check_drafts, "scores_behind", return_value=np.array([[0, 0, gap, 0]]))):
                line = check_drafts.compare_replies("new", "cpu", 1, 3, old="old", copy=True)
                self.assertIs(line.passed, passed, line.sentence)
                self.assertEqual("changed with copy enabled" in line.sentence, not passed)

    def test_vocabulary_before_text(self):
        meta = metadata.LlmMetadata()
        for word in ("ab", "a", "<end>", "ba"):
            meta.stop_tokens.add().token_str = word
        doc = dict(model=dict(vocab={"a": 0, "b": 1, "ab": 2}), added_tokens=[dict(content="<end>", id=3)])
        parts = {("LlmMetadataProto", 0): meta.SerializeToString(), ("HF_Tokenizer_Zlib", 1): metadata.as_section(json.dumps(doc).encode())}
        file = SimpleNamespace(others=lambda: {k: np.frombuffer(v, "u1") for k, v in parts.items()})
        engine = SimpleNamespace(tokenize=lambda s: [1, 0] if s == "ba" else [0, 1])
        self.assertEqual(check_drafts.stop_tokens(file, engine), [[2], [0], [3], [1, 0]])

    def test_hidden_tokens(self):
        x = dict(prompt=[1], tokens=[2], text="a", stop=["stop", 3], ends=[[4], [3, 4]])
        y = x | dict(tokens=[3], text="b")
        row = [0, 0, 4, 4, 4]
        for bad in (None, 1, 2):
            rows = np.array([row] * 3)
            if bad:
                rows[bad, bad + 2] = -20
            with patch.object(check_drafts, "scores_behind", return_value=rows) as score:
                self.assertEqual(check_drafts.disagreement(None, 1, x, y)[0], bad is None)
                score.assert_called_once_with(None, [1, 3, 3], 0, 1)
        with patch.object(check_drafts, "scores_behind", return_value=np.array([[0, 0, 4, 4, -20]])):
            limit = dict(stop=["max_tokens", 1])
            self.assertTrue(check_drafts.disagreement(None, 1, x | limit, y | limit)[0])
            with self.assertRaises(check_drafts.NotFinished):
                check_drafts.disagreement(None, 1, x, y | dict(ends=[[3, 20]]))

    def test_one_reply_goes_on_with_the_end_of_the_other(self):
        """Without drafts 2 and the end 3, 4. With drafts 2, 3, 1 and the same end: they part at 4 and 1."""
        x = dict(prompt=[1], tokens=[2], text="a", stop=["stop", 3], ends=[[3, 4]])
        y = x | dict(tokens=[2, 3, 1], text="b", stop=["stop", 5])
        for token, right in ((None, True), (4, False), (1, False)):
            rows = np.zeros((4, 5))
            if token:
                rows[1, token] = -20
            with patch.object(check_drafts, "scores_behind", return_value=rows):
                ok, why = check_drafts.disagreement(None, 1, x, y)
            self.assertEqual(ok, right, why)
            self.assertIn("after 2 tokens, 4 scored", why)

    def test_stop_at_the_limit(self):
        for reason, count in (("stop", check_drafts.TOKENS), ("max_tokens", 60)):
            for end in ([4], [3, 4]):
                row = dict(tokens=[2] * (count - len(end)), stop=[reason, count], ends=[[5, 6, 7], end])
                self.assertEqual(check_drafts.endings(row), [tuple(end)])

    def test_incomplete(self):
        row = dict(prompt=[1], tokens=[2], text="a", stop=["stop", 2], ends=[[4]], passes=2, kept=4, right=True)
        for change in (dict(ends=[]), dict(ends=[[4, 5]]), dict(ends=[[-1]]), dict(stop=["stop", 0]),
                       dict(stop=["stop", 3]), dict(stop=["max_tokens", 3]), dict(stop=["stop", check_drafts.TOKENS])):
            with self.subTest(change=change), patch.object(check_drafts, "ask", return_value=([row | change] * 4, None, None)):
                line = check_drafts.compare_replies(None, "cpu", 1, 4)
                self.assertFalse(line.details["finished"])

    def test_sequences(self):
        meta = metadata.LlmMetadata()
        meta.stop_tokens.add().token_str = "end"
        meta.stop_tokens.add().token_ids.ids.extend([3, 4])
        file = SimpleNamespace(others=lambda: {("LlmMetadataProto", 0): np.frombuffer(meta.SerializeToString(), "u1")})
        engine = SimpleNamespace(tokenize=lambda s: [8, 9] if s == "end" else [])
        self.assertEqual(check_drafts.stop_tokens(file, engine), [[8, 9], [3, 4]])
        engine.eos_token_ids = [[2], [6, 7]]
        self.assertEqual(check_drafts.stop_tokens(file, engine), engine.eos_token_ids)

    def test_answer_in_a_hidden_thought(self):
        import litert_lm as lm
        from contextlib import nullcontext

        class Piece(str):
            channels = {"thought": "Maybe Rome. "}

        with tempfile.TemporaryDirectory() as place:
            log = Path(place, "log")
            log.write_text(json.dumps({"token_ids": [[2]]}))
            trace = SimpleNamespace(trace_log_path=log, tensor_paths=[])
            for word, reason, right in (("Milan", "stop", False), ("Rome", "stop", True), ("", "max_tokens", True)):
                piece = Piece(word)
                piece.finish_reason = reason
                turn = SimpleNamespace(render_message_to_string=lambda message: "question", send_message_stream=lambda *a, **k: [piece],
                                       get_debug_artifacts=lambda: trace, get_benchmark_info=lambda: SimpleNamespace(last_decode_token_count=3))
                engine = SimpleNamespace(bos_token_id=None, tokenize=lambda s: [1], eos_token_ids=[[3, 4]],
                                         create_conversation=lambda **kw: nullcontext(turn))
                with (self.subTest(word=word), patch.object(lm, "Engine", return_value=nullcontext(engine)),
                      patch.object(check_drafts, "File") as file, redirect_stdout(StringIO()) as out):
                    file.return_value.decoder.slots.return_value = 256
                    check_drafts._main("new", "cpu", 1, "on")
                    row = json.loads(out.getvalue().splitlines()[0])
                    self.assertEqual((row["right"], row["text"]), (right, "Maybe Rome. " + word))

    def test_dumps_go_while_the_runtime_writes(self):
        import os
        import time

        with tempfile.TemporaryDirectory() as place:
            session = Path(place, "litert_lm_debugger", "0")
            session.mkdir(parents=True)
            old, new, words = session / "prefill_16_pre_kv_cache_k_0_step_16.safetensors", session / "decode_pre_mask_step_17.safetensors", session / "generated_tokens.jsonl"
            for file in (old, new, words):
                file.write_bytes(b"1")
            for file in (old, words):
                os.utime(file, (time.time() - 60,) * 2)
            with check_drafts.without_dumps(place, every=0.01, still=30):
                for _ in range(500):
                    if not old.exists():
                        break
                    time.sleep(0.01)
            self.assertEqual([file.exists() for file in (old, new, words)], [False, True, True])
            with check_drafts.without_dumps(Path(place, "nothing"), every=0.01):  # a runtime that has written nothing yet
                time.sleep(0.05)

    def test_empty_turn(self):
        import litert_lm as lm
        from contextlib import nullcontext, redirect_stderr

        class Piece(str):
            channels = {}
            finish_reason = "stop"

        with tempfile.TemporaryDirectory() as place:
            log = Path(place, "log")
            log.write_text(json.dumps({"token_ids": [[2]]}))
            def turn(text, path, count):
                trace = SimpleNamespace(trace_log_path=path, tensor_paths=[])
                return nullcontext(SimpleNamespace(render_message_to_string=lambda message: "question",
                                                   send_message_stream=lambda *a, **k: [Piece(text)],
                                                   get_debug_artifacts=lambda: trace,
                                                   get_benchmark_info=lambda: SimpleNamespace(last_decode_token_count=count)))

            for text in ("", "word"):
                turns = iter([turn(text, None, 2)] + [turn("word", log, 3) for _ in range(3)])
                engine = SimpleNamespace(bos_token_id=None, tokenize=lambda s: [1], eos_token_ids=[[3, 4]],
                                         create_conversation=lambda **kw: next(turns))
                with (patch.object(lm, "Engine", return_value=nullcontext(engine)), patch.object(check_drafts, "File") as file,
                      redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err):
                    file.return_value.decoder.slots.return_value = 256
                    check_drafts._main("new", "cpu", 1, "on")
                if text:
                    self.assertIn("Incomplete", err.getvalue())
                    self.assertFalse(out.getvalue())
                else:
                    rows = [json.loads(line) for line in out.getvalue().splitlines()]
                    self.assertEqual([r["tokens"] for r in rows], [[], [2], [2], [2]])
                    self.assertEqual(rows[0]["stop"], ["stop", 2])


class Machine(unittest.TestCase):
    row = dict(prompt=[1], tokens=[2], text="a", stop=["max_tokens", 1], passes=2, kept=4, right=True)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name, name + ".litertlm") for name in ("old", "new"))

    def check(self, *options):
        args = arguments(self.old, "drafter", self.new, *options)
        report = {}
        both = SimpleNamespace(graph=None, matrices={}, tokens=[], drafts=4, gpu_only=False, read_weights=lambda pool: None,
                               range={}, prove=lambda: None, worst=0, output_bytes=lambda: 4,
                               write=lambda path: {"bytes": Path(path).write_bytes(self.old.read_bytes())})
        ok = Line(True, "checked")
        with (patch.object(check_drafts, "compare_graph", return_value=ok), patch.object(check_drafts, "compare_numbers", return_value=ok),
              patch.object(source, "compare", return_value=ok), patch.object(check_drafts, "check_opens", return_value=ok),
              redirect_stdout(StringIO())):
            self.assertIsNone(drafting.write_and_test(args, both, report))
        self.assertIs(report["changed"], True)
        self.assertIs(report["test"]["finished"], False)
        path = self.new.with_suffix(".unchecked.litertlm")
        self.assertEqual(Path(report["output"]["path"]), path)
        self.assertEqual(path.read_bytes(), self.old.read_bytes())
        return report["test"]["checks"]

    def test_range_thread(self):
        from tests.tiny_file import write_tiny_file

        write_tiny_file(self.old)
        with patch.object(check_drafts.check_draft_range, "_open", side_effect=RuntimeError("can't start new thread")):
            self.assertEqual(self.check()[-1]["name"], "range")
        with patch.object(check_drafts.check_draft_range, "_open", side_effect=RuntimeError("broken graph")), self.assertRaisesRegex(RuntimeError, "broken graph"):
            check_drafts.check_draft_range.compare(None, [], {})

    def test_score_memory(self):
        from tests.tiny_file import write_tiny_file

        write_tiny_file(self.old)
        answers = [([self.row | dict(tokens=[n])] * 4, None, None) for n in (2, 3)]
        with (patch.object(check_drafts.check_draft_range, "compare", return_value=Line(True, "checked")),
              patch.object(check_drafts, "ask", side_effect=answers), patch.object(check_drafts, "scores_behind", side_effect=MemoryError)):
            self.assertEqual(self.check()[-1]["name"], "replies")

    def test_int2_copies_and_gpu(self):
        from fast import int2
        from tests.test_int2 import write

        write(self.old)
        seen = []

        def ask(path, backend, threads, mode):
            seen.append((backend, int2.has_int2(File(path))))
            return [self.row] * 4, None, None

        with (patch.object(check_drafts.check_draft_range, "compare", return_value=Line(True, "checked")),
              patch("fast.check_answers._ask", return_value=(None, "unsupported datatype (INT2)", None)),
              patch.object(check_drafts, "ask", ask)):
            checks = self.check("--gpu")
        self.assertEqual(seen, [("cpu", False)] * 2 + [("gpu", True)] * 2)
        self.assertIn(int2.NOTE, checks[-1]["sentence"])
        self.assertTrue(checks[-1]["int2_copies"])
        self.assertTrue(checks[-2]["passed"])

    def test_runtime_int2_refusal(self):
        done = SimpleNamespace(returncode=1, stderr="unsupported datatype (INT2)", stdout="")
        with patch("fast.check_answers._run_process", return_value=done):
            cpu = check_drafts.compare_replies("new", "cpu", 1, 4)
            self.assertFalse(cpu.details["finished"])
            self.assertIn("INT2", cpu.sentence)
            gpu = check_drafts.compare_replies("new", "gpu", 1, 4)
            self.assertFalse(gpu.passed)
            self.assertNotIn("finished", gpu.details)


class Safety(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.folder = folder = Path(directory.name)
        weights = tensors("llama")
        weights["model.embed_tokens.weight"][:, 0] = 2
        weights["lm_head.weight"][:] = 0
        weights["lm_head.weight"][16, 0] = 2
        for name, x in weights.items():
            if name.startswith("model.layers.") and x.ndim == 2:
                x[:] = 0
        old = folder / "old.litertlm"
        run = model(folder, original_at(folder, "original", weights=weights), old, "--bits", 8)
        if run.returncode:
            raise RuntimeError(run.stderr)
        d = drafter_at(folder, "draft", "dflash")
        cls.path = folder / "control.litertlm"
        cls.args = arguments(old, d, cls.path, "--no-test")
        cls.both = drafting.Both(cls.args, find_model(str(d)))
        pool = ThreadPoolExecutor(1)
        cls.addClassCleanup(pool.shutdown)
        cls.both.read_weights(pool)
        cls.both.write(cls.path)

    def stretched(self, rotation):
        from dataclasses import replace
        from fast.graph import frequencies

        c = self.both.plan.old.config
        rates = frequencies(1e4, c.head_dim)
        rates[4:] /= 8
        c = replace(c, cache=4096, frequencies=tuple(rates.tolist()))
        form = {part: dict(rotation=rotation) for part in ("prompt", "decode")}
        graph = made(c, self.both.drafter, form=form)
        path = self.folder / f"{rotation}.litertlm"
        pack.write_file(str(path), graph, self.both.matrices, [])
        return c, form, graph, path

    def test_rotation_lookup_is_outside_the_draft(self):
        from fast import check_draft_range

        _, _, _, path = self.stretched("fused")
        verify = check_draft_range._open(File(path)).signature("verify")
        draft, _ = check_draft_range.belonging(verify.graph)
        first, rotation, second = [op.outputs[0] for op in verify.graph.operators if op.kind == "EMBEDDING_LOOKUP"]
        self.assertTrue(draft.isdisjoint([first, rotation, verify.outputs["logits"]]))
        self.assertIn(second, draft)

    def test_inherited_rotation_is_a_warning(self):
        from fast.decoder import write_graph

        c, form, graph, path = self.stretched("computed")
        old = self.folder / "before.litertlm"
        pack.write_file(str(old), write_graph(c, form, [16]), self.both.matrices, [])
        both = SimpleNamespace(graph=graph, matrices=self.both.matrices)
        self.assertFalse(check_drafts.compare_graph(File(path), graph, both.matrices).passed)
        _, line = next(check_drafts.lines(both, path, SimpleNamespace(old=old)))
        self.assertTrue(line.passed, line)
        self.assertIn("verify", line.details["float_positions"])

    def test_late_disagreement_with_good_acceptance(self):
        path = self.folder / "late.litertlm"
        both = self.both
        with fault(above(99)):
            graph = drafting.write_drafted(both.plan.old.config, both.plan._graph_form(), both.plan.lengths, both.drafter, both.drafts)
        with patch.object(both, "graph", graph):
            both.write(path)
        line = check_drafts.compare_replies(path, "cpu", 1, 4, old=self.args.old)
        self.assertIs(line.passed, False)
        self.assertGreater(line.details["tokens_for_each_pass"], 1.5)
        self.assertRegex(line.sentence, r"after \d+ tokens, 16 scored .*17 scored .*gap .*over 1")

    def judged(self, *scores, **change):
        """The verdict on a reply with drafts, with these scores of the plain decoder from the first other token on. The default stop is 9."""
        row = dict(prompt=[1, 2], tokens=[5, 6, 7], text="same", stop=["stop", 4], ends=[[9]])
        rows = np.array([[x.get(i, -20.0) for i in range(10)] for x in scores])
        with patch.object(check_drafts, "scores_behind", return_value=rows) as asked:
            ok, why = check_drafts.disagreement("old", 1, row, row | change)
        if scores:
            y = row | change
            at = next((i for i, (u, v) in enumerate(zip(row["tokens"], y["tokens"])) if u != v), min(3, len(y["tokens"])))
            asked.assert_called_once_with("old", [1, 2, *y["tokens"]], at + 1, 1)
            self.assertIn(f"after {at} tokens", why)
        else:
            asked.assert_not_called()
        return ok, why

    def test_ties(self):
        for gap in (1.0, 1.00001):
            self.assertEqual(self.judged({7: gap, 8: 0}, {9: 2}, tokens=[5, 6, 8])[0], gap <= 1)
        self.assertFalse(self.judged({7: 5, 8: 5, 1: 6.5}, {9: 2}, tokens=[5, 6, 8])[0])  # both choices lie below a third one

    def test_replies_go_their_own_way_behind_a_tie(self):
        """Two replies can part at a near tie and go on in their own way. Both can be right."""
        longer = dict(tokens=[5, 8, 4, 4, 4], text="other words", stop=["stop", 6])
        ok, why = self.judged({6: 1, 8: 0.9}, {4: 3}, {4: 3}, {4: 2, 1: 2.5}, {9: 1, 1: 1.25}, **longer)
        self.assertTrue(ok, why)
        self.assertIn("at most 0.5 below the best", why)
        ok, why = self.judged({6: 1, 8: 0.9}, {4: 3}, {4: 3}, {4: 0, 1: 2.5}, {9: 1}, **longer)
        self.assertFalse(ok, why)
        self.assertIn("token 5 of the reply with drafts lies 2.5 below", why)
        ok, why = self.judged({6: 1, 8: 0.9}, {4: 3}, {4: float("nan")}, {4: 2}, {9: 1}, **longer)
        self.assertFalse(ok, why)

    def test_the_end_of_a_reply(self):
        ok, why = self.judged({6: 1, 8: 0.9}, {4: 3}, {9: 0, 3: -1, 1: 5}, tokens=[5, 8, 4], stop=["stop", 4])
        self.assertFalse(ok, why)
        self.assertIn("the end of the reply with drafts after 3 tokens lies 5 below", why)
        self.assertTrue(self.judged({7: 2, 9: 0, 3: 1.5}, tokens=[5, 6], stop=["stop", 3], ends=[[3]])[0])  # one reply ends where the other goes on
        self.assertFalse(self.judged({7: 2, 9: 0.5}, tokens=[5, 6], stop=["stop", 3])[0])
        self.assertTrue(self.judged({9: 1, 4: 1.2}, {3: 2}, tokens=[5, 6, 7, 4], stop=["stop", 5], ends=[[3]])[0])
        several = dict(ends=[[3], [9]])  # most models have more than one stop, and the runtime does not say which one it took
        same = dict(prompt=[1, 2], tokens=[5, 6, 7], text="same", stop=["stop", 4], **several)
        self.assertEqual(check_drafts.disagreement("old", 1, same, same), (True, ""))
        self.assertTrue(self.judged({7: 2, 9: 0, 3: 1.5}, tokens=[5, 6], stop=["stop", 3], **several)[0])
        self.assertTrue(self.judged({6: 1, 8: 0.9}, {4: 3}, {9: 5, 1: 5}, tokens=[5, 8, 4], stop=["stop", 4], **several)[0])
        ok, why = self.judged({6: 1, 8: 0.9}, {4: 3}, {9: 0, 3: 3, 1: 5}, tokens=[5, 8, 4], stop=["stop", 4], **several)
        self.assertFalse(ok, why)
        self.assertIn("lies 2 below the best", why)
        for change in (dict(tokens=[5, 6], ends=[]), dict(stop=["stop", 5]), dict(tokens=[5] * (check_drafts.TOKENS + 1))):
            with self.assertRaises(check_drafts.NotFinished):
                self.judged(**change)
        for change in (dict(text="other"), dict(prompt=[1])):
            self.assertFalse(self.judged(**change)[0], change)
        limit = [5, 8, *[4] * (check_drafts.TOKENS - 2)]  # the limit ended this reply, and no token did
        self.assertTrue(self.judged({6: 1, 8: 1}, *[{4: 1}] * (check_drafts.TOKENS - 2), {1: 9}, tokens=limit, stop=["stop", check_drafts.TOKENS])[0])

    def test_scores_behind_each_token(self):
        tokens = [3, 17, 4, 16, 16, 9]
        rows = check_drafts.scores_behind(self.args.old, tokens, 2, 1)
        self.assertEqual(len(rows), 4)
        for i, row in enumerate(rows):
            np.testing.assert_allclose(row, check_drafts.scores_behind(self.args.old, tokens[: 3 + i], 2 + i, 1)[0], atol=1e-5)

    def test_two_losing_tokens(self):
        row = dict(prompt=[1], tokens=[3, 16, 16], text="x", stop=["max_tokens", 3])
        ok, why = check_drafts.disagreement(self.args.old, 1, row, row | dict(tokens=[4, 17, 17], text="y"))
        self.assertFalse(ok, why)
        self.assertIn("best in OLD", why)

    def test_unrounded_rate(self):
        def ask(*args):
            return [dict(prompt=[1], tokens=[2], stop=["max_tokens", 1], text="x", right=False, passes=1000, kept=1499) for _ in check_drafts.TASKS], None, None
        with patch.object(check_drafts, "ask", ask):
            line = check_drafts.compare_replies(None, "cpu", 1, 4)
        self.assertFalse(line.passed)
        self.assertEqual(line.details["tokens_for_each_pass"], 1.5)

    def test_interrupted_reply(self):
        partial = [dict(text="x", right=False, passes=1, kept=1)] * len(check_drafts.TASKS)
        with patch.object(check_drafts, "ask", return_value=(partial, None, None)):
            self.assertFalse(check_drafts.compare_replies(None, "cpu", 1, 4).details["finished"])
        with patch.object(check_drafts, "ask", return_value=(None, Stopped("killed"), None)):
            stopped = check_drafts.compare_replies(None, "cpu", 1, 4)
        new = self.folder / "unfinished.litertlm"
        args = arguments(self.args.old, self.args.drafter, new)
        report = {}
        both = SimpleNamespace(read_weights=lambda pool: None, range={}, prove=lambda: None, worst=0, output_bytes=lambda: 4,
                               write=lambda path: {"bytes": Path(path).write_bytes(b"test")})
        checks = [(name, Line(True, "checked")) for name in ("graphs", "numbers", "range")] + [("replies", stopped)]
        with patch.object(check_drafts, "lines", return_value=checks), redirect_stdout(StringIO()):
            self.assertIsNone(drafting.write_and_test(args, both, report))
        self.assertIsNone(report["test"]["passed"])
        self.assertFalse(report["test"]["complete"])
        self.assertEqual(report["test"]["not_run"], ["opens", "replies"])
        self.assertTrue(new.with_suffix(".unchecked.litertlm").exists())

    def test_an_answer_on_the_gpu_opened_the_file(self):
        """With --gpu the short open check is left to the answers on the GPU. Only when they are right was the file opened there."""
        both = SimpleNamespace(read_weights=lambda pool: None, range={}, prove=lambda: None, worst=0, output_bytes=lambda: 4,
                               write=lambda path: {"bytes": Path(path).write_bytes(b"test")})
        left = Line(None, "--gpu runs the GPU answer checks.", {"full_check": True})
        for i, (gpu, missing) in enumerate(((True, []), (False, ["opens"]))):
            args, report = arguments(self.args.old, self.args.drafter, self.folder / f"opened{i}.litertlm"), {}
            checks = [(name, Line(True, "checked")) for name in ("graphs", "numbers", "range")] + [("opens", left), ("replies", Line(True, "right", {"gpu": gpu}))]
            with self.subTest(gpu=gpu), patch.object(check_drafts, "lines", return_value=checks), redirect_stdout(StringIO()):
                self.assertTrue(drafting.write_and_test(args, both, report))
                self.assertEqual(report["test"]["not_run"], missing)
                self.assertEqual(report["test"]["complete"], not missing)

    def test_report_name_and_disk_error(self):
        new = self.folder / "published.litertlm"
        args = arguments(self.args.old, self.args.drafter, new, "--json", str(new.with_suffix(".unchecked.litertlm.part")))
        with self.assertRaisesRegex(Unusable, "same name"):
            drafting.run(args)

        def finish(a, report):
            new.write_bytes(b"finished")
            report["output"] = {"path": str(new)}
            return 0

        args.json = str(new.with_suffix(".json"))
        with patch.object(drafting, "draft", finish), patch.object(json, "dump", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(Unusable, "published.litertlm"):
                drafting.run(args)
        self.assertEqual(new.read_bytes(), b"finished")
        self.assertFalse(Path(args.json).exists())

    def test_target_identity_is_advisory(self):
        d = drafter_at(self.folder, "another-target", "dflash")
        path = d / "config.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"target_model": "parent/model"}))
        with redirect_stdout(StringIO()) as words:
            drafting.Both(self.args, find_model(str(d)))
        self.assertRegex(words.getvalue(), "look at .*parent/model")

    def test_head_form(self):
        with self.assertRaises(SystemExit) as error:
            arguments(self.args.old, self.args.drafter, self.path, "--form", "head.int4", "--original", "original")
        self.assertEqual(error.exception.code, 2)

    def test_later_quantization(self):
        for field, value in (("quantizedDimension", 1), ("zeroPoint", np.ones(128, "<i8"))):
            file = File(self.path)
            tensor = next(t for t in file.decoder.subgraph("verify").tensors if t.name == b"0.qkv")
            setattr(tensor.quantization, field, value)
            line = check_drafts.compare_numbers(file, self.both.graph, self.both.matrices)
            self.assertFalse(line.passed)
            self.assertIn("0.qkv", line.sentence)
        file = File(self.path)
        tensor = next(t for t in file.decoder.subgraph("verify").tensors if t.name == b"d0.o")
        tensor.quantization.details.blockSize //= 2
        self.assertFalse(check_drafts.compare_numbers(file, self.both.graph, self.both.matrices).passed)

    def test_swapped_rows_and_scale_floor(self):
        from fast.drafter_weights import Scaled

        class Swapped(Scaled):
            def rows(self, data, count):
                rows = np.frombuffer(data, "u1").reshape(count, -1).copy()
                rows[[16, 17]] = rows[[17, 16]]
                return rows.tobytes()

            def codes(self, start, count):
                return self.rows(super().codes(start, count), count)

            def scales(self, start, count):
                return self.rows(super().scales(start, count), count)

        head = self.both.matrices["head"]
        for i, replacement in enumerate((Swapped(head, 1), Scaled(head, 0))):
            path = self.folder / f"weight{i}.litertlm"
            with patch.dict(self.both.matrices, head=replacement):
                self.both.write(path)
                file = File(path)
                self.assertTrue(check_drafts.compare_numbers(file, self.both.graph, self.both.matrices).passed)
                self.assertFalse(source.compare(self.args.old, file, None, Line(True, "")).passed)

    def test_sections(self):
        for change in ("tokenizer", "stop", "runtime", "history", "missing", "twice", "absent", "order", "model_drafts", "backend_constraint"):
            path = self.folder / f"{change}.litertlm"
            container = Container(self.path)
            parts = []
            for section in container.sections:
                data, notes = bytes(container.data(section)), section.items.copy()
                if section.kind == "LlmMetadataProto":
                    meta = metadata.LlmMetadata.FromString(data)
                    if change == "stop":
                        meta.stop_tokens.add().token_ids.ids.extend([16] * 12)
                    if change == "runtime":
                        meta.min_runtime_version = "0.1.0"
                    data = meta.SerializeToString()
                if section.kind == "HF_Tokenizer_Zlib" and change == "tokenizer":
                    data = metadata.as_section(zlib.decompress(data[8:]).replace(b"word13", b"wrongword"))
                if section.kind == "ExecutorMetadataProto":
                    meta = metadata.ExecutorMetadata.FromString(data)
                    settings = meta.llm_executor_metadata
                    buffers = settings.state_buffers
                    if change == "missing":
                        del buffers[-1]
                    if change == "twice":
                        buffers[-1].decode_input_name = buffers[-3].decode_input_name
                    if change == "absent":
                        buffers[-1].decode_output_name = "absent"
                    if change == "history":
                        settings.max_history_size = 1
                    if change == "order":
                        buffers.reverse()
                    data = meta.SerializeToString()
                if "model_drafts" in notes and change in ("model_drafts", "backend_constraint"):
                    notes[change] = "dspark 1 pairs" if change == "model_drafts" else "gpu"
                parts.append((section.number, notes, lambda d=data: (d,)))
            pack.write_sections(path, parts)
            with self.subTest(change):
                line = source.compare(self.args.old, File(path), None, Line(True, ""))
                self.assertFalse(line.passed, line)
                self.assertRegex(line.sentence, "LlmMetadata|tokenizer|min_runtime_version|ExecutorMetadata|model_drafts|backend_constraint")

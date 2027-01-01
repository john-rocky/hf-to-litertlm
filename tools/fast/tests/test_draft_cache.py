"""The context and the physical length of each key and value in a finished file."""
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import check_draft_range, check_draft_source, draft_experts, drafted, metadata
from fast.ask_engine import room_of
from fast.check_file import File, Graph
from fast.check_kernels import compare_kernels
from fast.check_limits import Limits
from fast.cache_layout import slots_first
from fast.check_logits import Question, Text, ask
from fast.check_run import Program
from fast.copied import lookup
from fast.errors import Refused
from fast.look_ahead import layer
from fast.prompt_graphs import sizes_of
from tests.draft_fixture import DraftCase, command, draft, drafter_at, model, original_at
from tests.test_dflash2 import C, D
from tests.test_drafted import DFLASH, DSPARK, LANGUAGE, made
from tests.test_look_ahead import C as LOOK


def decoder(data):
    file = SimpleNamespace(map=data, sections=[])
    file.decoder = Graph(file, None, None, 0, len(data))
    return file.decoder


class Capacities(DraftCase):
    def test_width_by_write(self):
        for c, d, rows in ((C, D, 4), (LANGUAGE, DFLASH, 4), (LANGUAGE, DSPARK, 5),
                           (LANGUAGE, replace(DSPARK, causal=(True, True)), 3), (LOOK, layer(LOOK, False), 0),
                           (LANGUAGE, lookup(LANGUAGE), 0)):
            with self.subTest(kind=d.kind, rows=rows):
                graph = decoder(made(c, d, 3))
                layout = graph.cache_layout
                self.assertEqual(set(layout.blocks.values()), {rows} if rows else set())
                for name, length in layout.lengths.items():
                    extra = 8 if rows == 5 else 4 if rows else 0
                    self.assertEqual(length, c.cache + (extra if int(name.split("_")[-1]) >= c.draft_start else 0))
        with patch.object(drafted, "scratch", return_value=0):
            old = decoder(made())
        self.assertEqual(set(old.cache_layout.lengths.values()), {LANGUAGE.cache})

    def test_bad_ports(self):
        for extra in (0, 4, 8, 12):
            with patch.object(drafted, "scratch", return_value=extra):
                graph = decoder(made())
            if extra in (0, 8):
                self.assertEqual(graph.cache_layout.lengths["kv_cache_k_4"], LANGUAGE.cache + extra)
            else:
                with self.assertRaisesRegex(Refused, "kv_cache"):
                    _ = graph.cache_layout
        data = made()
        for signature in ("verify", "prefill_16", "decode"):
            for side in (0, 1):
                for name, axis in (("kv_cache_k_4", 2), ("kv_cache_v_4", 3), ("kv_cache_k_0", 2)):
                    with self.subTest(signature=signature, side=side, name=name):
                        graph = decoder(data)
                        tensor = graph.subgraph(signature).tensors[graph.ports(signature)[side][name]]
                        tensor.shape = tensor.shape.copy()
                        tensor.shape[axis] += 4
                        with self.assertRaisesRegex(Refused, name):
                            _ = graph.cache_layout

    def test_write_needs_the_value_of_the_same_layer(self):
        graph = decoder(made())
        sub = graph.subgraph("decode")
        writes = [op for op in sub.operators if graph.name(op) == "odml.cache_update"]
        first, second = writes[:2]
        for field, index in (("inputs", 4), ("outputs", 1)):
            a, b = (getattr(op, field).copy() for op in (first, second))
            a[index], b[index] = b[index], a[index]
            setattr(first, field, a)
            setattr(second, field, b)
        with self.assertRaisesRegex(Refused, "matching"):
            _ = graph.cache_layout

    def test_implicit_caches_keep_draft_blocks_out_of_old(self):
        from fast.decoder import write_graph

        old = SimpleNamespace(others=dict, decoder=decoder(write_graph(LANGUAGE, "published", [16])))
        with patch.object(drafted, "scratch", return_value=0):
            data = made()
        check_draft_source.compare_sections(old, SimpleNamespace(others=dict, decoder=decoder(data)))
        graph = decoder(data)
        sub = graph.subgraph("verify")
        key = graph.ports("verify")[0]["kv_cache_k_0"]
        op = next(op for op in sub.operators if graph.name(op) == "odml.cache_update" and op.inputs[3] == key)
        for i in op.inputs[:2]:
            t = sub.tensors[i]
            t.shape = t.shape.copy()
            t.shape[2] += 1
        self.assertEqual(graph.cache_layout.blocks["kv_cache_k_0"], 1)
        with self.assertRaisesRegex(Refused, "draft block into OLD"):
            check_draft_source.compare_sections(old, SimpleNamespace(others=dict, decoder=graph))


class Commands(DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.old, cls.new = (cls.folder / name for name in ("old.litertlm", "new.litertlm"))
        cls.source = original_at(cls.folder, "original")
        cls.drafter = drafter_at(cls.folder, "drafter")
        for run in (lambda: model(cls.folder, cls.source, cls.old, "--bits", 8, "--prompt-lengths", 16, context=512),
                    lambda: draft(cls.folder, cls.old, cls.drafter, cls.new, "--no-test")):
            done = run()
            if done.returncode:
                raise RuntimeError(done.stdout + done.stderr)

    def test_room_and_bytes(self):
        new = File(self.new)
        self.assertEqual(room_of(self.new), 512)
        with patch.object(File, "others", return_value={}):
            self.assertEqual(room_of(self.new), 512)
        self.assertEqual(sizes_of(self.new), ({"prefill_16": 16}, 512))
        self.assertEqual(new.decoder.slots(), 512)
        self.assertEqual(draft_experts.memory(File(self.old), new)["added_state_bytes"], 2 * 2 * 2 * 16 * 520 * 4)
        for (kind, _), data in new.others().items():
            if kind == "LlmMetadataProto":
                self.assertEqual(metadata.LlmMetadata.FromString(bytes(data)).max_num_tokens, 512)
            if kind == "ExecutorMetadataProto":
                states = metadata.ExecutorMetadata.FromString(bytes(data)).llm_executor_metadata.state_buffers
                self.assertEqual({b.decode_input_name: b.maximum_sequence_length for b in states}, new.decoder.cache_layout.lengths)

    def test_cache_views_and_reuse(self):
        file = File(self.new)
        graph, text = file.decoder, Text(np.arange(16))
        programs = [Program(graph, name) for name in ("prefill_16", "decode", "verify")]
        limits = Limits(lambda pos: ("random", 1), programs[1])
        for program, start in zip(programs, (0, 16, 512 - programs[-1].count)):
            seen = set()

            def keep(question, name, before, after):
                seen.add(name)
                length = 520 if int(name.split("_")[-1]) >= 4 else 512
                self.assertEqual((len(before), len(after)), (length, length))
                if start:
                    np.testing.assert_array_equal(before[:16], text.cache[name])
                else:
                    text.cache[name] = after[:16].copy()

            with patch.object(limits, "_judge", wraps=limits._judge) as judge:
                ask([Question(program, start, program.count)], text, 1, keep, on_attention=limits.look)
                if program.signature == "verify":
                    # DSpark writes six rows into the eight spare slots.
                    self.assertIn(518, {call.args[1].shape[-1] for call in judge.call_args_list})
            self.assertEqual(seen, set(graph.cache_layout.lengths))
        result = compare_kernels(programs, 1)
        self.assertTrue(result.passed, result)
        for part, axis in (("k", 2), ("v", 3)):
            for layer, right in ((0, 512), (4, 520)):
                name = f"kv_cache_{part}_{layer}"
                for length in (511, 512, 516, 519, 520, 524):
                    # An unrelated dimension may have exactly the expected length.
                    shape = [1, 2, right, right]
                    shape[axis] = length
                    cache = np.empty(shape, "?")
                    with self.subTest(name=name, length=length):
                        if length == right:
                            self.assertEqual(slots_first(cache, 512, name, file).strides[0], cache.strides[axis])
                        else:
                            with self.assertRaises(Refused):
                                slots_first(cache, 512, name, file)

    def test_range(self):
        file = File(self.new)
        report = {"before": {"sample": 1}, "state": 1, "norms": 1}
        line = check_draft_range.compare(file, np.arange(64), report)
        self.assertTrue(line.passed, line)
        self.assertGreater(report["drafts"], 0)
        damaged = File(self.new)
        graph, name = damaged.decoder, "kv_cache_v_4"
        tensor = graph.subgraph("decode").tensors[graph.ports("decode")[0][name]]
        tensor.shape = tensor.shape.copy()
        tensor.shape[3] = 516
        line = check_draft_range.compare(damaged, np.arange(64), report)
        self.assertFalse(line.passed)
        self.assertIn(name, line.sentence)

    def test_commands(self):
        out = self.work / "other.litertlm"
        for words, code, message in (
            (("test", self.old, self.new, "--no-gpu", "--threads", 1), 3, "draft"),
            (("test", self.new, self.new, "--no-gpu", "--threads", 1), 3, "draft"),
            (("test", self.new, self.old, "--no-gpu", "--threads", 1), 3, "draft"),
            (("look", self.new), 3, "activations"),
            (("file", self.new, out, "--no-test", "--threads", 1), 3, "activations"),
            (("file", self.new, out, "--prompt-lengths", 516, "--threads", 1), 2, "base without drafts"),
            (("draft", self.new, self.drafter, out, "--no-test", "--threads", 1), 3, "already"),
        ):
            with self.subTest(words=words):
                done = command(self.work, *words)
                self.ended(done, code)
                self.assertIn(message, done.stdout + done.stderr)
                self.assertFalse(out.exists())

    def test_order(self):
        ordered = self.work / "ordered.litertlm"
        self.ended(command(self.work, "look", self.new, "--form", "order"), 0)
        self.ended(command(self.work, "file", self.new, ordered, "--form", "order", "--no-test", "--threads", 1), 0)
        self.assertEqual(File(ordered).decoder.cache_layout, File(self.new).decoder.cache_layout)

    def test_cpu(self):
        pieces = self.work / "pieces.json"
        pieces.write_text(json.dumps([dict(id="one", kind="text", given="Read", rest=" it.")]))
        plain = command(self.work, "read", self.new, pieces, self.work / "plain.json", "--plain", "--threads", 1)
        self.ended(plain, 2)
        self.assertIn("--plain", plain.stderr)
        readings = []
        for path in (self.old, self.new):
            readings.append(self.work / (path.stem + ".json"))
            self.ended(command(self.work, "read", path, pieces, readings[-1], "--cpu", "--threads", 1), 0)
        self.ended(command(self.work, "compare", *readings, "--stronger"), 0)
        self.ended(command(self.work, "ask", self.new, self.work / "replies", "--sets", "sums", "--first", 1,
                           "--tokens", 6, "--threads", 1, "--cpu", "--drafts"), 0)

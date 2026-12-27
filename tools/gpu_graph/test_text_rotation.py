#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the position and cache operators with small LiteRT graphs."""

import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

import numpy as np

import text_rotation as rotation
from fast import graph, pack
from fast.check_file import File, TYPE
from fast.check_run import Program, attributes
from fast.container import Container

WIDTH = 12


def image_state(bit):
    state = np.zeros(rotation.STATE_SHAPE, "f4")
    state.flat[0] = bit
    return state


def write_graphs(model, path):
    pack.write_sections(path, [
        ("TFLiteModel", {"model_type": rotation.DECODER, rotation.PRECISION_KEY: "fp32"},
         lambda: (model.serialize(),)),
    ])
    return File(path).decoder


def prefill_graph(model, size, shift_amount):
    b = model.graph(f"prefill_{size}")
    raw = b.tensor([size], TYPE.INT32)
    embeddings = b.tensor([1, size, WIDTH])
    flag = b.slice(embeddings, [0, 0, WIDTH - 4], [1, size, 1])
    slot = b.reshape(b.cast(raw), [1, size, 1])
    over = b.subtract(slot, b.number(270))
    head = b.each(graph.OP.RELU, over)
    tail = rotation.positive_difference(b, over, b.number(1))
    shift = b.multiply(b.subtract(head, tail), b.number(shift_amount))
    pos = b.subtract(slot, shift)
    # Image slots start at 15 and represent a 16 by 16 grid.
    offset = b.subtract(slot, b.number(15))
    row = b.multiply(offset, b.number(0))
    for k in range(1, 16):
        over = b.subtract(offset, b.number(16 * k - 1))
        step = b.subtract(b.each(graph.OP.RELU, over), rotation.positive_difference(b, over, b.number(1)))
        row = b.add(row, step)
    col = b.subtract(offset, b.multiply(row, b.number(16)))
    keep_text = b.add(b.multiply(flag, b.number(-1)), b.number(1))
    text = b.multiply(keep_text, pos)
    axes = {
        axis: b.add(b.multiply(flag, coordinate), text)
        for axis, coordinate in (
            ("time", b.number(15)),
            ("row", b.add(row, b.number(15))),
            ("column", b.add(col, b.number(15))),
        )
    }
    model.signature(b, {"embeddings": embeddings, "input_pos": raw}, axes)


def original_graphs(path, shift_amount=240):
    model = graph.Model()
    b = model.graph("decode")
    raw = b.tensor([1], TYPE.INT32)
    model.signature(b, {"input_pos": raw}, {"position": b.reshape(raw, [1, 1])})
    for size in rotation.PREFILL_SIZES:
        prefill_graph(model, size, shift_amount)
    return write_graphs(model, path)


def rewrite_positions(original, path):
    model = graph.Model()
    model.schema = original.model
    model.codes = {(c.builtinCode, c.version): i for i, c in enumerate(model.schema.operatorCodes)}
    for name, sig in original.signatures.items():
        b = rotation.attach(model, original.subgraph(name), sig.subgraphIndex)
        if name == "decode":
            inputs, outputs = original.ports(name)
            old_position = outputs["position"]
            b.sub.operators = []
            position = rotation.decode_position(b, sig, inputs["input_pos"])
            (port,) = [p for p in sig.outputs if p.name == b"position"]
            port.tensorIndex = position
            b.sub.outputs = [position if t == old_position else t for t in b.sub.outputs]
        else:
            rotation.add_prefill_state(original, b, sig, name, 2)
    return write_graphs(model, path)


def replay_half(program, ops, values, results):
    """Round float32 tensors to binary16 and check the cache write offsets."""
    g, sub = program.graph, program.sub
    values = {i: x.astype("f2") if x.dtype == np.float32 else x for i, x in values.items()}

    def value(i):
        if i not in values:
            t = sub.tensors[i]
            values[i] = g.constant(t).reshape(t.shape).astype("f2" if t.type == TYPE.FLOAT32 else "i4")
        return values[i]

    for op in ops:
        name = g.name(op)
        x, *args = [value(i) for i in op.inputs if i >= 0]
        dest = op.outputs[0]
        dtype = "f2" if sub.tensors[dest].type == TYPE.FLOAT32 else "i4"
        if name == "odml.cache_update":
            _, live, old, _, key_offset, value_offset = args
            row, end = live.ravel()[:2]
            if not (0 <= row < end <= 4 and list(key_offset) == [0, 0, row, 0]
                    and list(value_offset) == [0, 0, 0, row]):
                raise AssertionError("The CPU and GPU cache addressing conventions disagree.")
            y = old.copy()
            y[0, 0, row] = x.ravel()
        elif name == "RESHAPE":
            y = x.reshape(args[0])
        elif name == "CAST":
            y = x.astype(dtype)
        elif name == "SLICE":
            y = x[tuple(slice(start, start + size) for start, size in zip(*args))]
        elif name == "CONCATENATION":
            y = np.concatenate([x, *args], axis=op.builtinOptions.axis)
        elif name == "FULLY_CONNECTED":
            y = np.sum(x * args[0], axis=-1, keepdims=True, dtype="f2")
        elif name == "RELU":
            y = np.maximum(x, 0)
        else:
            y = {"ADD": np.add, "MUL": np.multiply, "SUB": np.subtract}[name](x, args[0])
            if op.builtinOptions.fusedActivationFunction == 1:
                y = np.maximum(y, 0)
        if y.dtype != dtype:
            raise AssertionError("The operator returned an unexpected type.")
        values[dest] = y
    return [values[i] for i in results]


class TextRotationTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(folder)

    def test_positions_and_state(self):
        old = original_graphs(self.folder / "before.litertlm")
        new = rewrite_positions(File(self.folder / "before.litertlm").decoder, self.folder / "after.litertlm")
        self.assertFalse(rotation.repeated_inputs(new))

        def front(name):
            p = Program(new, name)
            axes = ["position"] if name == "decode" else ["time", "row", "column"]
            results = [p.outputs[axis] for axis in axes] + [p.outputs[rotation.IMAGE_STATE]]
            (cache,) = [op for op in p.sub.operators if results[-1] in op.outputs]
            self.assertEqual(p.port(rotation.IMAGE_STATE), (TYPE.FLOAT32, rotation.STATE_SHAPE))
            self.assertEqual(attributes(cache), dict(
                cache_size=4, head_size=4, kv_cache_batch_size=1, is_ring_buffer=False,
            ))
            self.assertEqual(list(cache.inputs[3:5]), [p.inputs[rotation.IMAGE_STATE], p.inputs[rotation.SPARE_STATE]])
            self.assertEqual(list(cache.outputs), results[-1:] + [p.outputs[rotation.SPARE_STATE]])
            run = rotation.position_runner(p, results)

            def call(slots, previous, rows=None):
                values = {
                    p.inputs["input_pos"]: slots,
                    p.inputs[rotation.IMAGE_STATE]: previous,
                    p.inputs[rotation.SPARE_STATE]: image_state(0),
                }
                if rows is not None:
                    values[p.inputs["embeddings"]] = rows
                out = run(values)
                replay = replay_half(p, p.sub.operators, values, results)
                for actual, expected in zip(out, replay, strict=True):
                    np.testing.assert_array_equal(actual, expected)
                return out

            return call

        decode = front("decode")
        for bit in (0, 1):
            previous = image_state(bit)
            for slot in range(2048):
                pos, state = decode(np.array([slot], "i4"), previous)
                self.assertEqual(pos.item(), slot - 240 * bit * (slot >= 271))
                np.testing.assert_array_equal(state, previous)

        for size in rotation.PREFILL_SIZES:
            prefill = front(f"prefill_{size}")
            original = Program(old, f"prefill_{size}")
            original_run = rotation.position_runner(
                original, [original.outputs[axis] for axis in ("time", "row", "column")],
            )
            previous = image_state(0)
            calls = (
                (271, 1, False),
                (15, size, True),
                (269, min(size, 3), True),
                (271, 1, False),
            )
            for slot, used, picture in calls:
                slots = np.zeros(size, "i4")
                slots[:used] = np.arange(slot, slot + used)
                rows = np.zeros((1, size, WIDTH), "f4")
                rows[0, :used, WIDTH - 4] = picture & (slots[:used] <= 270)
                bit = int(rows[0, :, WIDTH - 4].any() or previous.flat[0])
                *axes, previous = prefill(slots, previous, rows)
                np.testing.assert_array_equal(previous, image_state(bit))
                if bit:
                    expected = original_run({
                        original.inputs["input_pos"]: slots,
                        original.inputs["embeddings"]: rows,
                    })
                else:
                    expected = [slots] * 3
                for actual, want in zip(axes, expected, strict=True):
                    np.testing.assert_array_equal(actual.ravel(), want.ravel())
                next_pos, next_state = decode(np.array([272], "i4"), previous)
                self.assertEqual(next_pos.item(), 272 - 240 * bit)
                np.testing.assert_array_equal(next_state, previous)

    def test_refuses_a_wrong_picture_shift(self):
        old = original_graphs(self.folder / "bad.litertlm", shift_amount=239)
        with self.assertRaisesRegex(rotation.Refusal, "Unknown shift in prefill_1"):
            rewrite_positions(old, self.folder / "after.litertlm")
        self.assertFalse((self.folder / "after.litertlm").exists())

    def test_patches_only_the_precision_note(self):
        path = self.folder / "model.litertlm"
        original_graphs(path)
        before = path.read_bytes()
        rotation.set_sums32(path)
        after = path.read_bytes()
        self.assertEqual(len(before), len(after))
        self.assertEqual(before[pack.PAGE:], after[pack.PAGE:])
        section, = Container(path).sections
        self.assertEqual(section.items[rotation.PRECISION_KEY], "fp16_fp32_accum")

    def test_rejects_an_unknown_file_and_keeps_an_existing_output(self):
        old = self.folder / "unknown.litertlm"
        dst = self.folder / "output.litertlm"
        old.write_bytes(b"LITERTLM")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(rotation.main([str(old), str(dst)]), 1)
        self.assertEqual(err.getvalue(), "This is not one of the two files that the script takes; --help names them.\n")
        self.assertFalse(dst.exists())

        dst.write_bytes(b"existing output")
        err = StringIO()
        with redirect_stderr(err):
            self.assertEqual(rotation.main([str(old), str(dst)]), 1)
        self.assertEqual(err.getvalue(), "The output path already exists.\n")
        self.assertEqual(dst.read_bytes(), b"existing output")


if __name__ == "__main__":
    unittest.main(verbosity=2)

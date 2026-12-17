# SPDX-License-Identifier: Apache-2.0
"""Tests for the decode roofline calculator."""

import io
import json
import runpy
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from roofline import count_decode_bytes, decode_ceiling, share

try:
    import flatbuffers
except ImportError:
    flatbuffers = None


def _offset_vector(builder, offsets):
    builder.StartVector(4, len(offsets), 4)
    for offset in reversed(offsets):
        builder.PrependUOffsetTRelative(offset)
    return builder.EndVector()


def _tflite(signature_key="decode"):
    builder = flatbuffers.Builder(256)

    def buffer(length=0, external_size=0):
        data = builder.CreateByteVector(bytes(length)) if length else 0
        builder.StartObject(3)  # Buffer
        builder.PrependUOffsetTRelativeSlot(0, data, 0)
        builder.PrependUint64Slot(2, external_size, 0)
        return builder.EndObject()

    def tensor(buffer_index=0, external_id=0):
        builder.StartObject(11)  # Tensor
        builder.PrependUint32Slot(2, buffer_index, 0)
        builder.PrependUint32Slot(10, external_id, 0)
        return builder.EndObject()

    def operator(code_index, inputs):
        builder.StartVector(4, len(inputs), 4)
        for value in reversed(inputs):
            builder.PrependInt32(value)
        inputs = builder.EndVector()
        builder.StartObject(9)  # Operator
        builder.PrependUint32Slot(0, code_index, 0)
        builder.PrependUOffsetTRelativeSlot(1, inputs, 0)
        return builder.EndObject()

    buffers = _offset_vector(builder, [
        buffer(), buffer(8), buffer(24), buffer(external_size=4),
        buffer(64), buffer(2), buffer(9),
    ])
    tensors = _offset_vector(builder, [
        tensor(), tensor(1), tensor(1), tensor(2), tensor(3), tensor(4),
        tensor(5), tensor(6), tensor(6), tensor(external_id=10), tensor(external_id=11),
    ])
    operators = _offset_vector(builder, [
        operator(0, [0, 1, 2, 4, 8, 10, -1]),
        operator(1, [3, 6]),  # GATHER, with a constant in the indices slot.
        operator(1, [7, 0]),  # Shares a buffer with a non-gather use.
        operator(2, [0, 3]),  # EMBEDDING_LOOKUP table in slot 1.
        operator(2, [0, 9]),  # Longest alias of the external buffer.
    ])
    builder.StartObject(5)  # SubGraph
    builder.PrependUOffsetTRelativeSlot(0, tensors, 0)
    builder.PrependUOffsetTRelativeSlot(3, operators, 0)
    subgraphs = _offset_vector(builder, [builder.EndObject()])

    codes = []
    for code in (9, 36, 7):
        builder.StartObject(4)  # OperatorCode
        if code == 7:
            builder.PrependInt32Slot(3, code, 0)
        else:
            builder.PrependInt8Slot(0, code, 0)  # Legacy builtin code.
        codes.append(builder.EndObject())
    codes = _offset_vector(builder, codes)

    external = []
    for external_id, size in ((10, 11), (11, 7)):
        builder.StartObject(4)  # ExternalBuffer
        builder.PrependUint32Slot(0, external_id, 0)
        builder.PrependUint32Slot(1, 1, 0)
        builder.PrependUint64Slot(2, 128, 0)
        builder.PrependUint64Slot(3, size, 0)
        external.append(builder.EndObject())
    external = _offset_vector(builder, external)

    key = builder.CreateString(signature_key)
    builder.StartObject(5)  # SignatureDef, subgraph index defaults to zero.
    builder.PrependUOffsetTRelativeSlot(2, key, 0)
    signatures = _offset_vector(builder, [builder.EndObject()])

    builder.StartObject(10)  # Model
    builder.PrependUint32Slot(0, 3, 0)
    builder.PrependUOffsetTRelativeSlot(1, codes, 0)
    builder.PrependUOffsetTRelativeSlot(2, subgraphs, 0)
    builder.PrependUOffsetTRelativeSlot(4, buffers, 0)
    builder.PrependUOffsetTRelativeSlot(7, signatures, 0)
    builder.PrependUOffsetTRelativeSlot(9, external, 0)
    builder.Finish(builder.EndObject(), file_identifier=b"TFL3")
    return builder.Output()


def _litertlm(*models):
    builder = flatbuffers.Builder(256)
    block_size = 16 * 1024
    payload = bytearray()
    sections = []
    contents = [(1, b"metadata")] + [(3, model) for model in models]
    for data_type, data in contents:
        payload.extend(bytes(block_size - len(payload) % block_size))
        start = len(payload)
        payload.extend(data)
        builder.StartObject(4)  # SectionObject
        builder.PrependUint64Slot(1, start, 0)
        builder.PrependUint64Slot(2, len(payload), 0)
        builder.PrependUint8Slot(3, data_type, 0)
        sections.append(builder.EndObject())
    sections = _offset_vector(builder, sections)
    builder.StartObject(1)  # SectionMetadata
    builder.PrependUOffsetTRelativeSlot(0, sections, 0)
    metadata = builder.EndObject()
    builder.StartObject(2)  # LiteRTLMMetaData
    builder.PrependUOffsetTRelativeSlot(1, metadata, 0)
    builder.Finish(builder.EndObject())
    header = builder.Output()
    prefix = struct.pack("<8sIII4xQ", b"LITERTLM", 1, 0, 0, 32 + len(header))
    payload[:len(prefix) + len(header)] = prefix + header
    return payload


class ArithmeticTest(unittest.TestCase):
    def test_overflowing_share_is_rejected(self):
        with self.assertRaises(ValueError):
            share(10.0, 1e-310)

    def test_overflowing_ceiling_is_rejected(self):
        with self.assertRaises(ValueError):
            decode_ceiling(1e300, 1)

    def test_decode_ceiling(self):
        self.assertAlmostEqual(decode_ceiling(60.0, 600_000_000), 100.0, delta=1e-9)

    def test_share(self):
        self.assertAlmostEqual(share(10.0, 100.0), 10.0, delta=1e-9)


@unittest.skipIf(flatbuffers is None, "flatbuffers is required to build model fixtures")
class ModelTest(unittest.TestCase):
    def test_tflite_cli(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "roofline.py"

        def cli(*options):
            output = io.StringIO()
            with patch.object(sys, "argv", [str(script), str(model), "--device", "s26", *options]):
                with redirect_stdout(output):
                    runpy.run_path(str(script), run_name="__main__")
            return output.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "tiny.tflite"
            model.write_bytes(_tflite())
            result = json.loads(cli("--decode-tok-s", "10", "--json"))
            self.assertEqual(result["weight_bytes"], 34)  # 8 + 4 + 2 + 9 + 11
            self.assertAlmostEqual(result["ceiling_tok_s"], 84.8e9 / 34)
            self.assertAlmostEqual(result["share_pct"], 100 * 10 / (84.8e9 / 34))
            self.assertIsNone(json.loads(cli("--json"))["share_pct"])
            self.assertEqual(
                cli("--bandwidth-gbps", "3.4e-8", "--decode-tok-s", "0.25").splitlines(),
                ["Weight bytes per token: 34", "Decode ceiling: 1.0 tok/s", "Share: 25.0%"],
            )

    def test_litertlm_selects_one_decode_section(self):
        decode, prefill = _tflite(), _tflite("prefill")
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "tiny.litertlm"
            model.write_bytes(_litertlm(prefill, decode))
            self.assertEqual(count_decode_bytes(model), 34)
            model.write_bytes(_litertlm(prefill))
            with self.assertRaisesRegex(ValueError, "found 0"):
                count_decode_bytes(model)
            model.write_bytes(_litertlm(decode, decode))
            with self.assertRaisesRegex(ValueError, "found 2"):
                count_decode_bytes(model)


if __name__ == "__main__":
    unittest.main()

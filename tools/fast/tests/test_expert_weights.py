"""Write small author checkpoints and check the expert tables directly with NumPy."""
import importlib.util
import json
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from fast import forms, model, pack, read_hf, read_lm
from fast.check_answers import answers
from fast.errors import Refused, Unusable
from fast.expert_weights import Bank, Tables
from fast.graph import Model, tfl
from fast.metadata import LlmMetadata
from tests.test_original import HIDDEN, LAYERS, Folder, tensors, write_original, run_model

N, K, H = 8, 2, HIDDEN
KIND = "qwen3_5_moe_text"
PARTS = "gate", "up", "down"
ROOT = Path(__file__).resolve().parents[1]
FLOOR = 2 ** -14


def checkpoint(folder, fused=True, whole=False, dtype="F32", f=32, s=96, alter=None, sharded=False):
    """Return the decoded checkpoint arrays under the names used in the test."""
    write_original(folder, "qwen3_5_text")
    settings = json.loads((folder / "config.json").read_text())
    settings.pop("intermediate_size")
    settings.update(model_type=KIND, architectures=["Qwen3_5MoeForCausalLM"], num_experts=N, num_experts_per_tok=K,
                    moe_intermediate_size=f, shared_expert_intermediate_size=s)
    found, values = tensors("qwen3_5_text"), {}
    rng = np.random.default_rng(42)

    def array(shape):
        return rng.normal(0, .15, shape).astype("<f4")

    for i in range(LAYERS):
        p = f"model.layers.{i}.mlp."
        layers = {part: array((N, *shape)) for part, shape in zip(PARTS, ((f, H), (f, H), (H, f)))}
        for j, (part, w) in enumerate(layers.items()):
            w *= np.linspace(.6 + j * .4, 1.4 + j * .4, N, dtype="f4")[:, None, None]
            w[0, 0], w[0, 1], w[0, 2] = 0, np.float32(1e-9), np.float32(2**-130)
            values[f"{i}.expert_{part}"] = w
        if fused:
            found[p + "experts.gate_up_proj"] = np.concatenate((layers["gate"], layers["up"]), axis=1)
            found[p + "experts.down_proj"] = layers["down"]
        else:
            for e in reversed(range(N)):
                for part, w in layers.items():
                    found[f"{p}experts.{e}.{part}_proj.weight"] = w[e]
        for part, shape in zip(PARTS, ((s, H), (s, H), (H, s))):
            found.pop(f"{p}{part}_proj.weight")
            values[f"{i}.{part}"] = found[f"{p}shared_expert.{part}_proj.weight"] = array(shape)
        values[f"{i}.expert_router"] = found[p + "gate.weight"] = array((N, H))
        values[f"{i}.shared_gate"] = found[p + "shared_expert_gate.weight"] = array((1, H))
    if alter:
        alter(found)
    if whole:
        settings = dict(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForConditionalGeneration"], text_config=settings, vision_config={})
        found = {name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name: w for name, w in found.items()}
        found.update({"model.visual.x.weight": array((3, 2)), "mtp.x.weight": array((2, 3))})
    (folder / "config.json").write_text(json.dumps(settings))
    if sharded:
        (folder / "model.safetensors").unlink()
        names = {name: f"model-{i % 2 + 1:05d}-of-00002.safetensors" for i, name in enumerate(found)}
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": names}))
        for shard in sorted(set(names.values())):
            save(folder / shard, {name: w for name, w in found.items() if names[name] == shard}, dtype)
    else:
        save(folder / "model.safetensors", found, dtype)
    return {name: storage(w, dtype)[1] for name, w in values.items()}


def storage(w, dtype):
    if dtype == "BF16":
        u = w.view("<u4")
        b = ((u + 32767 + ((u >> 16) & 1)) >> 16).astype("<u2")
        decoded = (b.astype("<u4") << 16).view("<f4")
    else:
        b = w.astype("<f2" if dtype == "F16" else "<f4")
        decoded = b.astype("<f4")
    return b, np.where(np.abs(decoded) < np.finfo("f4").tiny, 0., decoded)


def save(path, tensors, dtype):
    body, headers = bytearray(), {}
    for name, w in tensors.items():
        b, _ = storage(w, dtype)
        headers[name] = dict(dtype=dtype, shape=list(w.shape), data_offsets=[len(body), len(body) + b.nbytes])
        body.extend(b.tobytes())
    header = json.dumps(headers).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + body)


def cli(*args):
    return subprocess.run([sys.executable, "-s", "-B", "fast.py", *map(str, args)], cwd=ROOT, text=True, capture_output=True, timeout=240)


class Weights(Folder):
    def make(self, bits, tag="new", block=32, cli_run=False, f=32, s=96):
        path = self.folder / (tag + ".litertlm")
        args = [self.folder, path, "--bits", str(bits), "--context", "256", "--threads", "2"]
        if bits == 4 and block != 32:
            args += ["--scales", str(block)]
        if cli_run:
            report = path.with_suffix(".json")
            out = cli("model", *args, "--no-gpu", "--no-test", "--json", report)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            told = out.stdout
            data = json.loads(report.read_text())
            self.assertEqual(data["experts"], dict(experts=N, chosen=K, bits=bits, block=block if bits == 4 else 0, scale_bits=16))
            ordinary = sum(w.size for name, w in tensors("qwen3_5_text").items() if ".mlp." not in name)
            parameters = ordinary + LAYERS * H * (3 * N * f + N + 1 + 3 * s)
            self.assertEqual(data["parameters"], parameters)
            self.assertEqual(data["output"]["bytes"], path.stat().st_size)
        else:
            code, told = run_model(*args)
            self.assertEqual(code, 0, told)
        self.assertIn("every byte as computed", told)
        self.assertIn("8 experts, 2 per token", told)
        return path

    def assert_block(self, w, codes, scale, bits, block, half=False):
        w = w.reshape(-1, block).astype("f8")
        codes, scale = codes.reshape(w.shape), scale.reshape(-1, 1).astype("f8")
        lo, hi = (-8, 7) if bits == 4 else (-127, 127)
        self.assertTrue(np.all(scale > 0) and np.all(np.isfinite(scale)))
        if half:
            self.assertTrue(np.all(scale >= FLOOR))
        ratio = np.divide(w, scale, dtype="f4")
        nearest = np.clip(np.rint(ratio), lo, hi)
        np.testing.assert_array_equal(codes, nearest)
        error = np.abs(codes * scale - w)
        inside = (ratio >= lo - .5) & (ratio <= hi + .5)
        bound = scale / 2 + np.abs(np.spacing(w.astype("f4")))
        self.assertTrue(np.all(error[inside] <= bound[inside]))
        plain = np.maximum(np.abs(w).max(axis=1, keepdims=True), 1e-9) / hi
        if half:
            # The stored scale has eight significant bits and a normal half-precision minimum.
            _, exp = np.frexp(plain)
            step = np.ldexp(np.ones_like(plain), exp - 8)
            plain = np.maximum(np.rint(plain / step) * step, FLOOR)
        if bits == 8:
            np.testing.assert_allclose(scale, plain, rtol=2e-7, atol=0)
        else:
            baseline = np.clip(np.rint(w / plain), lo, hi) * plain - w
            self.assertTrue(np.all(np.square(error).sum(axis=1) <= np.square(baseline).sum(axis=1) + 1e-10))

    @staticmethod
    def raw(m, bits):
        data = np.frombuffer(m.codes(0, m.shape[0]), "i1")
        if bits == 4:
            data = np.column_stack(((data << 4) >> 4, data >> 4))
        return data.reshape(m.shape)

    def check_file(self, path, expected, bits, block):
        old = read_lm.read(path)
        mats = old.matrices
        self.assertEqual(old.config.expert_layers, tuple(range(LAYERS)))
        self.assertEqual(old.config.gated_shared, tuple(range(LAYERS)))
        for name, w in expected.items():
            if w.ndim == 3:
                n, rows, width = w.shape
                block_width = block if bits == 4 else width
                codes, scales = mats[name + "_codes"], mats[name + "_scales"]
                self.assertEqual(codes.tensor.shape, (rows, n, 1, width))
                self.assertEqual(scales.tensor.shape, (rows, n, 1, width // block_width))
                self.assertEqual(codes.tensor.name, "weight:" + name + "_codes")
                self.assertEqual(scales.tensor.name, "weight:" + name + "_scales")
                for m, typ in ((codes, bits), (scales, 16)):
                    self.assertEqual(m.bits, typ)
                    self.assertTrue(old.section.begin <= m.at < old.section.end)
                q = codes.tensor.quantization.table(5)
                self.assertEqual((q.number(0), q.number(1), q.number(2)), (scales.tensor.index, -1, block_width))
                signed = self.raw(codes, bits).reshape(rows, n, width)
                gain = np.frombuffer(scales.codes(0, rows * n), "<f2").reshape(rows, n, -1)
                np.testing.assert_array_equal(gain[:3, 0], FLOOR)
                for e in range(n):
                    self.assert_block(w[e], signed[:, e], gain[:, e], bits, block_width, half=True)
            elif name.endswith(".shared_gate"):
                m = mats[name]
                self.assertEqual(m.bits, 32)
                np.testing.assert_array_equal(np.frombuffer(m.codes(0, 1), "<f4").reshape(w.shape), w)
            else:
                m = mats[name]
                router = name.endswith(".expert_router")
                self.assertEqual(m.bits, 8 if router else bits)
                if router:
                    self.assertEqual(m.tensor.name, "weight:" + name)
                    self.assertTrue(old.section.begin <= m.at < old.section.end)
                gain = np.frombuffer(m.scales(0, len(w)), "<f2" if m.scale_bits == 16 else "<f4")
                # Where one block fills a row, its scale of 16 bits is stored in 32 bits.
                widened = bits == 4 and not router and w.shape[1] == block
                if widened:
                    np.testing.assert_array_equal(gain, gain.astype("f2"))
                self.assert_block(w, self.raw(m, m.bits), gain, m.bits, m.block or w.shape[1], half=widened or m.scale_bits == 16)
        return old

    def test_fused_text_int4(self):
        expected = checkpoint(self.folder, dtype="BF16")
        path = self.make(4, cli_run=True)
        old = self.check_file(path, expected, 4, 32)
        notes = next(s for s in old.container.sections if s.kind == "LlmMetadataProto")
        self.assertEqual(LlmMetadata.FromString(bytes(old.container.data(notes))).min_runtime_version, forms.EXPERT_RUNTIME)
        looked = cli("look", path)
        self.assertEqual(looked.returncode, 0, looked.stdout + looked.stderr)
        self.assertIn("8 experts, 2 per token, 4 bits with one 16-bit scale for 32 weights", looked.stdout)

    def test_separate_whole_int4_64(self):
        expected = checkpoint(self.folder, fused=False, whole=True, dtype="F16", f=64, s=128, sharded=True)
        self.check_file(self.make(4, block=64, cli_run=True, f=64, s=128), expected, 4, 64)

    def test_fused_whole_int8(self):
        expected = checkpoint(self.folder, whole=True, dtype="F32")
        path = self.make(8, cli_run=True)
        self.check_file(path, expected, 8, 0)
        looked = cli("look", path)
        self.assertEqual(looked.returncode, 0, looked.stdout + looked.stderr)
        self.assertIn("8 experts, 2 per token, 8 bits with one 16-bit scale a row", looked.stdout)

    def test_separate_text_int8(self):
        expected = checkpoint(self.folder, fused=False, dtype="BF16")
        bank = read_hf.read_model(self.folder).weights["0.expert_down"]
        self.assertEqual((bank.experts, bank.each, bank.shape), (N, (H, 32), (N * H, 32)))
        self.assertEqual(bank.order, list(reversed(range(N))))
        for e in range(N):
            np.testing.assert_array_equal(bank.expert(e), expected["0.expert_down"][e])
        self.check_file(self.make(8), expected, 8, 0)

    def test_the_comparison_finds_five_faults(self):
        expected = checkpoint(self.folder, fused=False)
        with mock.patch.object(model, "prove_graph", return_value=0), mock.patch.object(model, "check_template", return_value=("", True, None)):
            path = self.make(4)
        old = self.check_file(path, expected, 4, 32)
        original = path.read_bytes()

        def table(data, name):
            m = old.matrices["0.expert_" + name]
            rows, n, _, width = m.tensor.shape
            return np.frombuffer(data, "u1", count=rows * n * width * m.bits // 8, offset=m.at).reshape(rows, n, -1)

        for what in ("experts", "parts", "rows", "scales", "nibbles"):
            with self.subTest(fault=what):
                data = bytearray(original)
                codes, scales = table(data, "gate_codes"), table(data, "gate_scales")
                if what == "experts":
                    codes[:, [0, 1]], scales[:, [0, 1]] = codes[:, [1, 0]], scales[:, [1, 0]]
                elif what == "parts":
                    for kind, a in (("codes", codes), ("scales", scales)):
                        b = table(data, "up_" + kind)
                        a[:], b[:] = b.copy(), a.copy()
                elif what == "rows":
                    codes[:, 1], scales[:, 1] = np.roll(codes[:, 1], 1, axis=0), np.roll(scales[:, 1], 1, axis=0)
                elif what == "scales":
                    scales[:, [0, 1]] = scales[:, [1, 0]]
                elif what == "nibbles":
                    codes[:] = (codes << 4) | (codes >> 4)
                path = self.folder / (what + ".litertlm")
                path.write_bytes(data)
                with self.assertRaises(AssertionError):
                    self.check_file(path, expected, 4, 32)

    def test_missing_and_wrong_and_mixed_layouts(self):
        p = "model.layers.0.mlp.experts."
        cases = [
            (False, lambda w: w.pop(p + "7.down_proj.weight"), "has no .*7.down_proj.weight"),
            (True, lambda w: w.update({p + "gate_up_proj": w[p + "gate_up_proj"][..., :-1]}), "has the shape"),
            (True, lambda w: w.update({p + "0.gate_proj.weight": w[p + "gate_up_proj"][0, :32]}), "mixes fused tensors"),
            (True, lambda w: w.update({p + "other": w[p + "down_proj"]}), "does not have"),
        ]
        for fused, alter, message in cases:
            with self.subTest(message=message):
                checkpoint(self.folder, fused=fused, alter=alter)
                self.assertRaisesRegex(Refused, message, read_hf.read_model, self.folder)

    def test_nonfinite_and_large_values(self):
        def alter(w):
            w["model.layers.2.mlp.experts.down_proj"][1, 0, 0] = number

        for number, error, message in ((np.inf, Unusable, "not finite numbers"), (1e20, Refused, "too large for 16 bit scales")):
            with self.subTest(number=number):
                checkpoint(self.folder, alter=alter)
                with mock.patch.object(model, "prove_graph", return_value=0), mock.patch.object(model, "check_template", return_value=("", True, None)):
                    self.assertRaisesRegex(error, message, run_model, self.folder, self.folder / "bad.litertlm", "--bits", 4, "--threads", 2, "--context", 256)
                self.assertFalse(list(self.folder.glob("*.litertlm*")))

    def test_bad_options_before_fetching(self):
        for f, s, option, message in (
            (32, 96, ["--spread"], "without --spread"),
            (32, 96, ["--rounding", "text", "--spread"], "without --spread"),
            (32, 96, ["--scales", "64"], "32 columns"),
            (64, 96, ["--scales", "64"], "96 columns"),
            (32, 96, ["--scales", "row"], "requires --rounding text"),
            (32, 96, ["--scales", "mixed"], "requires --rounding text"),
        ):
            with self.subTest(option=option, f=f, s=s):
                checkpoint(self.folder, f=f, s=s)
                with mock.patch("fast.find_model.Source.get_weights") as fetch, mock.patch.object(read_hf, "read_tensors") as read:
                    with self.assertRaisesRegex((Unusable, Refused), message):
                        run_model(self.folder, self.folder / "bad.litertlm", "--bits", 4, "--threads", 2, "--context", 256, *option)
                    fetch.assert_not_called()
                    read.assert_not_called()

    def test_each_bank_is_read_once_per_pass(self):
        checkpoint(self.folder)
        get, seen = Bank.expert, []

        def observe(bank, e):
            seen.append((bank, e))
            return get(bank, e)

        with mock.patch.object(Bank, "expert", observe), mock.patch.object(pack, "need_room", wraps=pack.need_room) as disk:
            path = self.make(4)
        self.assertEqual(len(seen), LAYERS * 3 * N)
        self.assertEqual(len(set(seen)), LAYERS * 3 * N)
        for start in range(0, len(seen), N):
            bank = seen[start][0]
            self.assertEqual(seen[start:start + N], [(bank, e) for e in range(N)])
        self.assertEqual(disk.call_args.args[1:], (path.stat().st_size, 0))

    @unittest.skipUnless(importlib.util.find_spec("litert_lm"), "litert-lm is not installed")
    def test_cpu_answers(self):
        checkpoint(self.folder)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                path = self.make(bits, str(bits))
                replies, *_ = answers(path, "cpu", 1)
                self.assertTrue(any(reply.strip() for _, reply, _ in replies), replies)


class LargeTables(Folder):
    def test_64_bit_tables_sections_and_disk(self):
        graph = Model()
        g = graph.graph("decode")
        fake = SimpleNamespace(each=(4096, 4096), experts=256, shape=(4096 * 256, 4096))
        tables = Tables(SimpleNamespace(bits=8, block=0), None, 1)
        weights = dict(zip(("0.expert_gate_codes", "0.expert_gate_scales"), tables.pair(fake)))
        for name, m in weights.items():
            g.tensor(m.tensor_shape, pack.STORED[m.bits], "weight:" + name)
        packed = graph.serialize()
        bound = pack.Binder(packed, weights)
        root = tfl.Model.GetRootAs(bound.graph_header, 0)
        buffers = [root.Buffers(i) for i in (1, 2)]
        code_bytes, scale_bytes = 1 << 32, 1 << 21
        self.assertEqual([b.Size() for b in buffers], [code_bytes, scale_bytes])
        self.assertEqual(buffers[1].Offset() - buffers[0].Offset(), code_bytes)
        end = buffers[1].Offset() + scale_bytes
        self.assertEqual(end, len(bound.graph_header) + bound.tail.size)
        section = pack.head({}, [("TFLiteModel", {}, pack.PAGE, pack.PAGE + end)])
        self.assertEqual(pack.header.LiteRTLMMetaData.GetRootAs(section, 0).SectionMetadata().Objects(0).EndOffset(), pack.PAGE + end)

        needed = 2 * pack.PAGE + pack.next_page(end) + 3
        room = mock.Mock()
        sections = [("HF_Tokenizer_Zlib", {}, b"x"), ("HF_Tokenizer_Zlib", {}, b"yz!")]
        pack.file_parts(packed, weights, sections, None, 1, None, None, forms.EXPERT_RUNTIME, room=room)
        room.assert_called_once_with(needed)
        with mock.patch.object(pack.shutil, "disk_usage", return_value=SimpleNamespace(free=needed - 1)):
            self.assertRaisesRegex(Unusable, "not enough room", pack.need_room, self.folder / "new.litertlm", needed)
        with mock.patch.object(pack.shutil, "disk_usage", return_value=SimpleNamespace(free=needed)):
            pack.need_room(self.folder / "new.litertlm", needed)


if __name__ == "__main__":
    unittest.main()

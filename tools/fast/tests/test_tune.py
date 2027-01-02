"""Whole numbers on tiny originals, including a tied output behind a rotation."""
import json
import importlib.util
import os
import signal
from dataclasses import replace
import sys
import tempfile
import unittest
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_original import run_model, tensors, write_original  # noqa: E402

from fast import metadata, pack, read_lm, text_inputs, tune, tune_file  # noqa: E402
from fast.check_file import Line  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.quantize import LEAST_BLOCK_SCALE  # noqa: E402

READY = importlib.util.find_spec("torch")
if READY:
    import torch
    from fast import read_hf, spread, tensor_writing, tune_model as engine, tune_plan
    from fast.check_file import File
    from fast.check_rounding import compare_with_original
    from fast.tune_train import Save, Training
    from fast.tune_steps import learned, stored


class Frozen(unittest.TestCase):
    def test_shared_bytes_in_another_signature(self):
        source = SimpleNamespace(read=lambda at, n: bytes(n))

        def tensor(name, bits, codes, scales):
            q = SimpleNamespace(number=lambda *args: 0, vector=lambda i: (scales, 2) if scales and i == 2 else (None, 0))
            return SimpleNamespace(name="weight:" + name, type=f"INT{bits}", shape=(2, 4),
                                   place=(codes, bits, None), quantization=q)

        four = tensor("0.o", 4, 10, 30)
        eight = tensor("0.down", 8, 8, 30)
        model = SimpleNamespace(signature_names=["decode", "prompt"], source=source)
        model.signature = lambda name: SimpleNamespace(graph=SimpleNamespace(model=model, tensors=[four] if name == "decode" else [eight]))
        old = SimpleNamespace(model=model, matrices={"0.o": four}, container=SimpleNamespace(source=source))
        for codes, scales in ((1, 0), (0, 1)):
            with self.subTest(codes=codes), self.assertRaisesRegex(Refused, "8-bit"):
                tune_file.places(old, {"0.o": (bytes([codes]) * 4, bytes([scales]) * 8)})
        self.assertEqual(len(tune_file.places(old, {"0.o": (bytes(4), bytes(8))})), 2)
        zeros = tensor("0.down", 8, 128, 64)
        zeros.quantization.vector = lambda i: (30, 2) if i == 3 else (64, 2)
        for eight in (tensor("0.down", 8, 24, None), zeros):
            with self.subTest(place=eight.place), self.assertRaisesRegex(Refused, "8-bit"):
                tune_file.places(old, {"0.o": (bytes(4), b"1" + bytes(7))})


@unittest.skipUnless(READY, "tune needs PyTorch")
class Tune(unittest.TestCase):
    def setUp(self):
        engine.prepare("cpu", 1)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / "new.litertlm"

    def round(self, turned, row=False, kind="llama"):
        weights = tensors(kind)
        if turned:
            del weights["lm_head.weight"]
        write_original(self.folder, kind, weights, **({"tie_word_embeddings": turned} if kind == "llama" else {}))
        path = self.folder / "old.litertlm"
        args = ["--rounding", "text", "--scales", "row"] if row or turned else ["--scales", "32"]
        if turned:
            args += ["--spread", "--form", "attention.rows"]
        # Make prompt scales independent so leaving a graph behind can be tested.
        with mock.patch.object(pack, "SHARED", ("<i8",)), mock.patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4):
            code, told = run_model(self.folder, path, "--bits", "4", "--context", "256", "--threads", "1", *args)
        self.assertEqual(code, 0, told)
        return read_lm.read(path)

    def teacher(self, slots=256):
        return engine.Original(read_hf.read_model(self.folder, slots), "cpu")

    def training(self, old, groups=1, again=False, rate=.003, pieces=48):
        tune.check_type(self.folder)
        teacher = self.teacher(old.config.cache)
        pieces = tune.pieces([np.random.default_rng(7).integers(0, 128, 4096).tolist()], 64, pieces)
        aims = teacher.targets(pieces)
        teacher.rest()
        student = engine.Student(old, teacher)
        source = read_hf.read_model(self.folder, old.config.cache)
        if old.section.items.get("model_spread"):
            source = spread.turned(source)[0]
        plan = tune_plan.choose(old.config, tune_plan.sizes(old.matrices), 64, len(pieces), 0, "cpu", 8e9)
        own = plan.groups[0].stop
        plan = replace(plan, groups=tuple(range(i * own // groups, (i + 1) * own // groups) for i in range(groups)), checkpoint=again)
        student.ready(again)
        options = tune.Settings(rate=rate, start=.97, gain_rate=.001)
        return Training(student, source, pieces, aims, plan, options, Save(None, "", 0))

    def test_every_type(self):
        """The decoder on tensors gives the numbers of the file, and the distance falls, whatever the layers are."""
        from fast.hf_config import TYPES

        found = {}
        for kind in sorted(set(TYPES) - {"llama", "dory2"}):
            for rate in (.003, 0.):
                with self.subTest(kind=kind, rate=rate), tempfile.TemporaryDirectory() as folder:
                    self.folder, self.path = Path(folder), Path(folder, "new.litertlm")
                    try:
                        write_original(self.folder, kind)
                        tune.check_type(self.folder)
                    except Refused:
                        found[kind] = "refused"
                        continue
                    old = self.round(False, kind=kind)
                    training = self.training(old, rate=rate, pieces=16, again=bool(rate))
                    self.assertTrue(engine.prove(training.student, training.batch[0][0], 1))
                    before, after, _ = training.run(24)
                    # With rate 0 only the gains move. The two pieces held back may then lose a hair: 0.0325 to 0.0331 for qwen3_moe's stand-in.
                    self.assertLess(after, before if rate else before * 1.05)
                    changes = training.student.changes()
                    moved = any(x != old.matrices[n].codes(0, old.matrices[n].shape[0]) for n, (x, y) in changes.items() if y)
                    self.assertEqual(moved, bool(rate))
                    notes = {"made_with": "tune 24 steps", "model_tuned": "tune 24 steps", "trained_sha256": tune_file.fingerprint(changes)}
                    tune_file.write(self.path, old, changes, notes)
                    tune_file.verify(self.path, old, changes, notes)
                    line = compare_with_original(File(self.path), self.folder, 1)
                    self.assertTrue(line.passed, line.sentence)
                    found[kind, rate] = f"{before:.4g} {after:.4g}"
        print("TYPES", found, flush=True)

    def check(self, turned, row=False):
        old = self.round(turned, row)
        training = self.training(old)
        student = training.student
        tokens = sum([p for p, _ in training.batch[:4]], [])
        self.assertTrue(engine.prove(student, tokens, 1))
        if turned:
            student.parts["0.o"].state["codes"].zero_()
            self.assertFalse(engine.prove(student, tokens, 1))
            student.load()
        before, after, _ = training.run(0)
        self.assertEqual(before, after)
        for name, (x, y) in student.changes().items():
            m = old.matrices[name]
            self.assertEqual(x, m.codes(0, m.shape[0]))
            self.assertEqual(y, m.scales(0, m.shape[0]))
        before, after, _ = training.run(200)
        self.assertGreater(training.measure("again"), 0)
        changes = student.changes()
        print(f"RESULT turned={turned} row={row} {before} {after}", flush=True)
        self.assertLess(after, before * .98)
        self.assertTrue(any(x != old.matrices[n].codes(0, old.matrices[n].shape[0]) for n, (x, y) in changes.items() if y))
        notes = {"made_with": "tune 200 steps, text sample", "model_tuned": "tune 200 steps"}
        notes["trained_sha256"] = tune_file.fingerprint(changes)
        tune_file.write(self.path, old, changes, notes)
        tune_file.verify(self.path, old, changes, notes)
        new = read_lm.read(self.path)
        self.assertTrue(engine.prove(self.training(new).student, tokens, 1))
        line = compare_with_original(File(self.path), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        shift = max(np.max(np.abs(tune_file.values(new.matrices[n]) - tune_file.values(old.matrices[n]))) /
                    np.abs(tune_file.values(old.matrices[n])).mean() for n in student.norms)
        print(f"{line.sentence}, largest relative norm move {shift:.6g}")
        for name in ("head", "embed"):
            self.assertEqual(tune_file.values(old.matrices[name]).tobytes(), tune_file.values(new.matrices[name]).tobytes())
        data = self.path.read_bytes()
        if not turned and not row:
            self.damaged(old, changes, notes)
        scale = old.matrices["0.q"].scales_at
        for at in (scale, old.matrices["0.q"].at, old.matrices["norm"].at):
            with self.subTest(at=at):
                self.path.write_bytes(data[:at] + bytes([data[at] ^ 1]) + data[at + 1:])
                self.assertFalse(compare_with_original(File(self.path), self.folder, 1).passed)
                self.assertRaises(Refused, tune_file.verify, self.path, old, changes, notes)
        if turned:
            graph = old.model.signature(f"prefill_{max(old.lengths)}").graph
            tensor = next(t for t in graph.tensors if t.name in ("0.q", "0.qkv"))
            start, count = tensor.quantization.vector(2)
            self.assertNotEqual(start, scale)
            end = start + 4 * count
            self.path.write_bytes(data[:start] + bytes(old.container.source.read(start, end - start)) + data[end:])
            self.assertRaisesRegex(Refused, "prompt graph", tune_file.check_trained, self.path, notes["trained_sha256"])
            self.assertRaisesRegex(Refused, "tuned scales", tune_file.verify, self.path, old, changes, notes)

    def damaged(self, old, changes, notes):
        """Even refreshed section hashes should not hide a scale from another row."""
        codes, scales = changes["0.q"]
        block = len(scales) // old.matrices["0.q"].shape[0]
        other = scales[block:] + scales[:block]
        bad = self.folder / "wrong.litertlm"
        tune_file.write(bad, old, changes | {"0.q": (codes, other)}, notes)
        line = compare_with_original(File(bad), self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("places", line.sentence)
        m = old.matrices["0.q"]
        for i, wrong in enumerate((bytes(m.shape[1] // 2) + codes[m.shape[1] // 2:], changes["1.q"][0])):
            bad = self.folder / f"wrong{i}.litertlm"
            moved = changes | {"0.q": (wrong, scales)}
            tune_file.write(bad, old, moved, notes | {"trained_sha256": tune_file.fingerprint(moved)})
            self.assertFalse(compare_with_original(File(bad), self.folder, 1).passed)

    def test_row(self):
        self.check(True)

    def test_plain_row(self):
        self.check(False, True)

    def test_resume(self):
        old = self.round(False)
        one = self.training(old)
        first_kl, single, _ = one.run(100)
        self.assertLess(single, first_kl)
        training = self.training(old, 2, True)
        before, after, _ = training.run(64)
        self.assertLess(after, before)
        self.assertEqual(first_kl, before)
        print(f"64 steps per group, KL from {before} to {single} with one, {after} with two")
        expected = training.student.changes()
        state = self.folder / "state"
        save = Save(state, "same", 1e9)
        first = self.training(old, 2, True)
        first.save = save
        step = first.step

        def stop(i, *args):
            if i == 28:
                save.stop = True
            return step(i, *args)

        with mock.patch.object(first, "step", stop), self.assertRaises(KeyboardInterrupt):
            first.run(64)
        self.assertTrue(state.exists())
        second = self.training(old, 2, True)
        second.save = Save(state, "same", 1e9)
        self.assertEqual(second.run(64)[:2], (before, after))
        self.assertEqual(expected, second.student.changes())
        for path, changes in ((self.path, expected), (self.folder / "again.litertlm", second.student.changes())):
            tune_file.write(path, old, changes, {"made_with": "tune 128 steps"})
        self.assertEqual(self.path.read_bytes(), (self.folder / "again.litertlm").read_bytes())

    def test_short_questions(self):
        from fast.short_questions import counted, made

        questions = made(1500)
        pairs = [tuple(sorted(int("".join(d for d in x if d.isdigit())) for x in q.split() if any(d.isdigit() for d in x))) for q in questions]
        self.assertEqual(len(set(pairs)), 1500)
        self.assertFalse(set(pairs) & counted())
        self.assertEqual(questions, made(1500))

    def test_learned_positions(self):
        from test_classic import checkpoint

        checkpoint(self.folder, "gpt2")
        model = self.teacher()
        prompts = [[3, 5], [1, 2, 4, 6], [7, 9]]
        alone = [tensor_writing.replies(model, [p], 5)[0] for p in prompts]
        self.assertEqual(tensor_writing.replies(model, prompts, 5), alone)

    def test_phi_bias(self):
        from test_classic import checkpoint, logits

        raw, weights = checkpoint(self.folder, "phi")
        model = self.teacher()
        tokens = [3, 5, 6]
        hidden, = model.targets([tokens])
        model.rest()
        np.testing.assert_allclose(model.scores(hidden).numpy(), logits(raw, weights, tokens), atol=1e-5)

    def test_glimmer_cap(self):
        from muse_glimmer_model import checkpoint, forward

        raw, weights = checkpoint(self.folder)
        model = self.teacher(128)
        tokens = [3, 5, 6]
        hidden, = model.targets([tokens])
        expected = forward(raw["text_config"], weights, np.array(tokens))
        np.testing.assert_allclose(model.scores(hidden).numpy(), expected, atol=1e-5)

    def test_answers(self):
        """The likeliest replies with caches are those of whole readings, in one batch or alone, with every kind of layer."""
        prompts = [[5, 6, 7], [8, 9], [1, 2, 3, 4], [11, 12, 13], [3]]
        for kind in "llama", "qwen3_5_text", "qwen3_5_moe_text", "lfm3", "nanbeige", "relic", "k2_horizon":
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as folder:
                self.folder = Path(folder)
                write_original(self.folder, kind)
                teacher = self.teacher()
                alone = []
                for prompt in prompts:
                    x = list(prompt)
                    with torch.no_grad():
                        for _ in range(8):
                            x.append(int(teacher.scores(teacher.hidden(torch.tensor([x]))[0, -1]).argmax()))
                    alone.append(x)
                for most in tensor_writing.ALONE, 1:
                    with mock.patch.object(tensor_writing, "ALONE", most):
                        self.assertEqual([x for x, _ in tensor_writing.replies(teacher, prompts, 8)], alone)
                stops = {alone[0][5], alone[1][3]}
                found = teacher.answered(prompts, stops, 8)
                self.assertGreaterEqual(len(found), 2)
                for x in found:
                    whole = next(y for y in alone if y[: len(x)] == x)
                    self.assertIn(x[-1], stops)
                    self.assertFalse(stops & set(x[next(len(p) for p in prompts if whole[: len(p)] == p) : -1]))

    def test_long_replies(self):
        self.round(False)
        teacher, ends = self.teacher(), {2, 9}
        prompts = [[5, 6, 7], [8, 9], [1, 2, 3, 4]]
        found = teacher.answered(prompts, ends, 12, sample=True)
        for prompt, x in zip(prompts, found, strict=True):
            self.assertEqual(x[: len(prompt)], prompt)
            reply = x[len(prompt) :]
            self.assertTrue(len(reply) == 12 or reply[-1] in ends, reply)
            self.assertFalse(ends & set(reply[:-1]))
        self.assertTrue(torch.are_deterministic_algorithms_enabled())

    def test_joined(self):
        """The joined arithmetic of a card gives the plain numbers, with the same noise."""
        from fast import tune_joined
        from fast.tune_steps import Matrix

        for block in 0, 8:
            original, scales = torch.randn(24, 64) * .1, torch.full((24, 64 // block if block else 1), .02)
            both = []
            for joined in None, (tune_joined.weight, tune_joined.update):
                codes = (original.view(*scales.shape, -1) / scales[..., None]).view(24, 64).round().clamp(-8, 7).to(torch.int8)
                m = Matrix(codes, scales.clone(), block)
                m.begin(original, .9)
                m.joined = joined
                for t in range(1, 6):
                    torch.manual_seed(t)
                    grad = torch.randn(24, 64, dtype=torch.bfloat16) * 1e-4
                    m.move = t, .02, .001, torch.tensor([1 - .9**t, 1 - .99**t, .02, .001]).unbind()
                    m.update(grad)
                both.append((m.weight(torch.bfloat16), m.state))
            (a, x), (b, y) = both
            self.assertLess((x["u"] != y["u"]).float().mean(), .01)
            self.assertLessEqual((x["u"].int() - y["u"].int()).abs().max(), 1)
            self.assertLess((a != b).float().mean(), .01)
            for name in ("m", "rows", "cols", "gain", "first", "second"):
                self.assertTrue(torch.allclose(x[name].float(), y[name].float(), rtol=1e-2 if name == "m" else 1e-4, atol=1e-9), name)

    def test_16_bit_products(self):
        training = self.training(self.round(True))
        student = training.student
        part = list(zip(*training.learn[:4]))
        plain = student.distance(*part)
        for m in student.parts.values():
            m.products = torch.bfloat16
        self.assertLess(abs(student.distance(*part) / plain - 1), .05)
        student.begin(training.source, range(training.student.old.config.layers), .97)
        found = []
        for products in None, torch.bfloat16:
            for m in student.parts.values():
                m.products = products
            student.distance(*part, (1, 0., 0.))
            found.append({n: m.state["m"].float().clone() for n, m in student.parts.items()})
            for m in student.parts.values():
                m.state["m"].zero_()
        for name, x in found[0].items():
            self.assertGreater(torch.nn.functional.cosine_similarity(x.flatten(), found[1][name].flatten(), 0), .99, name)

    def test_text_of_its_own(self):
        """A request that is held back is held back in every reply and with all texts that begin like it."""
        self.round(False)
        options = tune.Settings(length=32, count=32, own=.5, asked=0, told=0, replies=400, begun=1200, held=40)
        longer = [([1 + i % 100, 5], i % 196 % 8 == 7) for n in (400, 1200) for i in range(n)]
        teacher = mock.Mock(written=lambda *a: [[120] * 32] * 16, answered=lambda prompts, *a, **k: [p + [100 + (j % 196 % 8 == 7)] * 30 for part in (prompts[:400], prompts[400:]) for j, p in enumerate(part)])
        batch, held = tune.own_text(self.folder / "x", teacher, {2}, [[110] * 32] * 16, [3], 16, [], longer, options)
        self.assertEqual(held, 40)
        self.assertFalse(any(101 in piece for piece in batch[:-held]))
        self.assertTrue(any(101 in piece for piece in batch[-held:]))
        self.assertFalse(any(100 in piece for piece in batch[-held:]))
        again = tune.own_text(self.folder / "x", None, None, [[110] * 32] * 16, [3], 16, [], longer, options)
        self.assertEqual((batch, held), again)
        # The text of another original, or replies to other requests, are not taken for these.
        other = mock.Mock(written=lambda *a: [[121] * 32] * 16, answered=teacher.answered)
        batch, _ = tune.own_text(self.folder / "x", other, {2}, [[110] * 32] * 16, [3], 16, [], longer, options, (), "another original")
        self.assertTrue(any(121 in piece for piece in batch))
        self.assertFalse(any(120 in piece for piece in batch))
        turned = [(tokens[::-1], back) for tokens, back in longer]
        self.assertRaises(AttributeError, tune.own_text, self.folder / "x", None, None, [[110] * 32] * 16, [3], 16, [], turned, options, (), "another original")
        more = tune.grown(tune.CARD, 50, 2048)
        self.assertEqual(more.count - round(more.count * more.own), tune.CARD.count - round(tune.CARD.count * tune.CARD.own))
        self.assertGreaterEqual(more.replies, tune.CARD.replies)
        self.assertEqual(tune.grown(tune.CARD, 5, 2048), tune.CARD)
        self.assertEqual(tune.first_words("Write a C function that reverses", 2), "Write a")
        self.assertEqual(tune.first_words("冷蔵庫が冷える仕組みを", 2), "冷蔵庫が")

    def test_every_piece_begins_like_a_conversation(self):
        talks = [[5, *range(10, 40)], [5, *range(40, 90)]]
        for start in ([], [1]):
            found = tune.pieces(talks, 8, 100, start)
            self.assertEqual({tuple(piece[:1]) for piece in found}, {(1,) if start else (5,)})
            self.assertEqual({len(piece) for piece in found}, {8})
            self.assertEqual((found[0][1:], found[-1][1:]), (talks[0][:7] if start else talks[0][1:8], [*range(83, 90)]))
        self.assertEqual(tune.packed([[5, 6, 7], [5, 8, 9, 10], [5, 11], [5, 12, 13]], 6, [1]), [[1, 5, 6, 7, 5, 8], [1, 5, 11, 5, 12, 13]])
        self.assertEqual(tune.packed([[5, 6, 7], [5, 8, 9, 10], [5, 11]], 6), [[5, 6, 7, 5, 8, 9]])

        notes = metadata.LlmMetadata()
        file = lambda: SimpleNamespace(sections=[(pack.KIND.LlmMetadataProto, None, 0, 1 << 20)], bytes=notes.SerializeToString())
        self.assertEqual(tune.start_of(file(), None), [])
        notes.start_token.token_str = "<s>"
        self.assertEqual(tune.start_of(file(), SimpleNamespace(ids={"<s>": 3})), [3])
        notes.start_token.token_ids.ids.append(4)
        self.assertEqual(tune.start_of(file(), None), [4])

    def test_the_start_token_stands_in_front_of_all_texts(self):
        old = self.round(False)
        options = tune.Settings(length=32, count=16, own=.25, asked=40, told=8, replies=12, begun=6)

        def sample(start):
            with mock.patch.object(tune, "start_of", return_value=start):
                return tune.sample(SimpleNamespace(text=None), self.folder, File(Path(old.container.source.name)), old.config, options)

        plain, begun = sample([]), sample([3])
        rows = lambda found: [found[1], *found[3], *(row for row, _ in found[4])]
        self.assertEqual((begun[-1], rows(begun)), ([3], [[3, *row] for row in rows(plain)]))
        self.assertEqual({(piece[0], len(piece)) for piece in begun[0]}, {(3, 32)})
        teacher = mock.Mock(written=lambda front, length, count: [front + [9] * (length - len(front))] * count, answered=lambda prompts, *a, **k: [p + [8] * 4 for p in prompts])
        batch, _ = tune.own_text(self.folder / "x", teacher, {2}, *begun[:-1], options, begun[-1])
        self.assertEqual({piece[0] for piece in batch}, {3})

    def test_requests(self):
        from fast.short_questions import told

        found = json.loads(tune.REQUESTS.read_text(encoding="utf-8"))
        texts = [text for texts in found.values() for text in texts]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertTrue(all(len(texts) >= 8 and all(t.strip() == t and t for t in texts) for texts in found.values()))
        talks = told(40)
        self.assertEqual(talks, told(40))
        self.assertTrue(all([m["role"] for m in talk] == ["user", "assistant", "user"] and "{" not in str([m["content"] for m in talk]) for talk in talks))

    def test_scales(self):
        from fast.quantize import as_stored

        x = np.geomspace(1e-7, 1., 10000).astype("f4")
        self.assertTrue(np.array_equal(as_stored(x), stored(torch.tensor(x)).numpy()))

    def test_blocks(self):
        self.check(False)

    def test_open_cache(self):
        with mock.patch("fast.hf_config.choose_context", return_value=257):  # a prime: the runtime puts the length in its place
            old = self.round(False)
        self.assertEqual(old.config.cache, 257)
        parser = ArgumentParser()
        tune.add_tune_command(parser.add_subparsers())
        args = parser.parse_args(["tune", old.container.source.name, str(self.path), "--original", str(self.folder), "--threads", "1"])
        args.steps = 0
        with mock.patch.object(tune, "CPU", tune.Settings(length=32, count=16, own=.25, asked=40, told=8, replies=12, begun=6)):
            self.assertEqual(args.run(args), 0)

    def test_no_improvement(self):
        old = self.round(False)
        parser = ArgumentParser()
        tune.add_tune_command(parser.add_subparsers())
        args = parser.parse_args(["tune", old.container.source.name, str(self.path), "--original", str(self.folder), "--threads", "1"])
        args.steps = 0
        with mock.patch.object(tune, "CPU", tune.Settings(length=32, count=16, own=.25, asked=40, told=8, replies=12, begun=6)):
            self.assertEqual(args.run(args), 0)  # the proof alone
            self.assertFalse(self.path.exists())
            args.steps = 1
            with mock.patch.object(Training, "measure", side_effect=[1., 2.]):
                self.assertEqual(args.run(args), 1)
            with mock.patch.object(tune, "compare_prompts", return_value=Line(False, "no prefix")), mock.patch.object(tune, "fit") as fit:
                self.assertRaisesRegex(Refused, "no prefix.*--layers-from", args.run, args)
            fit.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_run_that_breaks(self):
        training = self.training(self.round(False))
        with mock.patch.object(training, "step", side_effect=[1.] * 5 + [float("nan")]):
            before, after, _ = training.run(64)
        self.assertGreater(before, 0)
        self.assertEqual(after, float("inf"))

    def test_room(self):
        from fast.record import Config

        for l, d, h, f, v, room in ((28, 2048, 16, 6144, 151936, 13), (36, 2560, 32, 9728, 151936, 15), (32, 4096, 32, 14336, 128256, 23)):
            c = Config(l, d, h, 8, 128, f, v, 4096, 10000., 1e-6, qk_norm="before")
            weights = {name: (shape, 32) for name, shape in read_hf.shapes(c).items()}
            plan = tune_plan.choose(c, weights, 128, 128, 0, "cuda", room * 1e9)
            self.assertLessEqual(plan.device, room * 1e9)
            self.assertEqual([i for group in plan.groups for i in group], list(range(l)))
            self.assertRaises(Unusable, tune_plan.choose, c, weights, 128, 128, 0, "cuda", 1e9)

    def test_texts_at_once(self):
        """A room with a fraction gives a whole number of texts."""
        from fast.record import Config

        c = Config(52, 2048, 16, 2, 128, 6144, 130560, 4096, 10000., 1e-6)
        model = SimpleNamespace(device=SimpleNamespace(type="cuda"), original=SimpleNamespace(config=c), dtype=torch.float16, room=7.5e9)
        with mock.patch.multiple(torch.cuda, memory_allocated=lambda: 0, memory_reserved=lambda: 0, mem_get_info=lambda: (90 << 30, 96 << 30)):
            texts = tensor_writing.together(model, 640)
        self.assertIsInstance(texts, int)
        self.assertTrue(16 < texts < 256, texts)

    def test_what_is_measured_is_what_the_file_holds(self):
        """The factors of the experts' rows are in the scales, rounded as the file holds them, before the end is measured. A stop between two groups keeps them."""
        root = self.folder
        for kind in ("qwen3_5_moe_text", "minicpm5_moe"):
            with self.subTest(kind):
                self.folder = root / kind
                self.folder.mkdir()
                old = self.round(False, kind=kind)
                one = self.training(old, 2, True)
                _, after, _ = one.run(20)
                changes = one.student.changes()
                self.assertTrue(any(name.endswith("_scales") and value[0] != old.matrices[name].tensor.values().tobytes() for name, value in changes.items()))
                tune_file.write(self.path, old, changes, {"made_with": "tune 40 steps"})
                self.assertEqual(self.training(read_lm.read(self.path), 2, True).measure("of the file"), after)
                state = self.folder / f"state.{kind}"
                first = self.training(old, 2, True)
                first.save, step = Save(state, "same", 1e9), first.step

                def stop(i, *args):
                    if first.student.moments and i == 5 and stop.groups:
                        first.save.stop = True
                    stop.groups += i == 19
                    return step(i, *args)

                stop.groups = 0
                with mock.patch.object(first, "step", stop), self.assertRaises(KeyboardInterrupt):
                    first.run(20)
                second = self.training(old, 2, True)
                second.save = Save(state, "same", 1e9)
                self.assertEqual(second.run(20)[1], after)
                self.assertEqual(second.student.changes(), changes)
                self.path.unlink()

    def test_no_scale_below_the_least(self):
        """A GPU raises a smaller scale, and the file would then compute something else than was measured."""
        least = LEAST_BLOCK_SCALE
        for block, scales in ((0, torch.tensor([[least], [1.]])), (32, torch.tensor([[least, 1.], [1., 1.]]))):
            found = learned(scales, torch.tensor([-.5, -.5]), block)
            self.assertEqual(found.min(), least)
            self.assertLess(found.max(), 1)

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "a Windows machine has no SIGHUP")
    def test_a_closed_window_is_a_stop(self):
        """Under nohup the signal is ignored, and stays so."""
        self.addCleanup(signal.signal, signal.SIGHUP, signal.getsignal(signal.SIGHUP))
        for before, stops in ((signal.SIG_DFL, True), (signal.SIG_IGN, False)):
            signal.signal(signal.SIGHUP, before)
            save = Save(self.folder / "state", "x", 1e9)
            with save.listening():
                os.kill(os.getpid(), signal.SIGHUP)
                self.assertEqual(save.stop, stops)
            self.assertEqual(signal.getsignal(signal.SIGHUP), before)

    def test_a_matrix_in_8_bits(self):
        """The gates of LFM3 always keep 8 bits. They rest, and the others learn."""
        old = self.round(False, kind="lfm3")
        def frozen(file):
            return {n: (m.codes(0, m.shape[0]), m.scales(0, m.shape[0])) for n, m in file.matrices.items()
                    if n.partition(".")[0].isdigit() and m.bits == 8}

        eight = frozen(old)
        self.assertTrue(eight)
        training = self.training(old, pieces=16)
        self.assertTrue(engine.prove(training.student, training.batch[0][0], 1))
        before, after, _ = training.run(24)
        self.assertLess(after, before)
        changes = training.student.changes()
        self.assertFalse(changes.keys() & eight.keys())
        notes = {"made_with": "tune 24 steps", "model_tuned": "tune 24 steps", "trained_sha256": tune_file.fingerprint(changes)}
        tune_file.write(self.path, old, changes, notes)
        tune_file.verify(self.path, old, changes, notes)
        new = read_lm.read(self.path)
        self.assertEqual(frozen(new), eight)

    def test_a_matrix_in_2_bits(self):
        old = self.round(False)
        matrices = dict(old.matrices) | {"1.down": mock.Mock(bits=2)}
        a = mock.Mock(room=None, minutes=None, steps=None, old=self.folder / "old.litertlm", new=self.path, json=None, model=str(self.folder))
        with mock.patch.object(tune.read_lm, "read", return_value=mock.Mock(matrices=matrices, container=old.container, config=old.config)):
            self.assertRaisesRegex(Refused, "1 of its matrices in 2 bits, first of all down of layer 1", tune.run, a)

    def test_experts(self):
        """All experts in a few products give what one after the other gives, slopes included. Without a gate they are refused."""
        from fast import tensor_moe, tensor_reading

        write_original(self.folder, "qwen3_5_moe_text")
        source = read_hf.read_model(self.folder, 256)
        c, teacher = source.config, engine.Original(source, "cpu")
        weights = tensor_reading.Weights(source, "cpu")

        def one_by_one(x):
            rows, act = x.flatten(0, 1), engine.reference.ACTIVATIONS[c.activation]
            order, shares = tensor_moe.route(weights("1.expert_router").times(rows), c.mixture, None)
            gate, up, down = (weights.bank(f"1.expert_{p}") for p in ("gate", "up", "down"))
            said = lambda e, y: (act(y @ gate[e].T) * (y @ up[e].T)) @ down[e].T
            return torch.stack([sum(s * said(e, y) for e, s in zip(o.tolist(), share)) for y, o, share in zip(rows, order, shares)]).view(x.shape)

        torch.manual_seed(2)
        for shape in ((1, 1), (2, 3), (3, 64)):
            x = torch.randn(*shape, c.hidden, requires_grad=True)
            results = [found(x) for found in (one_by_one, weights("1.moe"), teacher("1.moe"))]
            slopes = [torch.autograd.grad(y.square().sum(), x)[0] for y in results]
            for one, *others in (results, slopes):
                for other in others:
                    self.assertLess((one - other).abs().max() / one.abs().max(), 1e-5)
        order = torch.tensor([[0, 1]] * 60 + [[2, 0]] * 4)
        places = tensor_moe.Places(order, 8)
        self.assertGreater(len(places.who), 0)
        rows = torch.arange(1., 65.)[:, None]
        spread = places.spread(rows).flatten(0, 1)
        self.assertEqual(spread[places.at].flatten().tolist(), rows[places.token].flatten().tolist())
        self.assertEqual(int((spread != 0).sum()), order.numel())
        experts = torch.cat((torch.arange(8), places.who))[places.at // places.run]
        self.assertEqual(experts.tolist(), order[places.token, places.place].tolist())
        with mock.patch.object(read_hf, "read_settings", return_value=(None, None, replace(c, mixture=replace(c.mixture, gate=False)))):
            self.assertRaisesRegex(Refused, "experts", tune.check_type, self.folder)


if __name__ == "__main__":
    unittest.main(verbosity=2)

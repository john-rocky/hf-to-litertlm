"""Round small expert checkpoints and compare the file with a token-by-token calculation and with the released CPU runtime."""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fast import by_inputs, model, model_rounding, read_hf, read_lm, reference
from fast.check_file import File
from fast.check_model import Numbers
from fast.container import Container
from fast.expert_weights import Bank
from fast.grouped_experts import grouped
from fast.quantize import block_scales, signed_codes
from fast.text_inputs import Reading
from tests.test_expert_weights import H, K, N, PARTS, checkpoint
from tests.test_original import LAYERS, VOCAB, Folder, run_model, write_original


def ordered(w):
    # The first post-attention norm then sees just the token table, with six directions in it.
    rng = np.random.default_rng(13)
    w["model.embed_tokens.weight"][:] = rng.normal(size=(VOCAB, 6)) @ rng.normal(size=(6, H)) * .05
    w["model.layers.0.linear_attn.out_proj.weight"][:] = 0


def inputs(original):
    table = original.weights["embed"].rows(0, VOCAB)
    gain = np.frombuffer(original.vectors["0.post_norm"].codes(0, 1), "<f4")
    return table / np.sqrt(np.square(table).mean(1, keepdims=True) + original.config.norm_eps) * gain


def stored(matrices, part, layer=0):
    name = f"{layer}.expert_{part}"
    codes, scales = (matrices[name + suffix] for suffix in ("_codes", "_scales"))
    rows, width = codes.shape
    raw = np.frombuffer(codes.codes(0, rows), "i1")
    wide = np.column_stack(((raw << 4) >> 4, raw >> 4)).reshape(-1, N, width)
    gain = np.frombuffer(scales.codes(0, rows), "<f2").reshape(len(wide), N, -1)
    return wide.swapaxes(0, 1), gain.swapaxes(0, 1)


def independently(x, weights, e, block):
    """Accumulate in double precision, one outer product at a time. No calls to the tool's router, activation, clipping, sampling or mixing."""
    gate, up, down = (weights["0.expert_" + part][e].astype("f8") for part in PARTS)
    common = np.zeros((H, H))
    prior = np.zeros((len(gate), len(gate)))
    own, behind, chosen = common.copy(), prior.copy(), []
    sample = set(np.linspace(0, x.size // H - 1, min(2048, x.size // H), dtype=int))
    index = 0
    for piece in x.astype("f8"):
        size = np.sqrt(np.square(piece).mean(1))
        median = np.median(size)
        for i, row in enumerate(piece):
            scale = 32 * (median / size[i]) ** 2 if i == 0 else min(1, 3 * median / size[i]) ** 2
            common += scale * np.outer(row, row)
            a = gate @ row
            g = a / (1 + np.exp(-a)) * (up @ row)
            if index in sample:
                prior += np.outer(g, g)
            index += 1
            scores = weights["0.expert_router"] @ row
            best = sorted(range(N), key=lambda j: -scores[j])[:K]
            if e in best:
                square = (np.exp(scores[e]) / sum(np.exp(scores[j]) for j in best)) ** 2
                chosen.append(square)
                own += square * np.outer(row, row)
                behind += square * np.outer(g, g)

    def prepare(a, b):
        n = len(chosen)
        h = (n * a + 4096 * b * (a.trace() / b.trace())) / ((n + 4096) * sum(chosen)) if n else b
        return by_inputs.Inputs(h.astype("f4"), block, .2, half=True)

    front = prepare(own, common)
    return [by_inputs.round_rows(w.astype("f4"), h) for w, h in ((gate, front), (up, front), (down, prepare(behind, prior)))]


def in_strips(function, *args, **kwargs):
    with patch.object(np, "matmul", wraps=np.matmul) as products:
        result = function(*args, **kwargs)
    # A full pass has at most one product per panel. Each new strip reuses earlier panels.
    assert products.call_count > 544 // 32, "No extra products for later strips"
    return result


def row_panels():
    rng = np.random.default_rng(97)
    x = rng.standard_normal((150, 544), dtype="f4")
    inputs = by_inputs.Inputs(x.T @ x, 0, .2, half=True)
    w = rng.standard_normal((133, 544), dtype="f4")
    with patch.object(by_inputs, "STRIP", 544):
        expected = by_inputs.whole_rows(np.pad(w, ((0, 512 - len(w)), (0, 0))), inputs)
    for got, full in zip(in_strips(by_inputs.round_rows, w, inputs), expected, strict=True):
        assert got.tobytes() == full[:len(w)].tobytes()

    # A change to the costs can break a tie even when today's winner is the same.
    w = rng.standard_normal((544, 1, 512), dtype="f4")
    scales = rng.uniform(.1, .4, (3, 512)).astype("f4")
    args = w, np.zeros_like(w), inputs.root, scales
    with patch.object(by_inputs, "STRIP", 544):
        expected = by_inputs.try_scales(*args, step=32)
    for got, full in zip(in_strips(by_inputs.try_scales, *args, step=32), expected, strict=True):
        assert got.tobytes() == full.tobytes()


class Experts(Folder):
    def setUp(self):
        super().setUp()
        self.pieces = np.random.default_rng(117).integers(3, 98, (9, 256))
        self.pieces[:, 0] = 1

    def write(self, tag, scales=None, threads=1, lengths=None):
        path = self.folder / (tag + ".litertlm")
        more = [*(["--scales", scales] if scales else []), *(["--prompt-lengths", lengths] if lengths else [])]
        report = path.with_suffix(".json")
        with (patch.object(model, "text_pieces", return_value=self.pieces.tolist()), patch.object(model, "prove_graph", return_value=0),
              patch.object(model, "check_template", return_value=("", True, None))):
            status, output = run_model(self.folder, path, "--context", 256, "--threads", threads, "--bits", 4, "--rounding", "text", "--json", report, *more)
        self.assertEqual(status, 0, output)
        self.assertIn("every byte as computed", output)
        self.details = json.loads(report.read_text())
        self.assertIn("reading_experts", self.details["text_rounding_seconds"])
        self.assertIn("rounding_experts", self.details["text_rounding_seconds"])
        self.assertIn("tokens per expert", output)
        return path

    def test_numbers(self):
        w = checkpoint(self.folder, alter=ordered)
        x = inputs(read_hf.read_model(self.folder))[self.pieces]
        for block in (0, 32):
            matrices = read_lm.read(self.write(str(block), str(block) if block else None)).matrices
            self.assertEqual(self.details["experts"]["block"], block)
            e = 3
            for part, expected in zip(PARTS, independently(x, w, e, block), strict=True):
                with self.subTest(block=block, part=part):
                    q, s = stored(matrices, part)
                    np.testing.assert_array_equal(q[e], expected[0])
                    np.testing.assert_array_equal(s[e], expected[1])

    def test_new_tokens(self):
        w = checkpoint(self.folder, alter=ordered)
        x = inputs(read_hf.read_model(self.folder))[98:]

        def answer(weights):
            result = []
            for row in x:
                scores = w["0.expert_router"] @ row
                top = np.argsort(-scores)[:K]
                shares = np.exp(scores[top])
                y = np.zeros(H)
                for e, share in zip(top, shares / shares.sum()):
                    gate, up, down = (part[e] for part in weights)
                    g = gate @ row
                    y += share * (down @ (g / (1 + np.exp(-g)) * (up @ row)))
                result.append(y)
            return np.array(result)

        original = [w["0.expert_" + part] for part in PARTS]
        wanted = answer(original)
        for block in (0, 32):
            matrices = read_lm.read(self.write(str(block), "row" if not block else "32")).matrices
            plain, text = [], []
            for part, a in zip(PARTS, original):
                q, s = stored(matrices, part)
                text.append(q * np.repeat(s.astype("f4"), block or a.shape[-1], axis=2))
                flat = a.reshape(-1, a.shape[-1])
                scale = block_scales(flat, block, "error", half=True)
                raw = signed_codes(flat, scale, 4, block)
                codes = np.stack(((raw << 4) >> 4, raw >> 4), axis=-1).reshape(a.shape)
                plain.append(codes * np.repeat(scale, block or a.shape[-1], axis=1).reshape(a.shape))
            self.assertLess(np.linalg.norm(answer(text) - wanted), np.linalg.norm(answer(plain) - wanted))

    def test_scratch_space(self):
        checkpoint(self.folder)
        original = read_hf.read_model(self.folder)
        settings = SimpleNamespace(new=self.folder / "new.litertlm", threads=2, no_test=True, scales="32", table=8, output_bits=8)
        sizes = [w.shape for w in original.weights.values()]
        codes = sum(rows * cols // 2 for rows, cols in sizes)
        scales = LAYERS * 3 * N * 32 * H // 32 * 2
        factors = model_rounding.AT_ONCE * 4 * max(cols for rows, cols in sizes) ** 2
        inputs = 4 * H * (3 * self.pieces.size + H)
        with patch.object(model.pack, "need_room") as room, patch.object(model_rounding, "rounded_by_inputs"):
            model.Rounding(settings, self.pieces.tolist()).matrices(original, None)
        self.assertGreaterEqual(room.call_args_list[0].args[1], codes + scales + factors + inputs)
        self.assertGreaterEqual(room.call_args_list[1].args[1], 2 * (codes + scales))

    def test_block_fits_both_widths(self):
        checkpoint(self.folder, f=128, s=96)
        self.pieces = self.pieces[:2, :32]
        matrices = read_lm.read(self.write("fit_widths", "128")).matrices
        self.assertEqual(self.details["experts"]["block"], 64)
        self.assertEqual(self.details["scales"]["down"], 32)
        for part in PARTS:
            self.assertEqual(stored(matrices, part)[1].shape[-1], 2 if part == "down" else 1)

    def test_same_file(self):
        checkpoint(self.folder, fused=False, whole=True, sharded=True, dtype="BF16")
        self.pieces = self.pieces[:, :32]
        expected = self.write("one").read_bytes()
        self.assertEqual(self.write("four", threads=4).read_bytes(), expected)

        class Short(Reading):
            def __init__(self, *args):
                super().__init__(*args)
                self.together = 2

        with patch.object(by_inputs, "Reading", Short):
            self.assertEqual(self.write("together", threads=1).read_bytes(), expected)
        with patch.object(by_inputs, "PROCESS_ROWS", 1):
            self.assertEqual(self.write("processes", threads=2).read_bytes(), expected)

    def test_mixture_bytes(self):
        checkpoint(self.folder, fused=False, whole=True, sharded=True, dtype="BF16")
        self.pieces = self.pieces[:, :32]
        file = Container(self.write("mixture", lengths="128,64,16"))
        found = {s.kind: hashlib.sha256(file.data(s)).hexdigest() for s in file.sections if s.kind.startswith("TFLite")}
        self.assertEqual(found, {"TFLiteModel": "8260713e60d0673e899c5d039a606ee956aa2e7ab1d7d38d9cab5cde19df9de8",
                                 "TFLiteWeights": "2eb2ad98f351761e676b3d85b7c27f6fc34e56abe70884bc2e2e9bf53fc7f8e8"})

    def test_separate_up_and_down(self):
        from tests.test_nemotron_experts import make

        make(self.folder, "ME*-")
        self.pieces = self.pieces[:2, :32]
        expected = self.write("one").read_bytes()
        with patch.object(by_inputs, "PROCESS_ROWS", 1):
            self.assertEqual(self.write("processes", threads=2).read_bytes(), expected)

    def test_row_panels(self):
        # The command keeps the matrix library to one thread. With two, its blocks begin at other rows on some processors, and the last bits differ.
        done = subprocess.run([sys.executable, "-B", "-c", "from tests.test_expert_inputs import row_panels; row_panels()"], cwd=Path(__file__).parents[1],
                              env=os.environ | dict.fromkeys(("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_all_bfloat16_patterns(self):
        bits = np.arange(65536, dtype="<u2")
        full = (bits.astype("<u4") << 16).view("<f4")
        self.assertEqual(read_hf.from_bfloat16(bits).tobytes(), read_hf.without_dust(full).tobytes())

    def test_silent_and_unchosen(self):
        def silent(w):
            ordered(w)
            for layer in range(LAYERS):
                w[f"model.layers.{layer}.mlp.gate.weight"][:] = 0
            w["model.layers.0.mlp.experts.gate_up_proj"][0, :32] = 0

        weights = checkpoint(self.folder, alter=silent)
        matrices = read_lm.read(self.write("silent", "mixed")).matrices
        self.assertEqual(self.details["experts"]["unchosen"], LAYERS * (N - K))
        self.assertEqual(self.details["experts"]["fewest_tokens"], 0)
        self.assertEqual(self.details["experts"]["middle_tokens"], 0)
        x = inputs(read_hf.read_model(self.folder))[self.pieces]
        for part, (q, s) in zip(PARTS, independently(x, weights, 4, 0)):
            codes, scales = stored(matrices, part)
            np.testing.assert_array_equal(codes[4], q)
            np.testing.assert_array_equal(scales[4], s)
            self.assertTrue(np.all(scales > 0))
            if part == "gate":
                self.assertFalse(codes[0].any())
            if part == "down":
                w = weights["0.expert_down"][0]
                plain = block_scales(w, 0, "error", half=True)
                np.testing.assert_array_equal(scales[0], plain)
                np.testing.assert_array_equal((codes[0, :, ::2] & 15) | (codes[0, :, 1::2] << 4), signed_codes(w, plain, 4, 0))

    def test_forward(self):
        checkpoint(self.folder, fused=False)
        original = read_hf.read_model(self.folder)
        pieces = self.pieces[:3, :64]
        seen, get = [], Bank.expert

        def record(bank, e):
            seen.append((get_ident(), bank, e))
            return get(bank, e)

        class Scores(Reading):
            def weight(self, name, seen, piece=0):
                w = super().weight(name, seen, piece)
                if name == "head":
                    w.numbers = original.weights[name].rows(0, VOCAB)
                return w

            def steps(self, vectors, empty, seen, piece=0):
                for value in super().steps(vectors, empty, seen, piece):
                    if isinstance(value, np.ndarray) and value.shape == (len(vectors), VOCAB):
                        actual[piece] = value
                    yield value

        class Direct(Scores):
            def weight(self, name, seen, piece=0):
                if name.endswith(".moe"):
                    router = super().weight(name[:-3] + "expert_router", seen, piece)
                    matrix = lambda part, e: original.weights[name[:-3] + "expert_" + part].expert(e)
                    return lambda x: grouped(x, router.times(x), original.config.mixture, reference.ACTIVATIONS["silu"], matrix, pool)
                return super().weight(name, seen, piece)

        actual = np.empty((*pieces.shape, VOCAB), "f4")
        with ThreadPoolExecutor(4) as pool:
            with patch.object(Bank, "expert", record):
                list(Scores(original, pieces, pool, lambda _: None, together=2, threads=4))
            self.assertEqual(len(seen), 3 * N * LAYERS)
            self.assertEqual({thread for thread, _, _ in seen}, {get_ident()})
            for bank in {bank for _, bank, _ in seen}:
                self.assertEqual([e for _, b, e in seen if b is bank], bank.order)
            paused, actual = actual, np.zeros_like(actual)
            direct = Direct(original, pieces, pool, lambda _: None)
            c = original.config
            for i, tokens in enumerate(pieces):
                vectors = original.weights["embed"].rows(0, VOCAB)[tokens]
                list(direct.steps(vectors, np.zeros((c.kv_heads, len(tokens), c.head_dim), "f4"), [], i))
            # BLAS can use another accumulation order for a short last run of rows. Compare the logits relative to their RMS.
            self.assertLess(np.linalg.norm(actual - paused), 1e-4 * np.linalg.norm(actual))

    def test_cpu(self):
        import litert_lm as lm

        checkpoint(self.folder)
        self.pieces = self.pieces[:2, :64]
        path = self.write("cpu")
        original = read_hf.read_model(self.folder)
        c = original.config
        greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
        with (ThreadPoolExecutor(1) as pool, lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(self.folder),
                                                     max_num_tokens=256, enable_ynnpack=False) as engine):
            prompt = "word7"
            tokens = np.array(engine.tokenize(prompt))
            numbers = Numbers(File(path), original, pool, [len(tokens) - 1])
            places = np.arange(len(tokens))
            empty = np.zeros((c.kv_heads, len(tokens), c.head_dim), "f4")
            *_, scores = reference.decoder(c, numbers, numbers.vectors(tokens), places, places, np.tri(len(tokens), dtype="?"),
                                           lambda layer, q: empty.copy(), lambda layer: empty.copy(), history=reference.before_a_text(c), in_32_bits=True)
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=1) as session:
                session.run_prefill([prompt])
                answer = session.run_decode().texts[0]
            self.assertTrue(answer.strip())
            self.assertEqual(answer, engine.detokenize([int(scores[-1].argmax())]))

    def test_dense_bytes(self):
        write_original(self.folder, "llama")
        path = self.folder / "dense.litertlm"
        with patch.object(model, "text_pieces", return_value=[[3, 4, 7, 8], [3, 6, 8, 5]]):
            code, told = run_model(self.folder, path, "--rounding", "text", "--scales", "row", "--bits", 4, "--threads", 1, "--context", 256, "--prompt-lengths", "128,64,16")
        self.assertEqual(code, 0, told)
        file = Container(path)
        found = {s.kind: hashlib.sha256(bytes(file.data(s))).hexdigest() for s in file.sections if s.kind.startswith("TFLite")}
        self.assertEqual(found, {"TFLiteModel": "76d36e2fbc6e20315095d249678dd28dc45e41e1bcb3501d03a98099c3dc40d0",
                                 "TFLiteWeights": "26e8a56afc75fae6fb2c473647467e549d893f7b251ff2a95d50f562ccb03e09"})


if __name__ == "__main__":
    unittest.main()

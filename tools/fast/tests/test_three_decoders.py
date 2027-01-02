"""Compare saved prompt and decode graphs with raw checkpoint equations, including pictures."""
import json
from unittest.mock import patch

import numpy as np

from fast import chat_template, check_checkpoint, check_rounding, check_template, hf_config, precision, qwen_eye, read_hf, read_lm, simulate
from fast.check_file import File
from fast.errors import Refused
from fast.plans import plan_for
from fast.record import Config
from tests.test_granite import stored
from tests.test_original import Folder, run_model, write_original
from tests.test_qwen3_vl import square
from three_checkpoints import ERNIE, FOLDERS, SEED, VL, headers, published, small
from three_plain import logits


IDS = np.random.default_rng(59).integers(8, 128, 73)


def numbers(graph, t):
    if t.type != "INT4":
        return stored(t)
    start, size, _ = t.place
    raw = np.frombuffer(t.model.source.read(start, size), "i1").reshape(*t.shape[:-1], -1)
    if raw.ndim == 4:
        return raw
    split = np.stack(((raw << 4) >> 4, raw >> 4), -1).reshape(t.shape)
    scales = graph.tensors[t.quantization.table(5).number(0)].values().astype("f8")
    return (split.reshape(*scales.shape, -1) * scales[..., None]).reshape(t.shape)


def execute(model, prefix, length, embeddings=None, fault=None):
    """Pad partial prompts, keep the file's caches, then read the last token and two successors."""
    state, start = {}, 0
    while start < prefix + 2:
        prompt = start < prefix - 1
        count = min(prefix - 1 - start, length) if prompt else 1
        size = length if prompt else 1
        s = model.signature(f"prefill_{length}" if prompt else "decode")
        end = start + count
        pos = np.arange(start, start + size)
        given = dict(tokens=np.pad(IDS[start:end], (0, size-count)), input_pos=np.where(pos < end, pos, 0),
                     param_tensor=np.array([start, end, end, 0, 0, 0, 0]),
                     mask=(np.arange(256) <= pos[:, None]) & (pos[:, None] < end))
        if embeddings is not None:
            given["embeddings"] = np.pad(embeddings[start:end], ((0, size-count), (0, 0)))
        if fault == "position" and not prompt:
            given["input_pos"] += 1
        ports = {t: name for name, t in s.inputs.items()}
        inputs = [(given | state).get(ports[t], np.zeros(t.shape)).reshape(t.shape) for t in s.graph.inputs]
        overrides = {}
        if fault == "residual":
            adds = [o for o in s.graph.operators if o.kind == "ADD" and all(t.shape == (1, size, 64) for t in o.inputs)]
            # Add the feed-forward result to the state before attention.
            previous = []

            def remember(op, a, b):
                previous.append(a)
                return a + b

            overrides[adds[0]] = remember
            overrides[adds[1]] = lambda op, a, b: previous[0] + b

        def weight(t):
            if fault == "bias" and t.name.endswith("qkv_bias"):
                return np.zeros(t.shape)
            if fault == "factor" and t.place and t.shape == (1, 1, 1, 8) and t.type == "FLOAT32":
                return .5 * t.values()
            value = numbers(s.graph, t)
            if fault == "split" and t.name.endswith(".gu"):
                return np.roll(value, len(value)//2, axis=0)
            return value

        values = simulate.run(s.graph, inputs, weight, overrides=overrides)
        results = dict(zip(s.graph.outputs, values, strict=True))
        state = {name: results[t] for name, t in s.outputs.items()}
        if not prompt:
            yield state["logits"].ravel()
        start = end


class Published(Folder):
    def test_default_theta(self):
        c, _ = small(self.folder, ERNIE)
        del c["rope_theta"]
        (self.folder / "config.json").write_text(json.dumps(c))
        for read in (read_hf.read_model, check_checkpoint.original):
            with self.subTest(reader=read.__module__):
                self.assertEqual(read(self.folder, 256).config.theta, 500000.)

    def test_runtime_budget(self):
        import litert_lm as lm

        small(self.folder, SEED)
        template = chat_template.read(self.folder)
        messages = [chat_template.USER]
        c = read_hf.read_settings(self.folder, 256)[2]
        with check_template.small_model(self.folder, c, template) as path, lm.Engine(
                str(path), backend=lm.Backend.CPU(thread_count=1), cache_dir=str(self.folder)) as engine:
            write = check_template.prompt_writer(engine, lm)
            for context in ({}, dict(thinking_budget=0), dict(thinking_budget=513)):
                with self.subTest(context=context):
                    expected = chat_template.render(template, messages, add_generation_prompt=True, **context)
                    self.assertEqual(write(messages, context), expected)

    def test_sparse_files(self):
        for kind in (SEED, ERNIE, VL):
            with self.subTest(kind=kind):
                count = headers(self.folder, kind)
                raw = read_hf.read_tensors(self.folder)
                self.assertEqual(len(raw), count)
                original = read_hf.read_model(self.folder, 256)
                c = original.config
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                self.assertEqual(c, check_checkpoint.original(self.folder, 256).config)
                weights, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertFalse(extra)
                self.assertEqual(tied, kind == ERNIE)
                if tied:
                    self.assertIs(original.weights["embed"], original.weights["head"])
                for layer in c.expert_layers:
                    self.assertEqual(weights[layer, "expert weights"].mixture, c.mixture)
                if kind == VL:
                    path = "preprocessor_config.json"
                    (self.folder / path).write_bytes((FOLDERS[VL] / path).read_bytes())
                    tower = qwen_eye.settings(self.folder, c, 196, 8)
                    self.assertEqual(tower.deepstack, (8, 16, 24))
                    self.assertEqual({"model." + k: tuple(shape) for k, shape in tower.shapes()},
                                     {k: tuple(v[2]) for k, v in raw.items() if k.startswith("model.visual.")})

    def test_chat(self):
        for kind, folder in FOLDERS.items():
            with self.subTest(kind=kind):
                source = json.loads((folder / "tokenizer_config.json").read_text())
                special = {key: source[key] for key in ("bos_token", "eos_token", "pad_token") if source.get(key)}
                template = chat_template.read(folder)
                chat = chat_template.Chat(template, special)
                chat.check()
                if kind == SEED:
                    messages = [chat_template.SYSTEM, chat_template.USER]
                    for budget in (-1, 0, 513, 32768):
                        options = dict(add_generation_prompt=True, thinking_budget=budget)
                        self.assertEqual(chat_template.render(template, messages, **options),
                                         chat_template.render(chat.template, chat_template.parts(messages), **options))

    def test_settings(self):
        for kind, bad in [
            (SEED, dict(attention_bias=1, attention_out_bias=True, mlp_bias=True, head_dim=31, sliding_window=8)),
            (ERNIE, dict(use_bias=True, moe_layer_start_index=-1, moe_k=65, moe_num_shared_experts=-1, moe_layer_end_index=28,
                         moe_layer_interval=0, moe_norm_min=0, moe_gate="sigmoid", moe_use_aux_free=False, num_mtp_layers=2)),
            (VL, dict(attention_bias=True, norm_topk_prob=False, decoder_sparse_step=0, mlp_only_layers=[48],
                      rope_scaling=dict(mrope_section=[1, 2]), use_sliding_window=True))]:
            for key, value in (bad | dict(router_score_func="sigmoid", new_scale=.1)).items():
                c = published(kind)
                c.get("text_config", c)[key] = value
                with self.subTest(kind=kind, key=key), self.assertRaises(Refused):
                    hf_config.to_config(c)
        self.assertFalse(hf_config.to_config(published(SEED) | dict(attention_bias=False)).qkv_bias)
        c = published(ERNIE) | dict(moe_layer_start_index=2, moe_layer_interval=3, moe_layer_end_index=8, moe_num_shared_experts=0)
        self.assertEqual(hf_config.to_config(c).expert_layers, (2, 5, 8))
        self.assertEqual(hf_config.to_config(c).shared_layers, ())

    def test_bias_shape(self):
        c, w = small(self.folder, ERNIE)
        key = "model.layers.1.mlp.moe_statics.e_score_correction_bias"
        write_original(self.folder, "llama", w | {key: w[key].ravel()})
        (self.folder / "config.json").write_text(json.dumps(c))
        for read in (read_hf.read_model, check_rounding._original):
            with self.assertRaisesRegex(Refused, "shape"):
                read(self.folder)

    def test_expert_rows(self):
        _, w = small(self.folder, VL)
        settings = (self.folder / "config.json").read_bytes()
        p = "model.language_model.layers.0.mlp.experts."
        gate, up = np.vsplit(w[p + "gate_up_proj"][7].T, 2)
        down = w[p + "down_proj"][7].T
        # The library converts the two projections to output-major order.
        for layout in ("columns", "rows", "mixed"):
            if layout == "rows":
                for part in ("gate_up_proj", "down_proj"):
                    w[p + part] = w[p + part].swapaxes(1, 2)
            if layout == "mixed":
                w[p + "7.up_proj.weight"] = up
            write_original(self.folder, "llama", w)
            (self.folder / "config.json").write_bytes(settings)
            for read in (read_hf.read_model, check_checkpoint.original):
                with self.subTest(layout=layout, reader=read.__name__):
                    if layout == "mixed":
                        with self.assertRaises(Refused):
                            read(self.folder, 256)
                        continue
                    weights = read(self.folder, 256).weights
                    for part, value in (("gate", gate), ("up", up), ("down", down)):
                        weight = weights["0.expert_" + part].weights[7]
                        np.testing.assert_array_equal(weight.rows(3, 5), value[3:8])


class Finished(Folder):
    def test_router(self):
        from fast.quantize import row_scales
        from tests.test_centred_bias import change

        _, weights = small(self.folder, ERNIE)
        name = "model.layers.1.mlp.gate.weight"
        router = weights[name]
        router[:2] = 0
        router[:2, :2] = [[1., .501], [.99, .502]]
        step = row_scales(router[:2])
        rounded = np.rint(router[:2] / step) * step
        self.assertNotEqual(router[:2, 1].argmax(), rounded[:, 1].argmax())
        shard, _, _, offset = read_hf.read_tensors(self.folder)[name]
        with shard.open("r+b") as out:
            out.seek(offset)
            out.write(router.tobytes())
        for bits, mode in ((4, "plain"), (4, "text"), (8, "plain")):
            path = self.folder / f"router{bits}-{mode}.litertlm"
            with (patch("fast.model.check_chat", return_value=("", None)),
                  patch("fast.model.text_pieces", return_value=[IDS.tolist()])):
                code, report = run_model(self.folder, path, "--bits", bits, "--rounding", mode,
                                         "--threads", 1, "--context", 256, "--prompt-lengths", 8)
            self.assertEqual(code, 0, report)
            old = read_lm.read(path)
            with self.subTest(bits=bits, mode=mode):
                matrix = old.matrices["1.expert_router"]
                self.assertEqual(matrix.bits, 32)
                np.testing.assert_array_equal(matrix.tensor.values(), router)

        for form in precision.NOTES:
            for in_place in (False, True):
                with self.subTest(form=form, in_place=in_place), self.assertRaisesRegex(Refused, "softmax"):
                    plan_for(path, [form], in_place=in_place)

        bad = change(File(path), self.folder / "bad.litertlm", lambda row: row, mixing=True)
        with self.assertRaisesRegex(Refused, "layer 1 "):
            read_lm.read(bad.path)
        line = check_rounding.compare_with_original(bad, self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("layer 1 ", line.sentence)

    def build(self, kind, bits=8, layout="packed", pictures=False, forms=(), **changes):
        folder = self.folder / (kind + str(bits) + layout)
        folder.mkdir()
        c, w = small(folder, kind, layout, four=bits == 4, split_shared="experts.with_dense" in forms, **changes)
        path = folder / "new.litertlm"
        more = ["--pictures", "--picture-cells", 4] if pictures else []
        for form in forms:
            more.extend(["--form", form])
        code, report = run_model(folder, path, "--bits", bits, "--threads", 1, "--context", 256, "--prompt-lengths", "64,8", *more)
        self.assertEqual(code, 0, report)
        line = check_rounding.compare_with_original(File(path), folder, 1)
        self.assertTrue(line.passed, line)
        return read_lm.read(path).model, c, w

    def compare(self, model, expected, prefix, length, **options):
        got = list(execute(model, prefix, length, **options))
        np.testing.assert_allclose(got, expected[prefix-1:prefix+2], atol=2e-6, rtol=1e-6)

    def test_logits(self):
        for kind in (SEED, ERNIE, VL):
            for bits in (8, 4):
                with self.subTest(kind=kind, bits=bits):
                    model, c, w = self.build(kind, bits)
                    expected = logits(c, w, IDS)
                    for length in (8, 64):
                        for prefix in (1, 5, 70):
                            self.compare(model, expected, prefix, length)
                    if bits == 8:
                        faults = {SEED: ("bias", "residual", "split", "position"), ERNIE: ("factor",), VL: ()}
                        for fault in faults[kind]:
                            with self.subTest(fault=fault), self.assertRaisesRegex(AssertionError, "Not equal"):
                                self.compare(model, expected, 70, 8, fault=fault)

    def test_layouts(self):
        for layout in ("individual", "split"):
            model, c, w = self.build(VL, layout=layout)
            self.compare(model, logits(c, w, IDS), 70, 8)

    def test_floor(self):
        model, c, w = self.build(ERNIE, forms=("experts.by_rank",), moe_num_experts=16, moe_k=8,
                                 moe_norm_min=.9, moe_layer_interval=2, moe_num_shared_experts=0)
        self.compare(model, logits(c, w, IDS), 70, 64)

    def test_joined_shared_experts(self):
        model, c, w = self.build(ERNIE, forms=("experts.with_dense",), moe_num_experts=64, moe_k=6, moe_layer_end_index=1)
        self.compare(model, logits(c, w, IDS), 70, 8)

    def test_pictures(self):
        model, c, w = self.build(VL, pictures=True)
        picture = square()[2]
        rows = np.pad(w["model.language_model.embed_tokens.weight"][IDS], ((0, 0), (0, 196)))
        rows[:4, :-4] = picture
        rows[:4, -4:] = [[0, 0, 0, 0], [1, 0, 1, 0], [2, 1, 0, 0], [3, 1, 1, 2]]
        expected = logits(c, w, IDS, picture)
        for size in (8, 64):
            for prefix in (5, 70):
                self.compare(model, expected, prefix, size, embeddings=rows)

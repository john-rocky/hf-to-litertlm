"""Small published layouts against a direct forward pass over the accepted prefix."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from unittest.mock import patch

import numpy as np

from fast import draft_settings, drafter, simulate
from fast.container import Source
from fast.dflash2_settings import with_kernels
from fast.drafted import Drafted
from fast.drafter_weights import matrices
from fast.errors import Refused
from fast.old_graph import Model
from fast.prove import Weights
from fast.prove_new import stand_in_by_name
from fast.reading import numbers_of
from tests.test_drafted import made, proved, shapes
from tests.test_drafter import Folder, LANGUAGE, LAYERS, write_drafter, stored, write_tensors

C = replace(LANGUAGE, cache=68)
ROPE = dict(rope_type="default", rope_theta=100000, partial_rotary_factor=1., use_fope=False)
TAPS = [1, 0]
COMMON = LAYERS | dict(block_size=6, mask_token_id=7, target_layer_ids=TAPS, tie_word_embeddings=False)
WINDOW = dict(layer_types=["sliding_attention"] * 2, sliding_window=7, use_sliding_window=True)
SECOND = COMMON | WINDOW | dict(
    is_causal=True, use_gemma_norm=False, attention_sink_bias=False, has_embed_tokens=False, quantization_config=None,
    rope_parameters=ROPE, rope_scaling=ROPE, partial_rotary_factor=1., is_neox_style=True, rope_is_neox_style=True,
    specforge_artifact=dict(format="sglang", version=1, converter_version=1, sglang_commit="abc"),
    dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_rank=256, selector_top_k=16, mask_token="mask",
                       output_multiplier=1., attention_value_scale=None, projector_type=None, final_logit_softcapping=None))
YARN = dict(rope_type="yarn", factor=32., original_max_position_embeddings=8192, beta_fast=32., beta_slow=1.)
SPARK = COMMON | dict(markov_rank=32)
SCALED = SPARK | dict(rope_parameters=YARN | dict(rope_theta=100000), rope_scaling=YARN)
FLASH = COMMON | dict(rope_scaling=YARN | dict(type="yarn", factor=64., original_max_position_embeddings=4096))
BIASED = COMMON | dict(rope_scaling=YARN | dict(truncate=False, original_max_position_embeddings=4096), attention_bias=True)
SECTIONS = dict(speculators_model_type="dspark", sample_from_anchor=True, aux_hidden_state_layer_ids=[2, 1],
                block_size=6, mask_token_id=7, markov_rank=32, sliding_window_non_causal=False,
                transformer_layer_config=LAYERS | WINDOW | dict(rope_parameters=dict(
                    rope_type="default", rope_theta=100000, partial_rotary_factor=1., mrope_section=[3, 3, 2])))
CASES = SECOND, SCALED, FLASH, SPARK, SECTIONS, BIASED


def rotate(x, positions, settings):
    """Compute each pair's angular speed directly from the raw declaration."""
    width = x.shape[-1]
    base = 100000
    frequencies = base ** (-np.arange(width // 2, dtype=float) * 2 / width)
    gain = 1.
    if settings.get("rope_type") == "yarn":
        factor, length = settings["factor"], settings["original_max_position_embeddings"]
        pair = lambda cycles: math.log(length / (2 * math.pi * cycles), base) * width / 2
        start, stop = pair(32), pair(1)
        if settings.get("truncate", True):
            start, stop = math.floor(start), math.ceil(stop)
        for i in range(len(frequencies)):
            mix = min(1., max(0., (i - start) / (stop - start)))
            frequencies[i] *= 1 - mix + mix / factor
        gain = 1 + .1 * math.log(factor)
    axes = settings.get("mrope_section", [width // 2])
    angles = np.repeat(positions[:, None], len(axes), axis=1).repeat(axes, axis=1) * frequencies.astype("f4")
    wave = float(np.float32(gain)) * np.exp(1j * angles[:, None, :])
    real, imag = np.split(x, 2, axis=-1)
    result = (real + 1j * imag) * wave
    return np.concatenate([result.real, result.imag], axis=-1)


def forward(settings, weights, bases, taps, anchor):
    """No cache. Recompute the context and block in training order."""
    w = weights
    second, spark = settings is SECOND, settings in (SPARK, SCALED, SECTIONS)
    causal = settings in (SECOND, SECTIONS)
    rows = 3 if settings is SECTIONS else 6 if spark else 4
    eps = float(np.float32(1e-6))
    def norm(x, gain, epsilon=eps):
        return x * gain / np.sqrt(epsilon + (x * x).mean(axis=-1, keepdims=True))

    context = np.concatenate([taps[1], taps[0]], axis=1) @ w["draft.fc"].T
    context = norm(context, w["draft.context_norm"], eps / 256)
    kv = np.split(context @ w["draft.kv"].T, 4, axis=-1)
    prefix = len(context)
    block = np.arange(prefix, prefix + rows)
    positions = np.arange(prefix + rows)
    rope = settings.get("transformer_layer_config", settings).get("rope_parameters", settings.get("rope_scaling", {}))
    x = w["embed"][[anchor] + [7] * (rows - 1)] / 4
    for i in range(2):
        layer = f"d{i}."
        def bias(role):
            return w[layer + role + "_bias"] if settings is BIASED else 0

        for part in ("attention", "mlp"):
            attention = part == "attention"
            y = norm(x, w[layer + ("in_norm" if attention else "post_norm")])
            if second:
                name = layer + part + "_conv"
                kernel = (y @ w[name].T).reshape(rows, 2, 2, 4).repeat(16, axis=3) + bases[name]

                def mix(z, side):
                    return np.stack([z[t] * kernel[t, side, 0] + (z[t-1] * kernel[t, side, 1] if t else 0)
                                     for t in range(rows)])
                y = mix(y, 0)
            if attention:
                q = norm((y @ w[layer + "q"].T + bias("q")).reshape(rows, 4, 16), w[layer + "qn"])
                k = norm((y @ w[layer + "k"].T + bias("k")).reshape(rows, 2, 16), w[layer + "kn"])
                earlier = norm((kv[i] + bias("k")).reshape(prefix, 2, 16), w["draft.kn"].reshape(2, 2, 16)[i])
                q = rotate(q, block, rope)
                k = rotate(np.vstack([earlier, k]), positions, rope).repeat(2, axis=1)
                v = (np.vstack([kv[2+i], y @ w[layer + "v"].T]) + bias("v")).reshape(-1, 2, 16).repeat(2, axis=1)
                out = []
                for t, pos in enumerate(block):
                    use = (positions <= pos) & (positions > pos - 7) if causal else np.ones(len(positions), bool)
                    a = (q[t] * k[use]).sum(axis=-1) / 4
                    prob = np.exp(a - a.max(axis=0))
                    out.append(((prob / prob.sum(axis=0))[:, :, None] * v[use]).sum(axis=0))
                y = np.array(out).reshape(rows, 64) @ w[layer + "o"].T + bias("o")
            else:
                gate = y @ w[layer + "gate"].T
                y = (gate / (1 + np.exp(-gate)) * (y @ w[layer + "up"].T)) @ w[layer + "down"].T
            x = x + (mix(y, 1) if second else y)
    h = norm(x[:3] if spark else x[1:], w["draft.last_norm"])
    scores = h @ w["draft.head" if settings is SPARK else "head"].T
    words, fits = [], []
    for row, state in zip(scores, h):
        if second:
            winners = [max(range(j, len(row), 256), key=row.__getitem__) for j in range(256)]
            shortlist = np.argsort(-row[winners], kind="stable")[:16]
            fit = w["draft.succ"][winners] @ ((w["draft.state"] @ state) * w["draft.pred"][anchor])
            fits.append(row[winners] + fit)
            anchor = winners[shortlist[fits[-1][shortlist].argmax()]]
        else:
            if spark:
                row = row + w["draft.w2"] @ w["draft.w1"][anchor]
            anchor = row.argmax()
        words.append(anchor)
    return scores, words, fits


def evaluate(d, weights):
    """Observe actual target outputs before concatenation, including a rejected suffix."""
    indices = {}
    passed = Drafted.passed

    def remember(call, layer, h):
        indices[call.g.sub.name, h] = layer
        passed(call, layer, h)

    with patch.object(Drafted, "passed", remember):
        model = Model(Source(made(C, d, 3, "max", "one_operator", (12,))))
    taps = [[], []]
    outputs = {}
    for name, pos, count in (("prefill_12", 0, 12), ("verify", 12, 4)):
        s = model.signature(name)
        places = np.arange(pos, pos + count)
        tokens = np.arange(10, 10 + count)
        given = outputs | dict(tokens=tokens, mask=np.arange(C.cache) <= places[:, None], input_pos=places,
                               param_tensor=np.array([pos, pos + count, pos + count, 0, 0, 0, 0]))
        inputs = {t: given.get(k, np.zeros(t.shape)).reshape(t.shape) for k, t in s.inputs.items()}
        heads = [o.outputs[0] for o in s.graph.operators if o.kind == "FULLY_CONNECTED" and o.inputs[1].name.endswith("head")]
        seen = {}

        def watch(t, x):
            if (name, t.index) in indices:
                taps[indices[name, t.index]].extend(x[0])
            if heads and t is heads[-1]:
                seen["scores"] = x[0]
            if t.name.startswith("fit "):
                seen[t.name] = x.ravel()
            if t in s.graph.outputs:
                seen[t] = x

        simulate.run(s.graph, [inputs[t] for t in s.graph.inputs], stand_in_by_name(weights), watch=watch)
        outputs = {k: seen[t] for k, t in s.outputs.items()}
    best = outputs["logits"][0].argmax(axis=-1)
    kept = next((i for i in range(3) if best[i] != tokens[i+1]), 3)
    assert kept < 3
    prefix = [np.array(x[:pos + kept + 1]) for x in taps]
    digits = outputs["activations"][0, 0, :6].reshape(-1, 2)
    return prefix, best[kept], seen, digits @ [512, 1]


class DraftFormats(Folder):
    def example(self, settings):
        extra = {}
        if settings is SPARK:
            extra["lm_head.weight"] = np.random.default_rng(42).normal(0, .1, (C.vocab, 64)).astype("f4")
        write_drafter(self.folder, settings, C, table=bool(extra), **extra)
        ck = drafter.Checkpoint(self.folder, self.read(settings, C))
        d = with_kernels(ck) if settings is SECOND else ck.drafter
        with ThreadPoolExecutor(1) as pool:
            packed = matrices(ck, pool)
            data = {k: numbers_of(m, 0, m.shape[0]).astype("f8") for k, m in packed.items()}
        rng = np.random.default_rng(43)
        w = Weights(shapes(C) | {k: v.shape for k, v in data.items()})
        w.made.update({k: v.ravel() if len(v) == 1 else v for k, v in data.items()})
        w.made["head"] = rng.normal(0, .1, (C.vocab, C.hidden))
        w.made["embed"] = 4 * (stored(self.folder)["embed_tokens.weight"].astype("f8") if extra else rng.normal(size=(C.vocab, 64)))
        return replace(d, table_scale=.25), w

    def compare(self, settings, d, w):
        taps, anchor, actual, words = evaluate(d, w)
        scores, expected, fits = forward(settings, w.made, d.bases, taps, anchor)
        np.testing.assert_allclose(actual["scores"], scores, atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(words, expected)
        for i, fit in enumerate(fits):
            np.testing.assert_allclose(actual[f"fit {i}"], fit, atol=2e-6, rtol=2e-6)

    def test_forward(self):
        for settings in CASES:
            with self.subTest(settings=settings):
                d, w = self.example(settings)
                self.compare(settings, d, w)
                self.assertLess(proved(C, d, 3)[1], 1e-11)
                if settings is BIASED:
                    self.assertLess(proved(C, replace(d, state=16, inner=4), 3)[1], 1e-11)

    def test_faults(self):
        for settings in CASES:
            d, w = self.example(settings)
            errors = dict(order=replace(d, taps=(0, 1)), mask=replace(d, causal=tuple(not flag for flag in d.causal)),
                          factor=replace(d, table_scale=1.), token=replace(d, mask=8))
            if d.config.frequencies:
                errors["gain"] = replace(d, config=replace(d.config, rope_gain=1.))
                errors["rates"] = replace(d, config=replace(d.config, frequencies=(), rope_gain=1.))
            if any(d.windows):
                errors["window"] = replace(d, windows=(0, 0))
            if d.full_head:
                errors["head"] = replace(d, full_head=False)
            if settings is BIASED:
                errors["bias"] = replace(d, config=replace(d.config, qkv_bias=False))
            for name, changed in errors.items():
                with self.subTest(settings=settings, fault=name), self.assertRaisesRegex(AssertionError, "Not equal to tolerance"):
                    self.compare(settings, changed, w)

    def test_position(self):
        original = Drafted.plus
        def shifted(call, a, b, shape):
            result = original(call, a, b, shape)
            if len(shape) == 1 and shape[0] > 1:
                return original(call, result, call.g.integers([1]), shape)
            return result
        for settings in CASES:
            d, w = self.example(settings)
            with self.subTest(settings=settings), patch.object(Drafted, "plus", shifted), self.assertRaisesRegex(AssertionError, "Not equal to tolerance"):
                self.compare(settings, d, w)

    def test_active_options(self):
        for key, value in dict(use_gemma_norm=True, has_embed_tokens=True, attention_sink_bias=0, output_multiplier=True,
                               is_neox_style=False, attention_value_scale=.5, projector_type="other", final_logit_softcapping=30.,
                               quantization_config={}, feature_tap_mode="attn_mix", use_fope=True, selector_top_k=32).items():
            data = SECOND.copy()
            if key in data["dflash_config"]:
                data["dflash_config"] = data["dflash_config"] | {key: value}
            elif key == "use_fope":
                data["rope_parameters"] = ROPE | {key: value}
            else:
                data[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                self.read(data, C)

    def test_rotary_settings(self):
        for key, value in dict(factor=0, beta_slow=False, truncate=1, original_max_position_embeddings=1.5, type="default",
                               mscale=2., partial_rotary_factor=.5).items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                self.read(FLASH | dict(rope_scaling=YARN | {key: value}), C)
        for data in (SCALED | dict(rope_scaling=YARN | dict(factor=64)), SECOND | dict(rope_scaling=ROPE | dict(rope_theta=123))):
            with self.assertRaisesRegex(Refused, "rope_theta|rope_scaling"):
                self.read(data, C)
        layers = SECTIONS["transformer_layer_config"]
        for sections in ([3, 2, 2], [4, 4], [True, 4, 3], [0, 3, 5]):
            with self.assertRaisesRegex(Refused, "mrope_section"):
                self.read(SECTIONS | dict(transformer_layer_config=layers | dict(rope_parameters=dict(mrope_section=sections))), C)
        with self.assertRaisesRegex(Refused, "mrope_section"):
            self.read(SECTIONS, replace(C, places=(3, 3, 2)))
        # Qwen3-VL spreads the axes over the pairs. With one position on all three the turns are the same.
        rope = layers["rope_parameters"]
        woven = SECTIONS | dict(transformer_layer_config=layers | dict(rope_parameters=rope | dict(mrope_interleaved=True)))
        self.assertEqual(self.read(woven, C), self.read(SECTIONS, C))
        with self.assertRaisesRegex(Refused, "mrope_section"):
            self.read(woven, replace(C, places=(3, 3, 2)))
        for wrong in (dict(mrope_interleaved=1), dict(mrope_interleaved=True, mrope_section=None)):
            values = {k: v for k, v in (rope | wrong).items() if v is not None}
            with self.subTest(wrong=wrong), self.assertRaisesRegex(Refused, "mrope_interleaved"):
                self.read(SECTIONS | dict(transformer_layer_config=layers | dict(rope_parameters=values)), C)

    def test_incomplete_or_contradictory_settings(self):
        for data, key in (
            (SECOND | dict(num_target_layers=2, target_layer_ids=[1, 2]), "target_layer_ids"),
            (SECOND | dict(specforge_artifact=SECOND["specforge_artifact"] | dict(rotation="other")), "rotation"),
            (SCALED | dict(dspark_config=dict(target_layer_ids=[0, 1])), "target_layer_ids"),
            (SCALED | dict(rope_scaling=YARN | dict(rope_theta=100001)), "rope_theta"),
            (SECOND | dict(rope_scaling=ROPE | dict(use_fope=0)), "use_fope"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                self.read(data, C)
        write_drafter(self.folder, SECOND, C, table=True)
        with self.assertRaisesRegex(Refused, "has_embed_tokens"):
            drafter.Checkpoint(self.folder, self.read(SECOND, C))
        write_drafter(self.folder, SECOND, C)
        settings = self.read(SECOND, C)
        drafter.Checkpoint(self.folder, settings)
        for part, name in (("has_table", "embed_tokens.weight"), ("has_head", "lm_head.weight")):
            with self.subTest(part=part), self.assertRaisesRegex(Refused, f"is true but {name} is missing"):
                drafter.Checkpoint(self.folder, replace(settings, **{part: True}))

    def test_declared_and_actual_depth(self):
        s = draft_settings.read(SECOND | dict(num_target_layers=10, target_layer_ids=[0, 6, 10]))
        d = drafter.configured(s, None)
        with self.assertRaisesRegex(Refused, "target_layer_ids"):
            draft_settings.check_header(s, d)
        with self.assertRaisesRegex(Refused, "distinct taps from visit 0 to 9"):
            draft_settings.check_header(s, d, looped=True, layers=10)
        with self.assertRaisesRegex(Refused, "num_target_layers must match OLD"):
            draft_settings.check_header(s, d, looped=True, layers=12)

    def test_bias_rows(self):
        from fast.spread import spread

        settings = BIASED | dict(rope_is_neox_style=False)
        write_drafter(self.folder, settings, C)
        raw = stored(self.folder)
        ck = drafter.Checkpoint(self.folder, replace(self.read(settings, C), state=16, inner=4))
        with ThreadPoolExecutor(1) as pool:
            data = matrices(ck, pool, groups=4, turned=True)
        for role in "qk":
            bias = raw[f"layers.0.self_attn.{role}_proj.bias"].reshape(-1, 16)
            actual = numbers_of(data[f"d0.{role}_bias"], 0, 1).reshape(-1, 16)
            np.testing.assert_array_equal(actual, np.hstack([bias[:, ::2], bias[:, 1::2]]))
        expected = spread(raw.pop("layers.0.self_attn.o_proj.bias"), 4) / 16
        np.testing.assert_allclose(numbers_of(data["d0.o_bias"], 0, 1)[0], expected)
        write_tensors(self.folder / "model.safetensors", raw)
        with self.assertRaisesRegex(Refused, "o_proj.bias"):
            drafter.Checkpoint(self.folder, ck.drafter)

    def test_full_head(self):
        d, w = self.example(SPARK)
        self.assertTrue(d.full_head)
        self.assertEqual(d.short, 0)
        self.assertNotIn("draft.names", w.made)
        self.assertNotIn("draft.w1s", w.made)
        raw = stored(self.folder)
        expected = raw["lm_head.weight"] * raw["norm.weight"]
        actual = w.made["draft.head"] * w.made["draft.last_norm"]
        self.assertLess(np.linalg.norm(actual - expected) / np.linalg.norm(expected), .13)
        for field in ("lm_head.weight", "embed_tokens.weight", "d2t"):
            damaged = raw.copy()
            if field == "d2t":
                damaged[field] = np.arange(C.vocab)
            elif field == "lm_head.weight":
                damaged[field] = raw[field][:-1]
            else:
                del damaged[field]
            write_tensors(self.folder / "model.safetensors", damaged)
            with self.assertRaises(Refused):
                drafter.Checkpoint(self.folder, self.read(SPARK, C))

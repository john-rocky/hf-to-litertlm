"""Run with the image route's patched exporter on PYTHONPATH."""
import random
import unittest

import torch
import torch.nn.functional as F
from litert_torch.generative.export_hf.core.cache import LiteRTLMCache
from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig
from litert_torch.generative.export_hf.core.external_emb import exportable_module as ext
from litert_torch.generative.export_hf.model_ext.qwen3_5.patch import qwen3_5_litert_patch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

import mrope


def config():
    return qwen.Qwen3_5TextConfig(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        layer_types=["linear_attention", "full_attention"] * 2,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=4, linear_value_head_dim=4, attn_implementation="eager",
        rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=1.0,
                             mrope_interleaved=True, mrope_section=[11, 11, 10]))


def sequence(source, parts):
    channels, types, grids = [], [], []
    for part in parts:
        if isinstance(part, int):
            channels.append(torch.zeros(1, part, 4))
            types.extend([0] * part)
        else:
            h, w = part
            grids.append([1, 2 * h, 2 * w])
            channels.append(mrope.image_channels(h, w))
            types.extend([1] * (h * w))
    ids = torch.randint(1, 31, (1, len(types)))
    ids[:, torch.tensor(types).bool()] = source.config.image_token_id
    ref, delta = source.get_rope_index(ids, torch.tensor([types]), torch.tensor(grids) if grids else None)
    return torch.cat(channels, dim=1), ref, -delta.item()


def calls(n, sizes):
    start = 0
    for length in sizes:
        if start == n:
            break
        # Include partially used prefills, followed by continuation and decode.
        end = min(start + length - (length // 8), n - 3) if length > 1 else start + 1
        if end > start:
            yield start, end, length
            start = end
    for i in range(start, n):
        yield i, i + 1, 1


def chunk(x, start, end, length):
    pad = length - (end - start)
    p = F.pad(torch.arange(start, end, dtype=torch.int32), (0, pad))
    return p, F.pad(x[:, start:end], (0, 0, 0, pad))


class ImagePositions(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(41)
        self.source = qwen.Qwen3_5Model(qwen.Qwen3_5Config(
            text_config=config(), image_token_id=31,
            vision_config=dict(depth=1, hidden_size=16, num_heads=2, intermediate_size=32,
                               out_hidden_size=32))).eval()

    @torch.no_grad()
    def test_positions_and_rotary(self):
        rng = random.Random(12)
        carry = torch.zeros(1, 1)
        rope = self.source.language_model.rotary_emb
        largest = [0., 0.]
        sizes = [1024, 256, 64, 16, 4, 1]
        cases = []
        for grid in ((16, 16), (38, 17), (17, 38), (1, 15)):
            cases.append(([rng.randint(1, 60), grid, 13], sizes[1:]))
            cases.append(([rng.randint(1, 60), grid, rng.randint(1, 60), grid, 78], sizes))
        cases.extend([([7, (16, 16), 5], sizes),
                      ([1251, (38, 17), 3, (17, 38), 5], [1024, 1024, *sizes]),
                      ([3000], [1024, 1024, *sizes])])
        for parts, plan in cases:
            with self.subTest(parts=parts):
                x, ref, expected = sequence(self.source, parts)
                target = rope(x, ref)
                for start, end, length in calls(x.shape[1], plan):
                    p, data = chunk(x, start, end, length)
                    ids, carry = mrope.positions(p[None], data, carry)
                    self.assertTrue(torch.equal(ids[0], p[None]))
                    actual = ids[1:, :, :end-start]
                    self.assertTrue(torch.equal(actual, ref[:, :, start:end]))
                    for i, out in enumerate(mrope.rotary(rope, data, ids[1:])):
                        diff = (out[:, :end-start] - target[i][:, start:end]).abs().max().item()
                        largest[i] = max(largest[i], diff)
                        self.assertEqual(diff, 0.)
                self.assertEqual(carry.item(), expected)
        print("Maximum absolute cosine and sine differences", largest)

    def test_stale_padding(self):
        raw = torch.tensor([[0, 0]])
        data = torch.zeros(1, 2, 4)
        data[0, 1, 3] = 1
        ids, carry = mrope.positions(raw, data, torch.zeros(1, 1))
        self.assertEqual(carry.item(), 0)
        following, _ = mrope.positions(torch.tensor([[1]]), data[:, :1], carry)
        self.assertTrue(torch.all(following == 1))
        data[0, 1, :3] = torch.tensor([3, 5, 7])
        stale, _ = mrope.positions(raw, data, carry)
        self.assertTrue(torch.equal(ids, stale))
        # At a restart the first slot still contributes all four fields.
        first, carry = mrope.positions(raw, data.flip(1), carry)
        self.assertEqual(first[:, 0, 0].tolist(), [0, -3, 2, 4])
        self.assertEqual(carry.item(), 1)

    @torch.no_grad()
    def test_padded_session_continuation(self):
        cfg = config()
        cfg.layer_types = ["linear_attention"] * cfg.num_hidden_layers
        with qwen3_5_litert_patch():
            model = qwen.Qwen3_5TextModel(cfg).eval()
        options = ExportableModuleConfig(model="test", cache_length=16)
        data = torch.cat((mrope.image_channels(2, 2), torch.zeros(1, 2, 4)), dim=1)
        inputs = torch.cat((torch.randn(1, 6, cfg.hidden_size), data), dim=-1)

        def forward(cache, x, raw):
            return model(inputs_embeds=x, position_ids=raw[None], past_key_values=cache,
                         attention_mask={"linear_attention": None}).last_hidden_state

        with mrope.install():
            fresh = LiteRTLMCache.create_from_config(cfg, options)
            expected = forward(fresh, inputs, torch.arange(6))
            reused = LiteRTLMCache.create_from_config(cfg, options)
            for layer in reused.layers:
                layer.conv_states[0].fill_(7)
                layer.recurrent_states[0].fill_(-3)
            for start, end in ((0, 3), (3, 5), (5, 6)):
                pad = 4 - (end - start) if end < 6 else 0
                x = F.pad(inputs[:, start:end], (0, 0, 0, pad), value=1.)
                raw = F.pad(torch.arange(start, end), (0, pad))
                actual = forward(reused, x, raw)
                torch.testing.assert_close(actual[:, :end-start], expected[:, start:end])
                self.assertEqual(reused.layers[0].conv_states[0][0, -1, 0].item(), min(end, 4) - 2)
            for layer, ref in zip(reused.layers, fresh.layers, strict=True):
                torch.testing.assert_close(layer.conv_states[0], ref.conv_states[0])
                torch.testing.assert_close(layer.recurrent_states[0], ref.recurrent_states[0])

    def test_section_from_config(self):
        cfg = config()
        cfg.rope_parameters["mrope_section"] = [16, 9, 7]
        rope = qwen.Qwen3_5TextRotaryEmbedding(cfg)
        x, ids, _ = sequence(self.source, [3, (16, 16), 4])
        for got, want in zip(mrope.rotary(rope, x, ids), rope(x, ids), strict=True):
            self.assertTrue(torch.equal(got, want))

    @torch.no_grad()
    def test_hybrid_state(self):
        source = self.source.language_model
        cfg = source.config
        with qwen3_5_litert_patch():
            model = qwen.Qwen3_5TextModel(cfg).eval()
        model.load_state_dict(source.state_dict())
        options = ExportableModuleConfig(model="test", cache_length=128, v_ts_idx=2)
        with mrope.install():
            kv = LiteRTLMCache.create_from_config(cfg, options)
            self.assertEqual(kv.layers[0].conv_states[0].shape, (1, 25, 4))
            self.assertEqual(kv.layers[2].conv_states[0].shape, (1, 24, 4))
            for parts in ([3, (5, 6), 7, (6, 5), 6], [9], [6, (3, 5), 7]):
                data, ids, expected = sequence(self.source, parts)
                x = torch.randn(1, data.shape[1], cfg.hidden_size)
                ref = source(inputs_embeds=x, position_ids=ids, use_cache=False).last_hidden_state
                wide = torch.cat((x, data), dim=-1)
                for start, end, length in calls(x.shape[1], [16, 16, 16, 16, 16, 4, 1]):
                    p, inputs = chunk(wide, start, end, length)
                    kv.set_cache_runtime_args({"cache_position": p})
                    future = torch.arange(options.cache_length)[None, :] > p[:, None]
                    mask = torch.zeros_like(future, dtype=torch.float32).masked_fill(future, -torch.inf)
                    out = model(inputs_embeds=inputs, position_ids=p[None], past_key_values=kv,
                                attention_mask={"linear_attention": None, "full_attention": mask[None, None]})
                    torch.testing.assert_close(out.last_hidden_state[:, :end-start], ref[:, start:end])
                self.assertEqual(kv.layers[0].conv_states[0][0, -1, 0].item(), expected)

    def test_external_signatures(self):
        cfg = self.source.language_model.config
        options = ExportableModuleConfig(model="test")
        embed = ext.LiteRTExportableModuleForEmbedder(self.source.language_model.embed_tokens)
        token = torch.tensor([[2]], dtype=torch.int32)
        original = embed(token)["embeddings"]
        with mrope.install():
            self.assertTrue(torch.equal(embed(token)["embeddings"], F.pad(original, (0, 4))))
            for cls in (ext.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
                        ext.LiteRTExportableModuleForDecoderOnlyLMGenerateExternalEmbedder):
                for length in (1, 4, 1024):
                    with self.subTest(factory=cls.__name__, length=length):
                        inputs, _ = cls(self.source, options)._get_input(1, length, None, cfg)
                        self.assertEqual(inputs["embeddings"].shape, (1, length, cfg.hidden_size + 4))
        self.assertTrue(torch.equal(embed(token)["embeddings"], original))


if __name__ == "__main__":
    unittest.main()

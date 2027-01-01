"""Small random checkpoints for the alternate public draft declarations."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from test_drafter import DFLASH, DSPARK, LANGUAGE, LIBRARY, Folder, stored, write_drafter, write_tensors
from test_dflash2 import SMALL
from test_drafted import proved

from fast import drafter, hf_rotation
from fast.dflash2_settings import with_kernels
from fast.drafter_weights import matrices
from fast.errors import Refused


def spec(kind, n=5):
    return dict(algorithm=kind, default_proposal_method="greedy",
                proposal_methods=[dict(proposal_type="greedy", speculative_tokens=n)])


class Spellings(Folder):
    def checkpoint(self, settings, **extra):
        write_drafter(self.folder, settings, **extra)
        ck = drafter.Checkpoint(self.folder, self.read(settings))
        for role in ck.sizes:
            if role not in ("known", "ids"):
                ck(role)
        if ck.drafter.short:
            ck.tokens()
        return ck

    def test_sglang_markov(self):
        zeros = dict(conv_kernel_size=0, conv_group_size=0, selector_rank=0, selector_top_k=0)
        settings = DSPARK | dict(architectures=["DSparkDraftModel"], model_type="qwen3", projector_type="dspark", sample_from_anchor=True,
                                 specforge_artifact=dict(format="sglang", version=1, converter_version=1, sglang_commit="abc"),
                                 dflash_config=zeros, has_embed_tokens=False)
        d = self.checkpoint(settings).drafter
        self.assertEqual((d.kind, d.front, d.rank), ("dspark", 0, 16))
        for value in (1, False, None):
            with self.assertRaisesRegex(Refused, "selector"):
                self.read(settings | dict(dflash_config=zeros | dict(selector_rank=value)))
        with self.assertRaisesRegex(Refused, "has_embed_tokens"):
            self.checkpoint(settings, table=True)
        with self.assertRaisesRegex(Refused, "dspark_markov_rank"):
            self.read(settings | dict(dspark_markov_rank=32))

    def test_inherited_gate(self):
        settings = DSPARK | dict(architectures=["Qwen3DSparkModel"], model_type="qwen3_5_text", attn_output_gate=True)
        ck = self.checkpoint(settings)
        raw = stored(self.folder)
        name = "layers.1.self_attn.q_proj.weight"
        raw[name] = np.repeat(raw[name], 2, axis=0)
        write_tensors(self.folder / "model.safetensors", raw)
        with self.assertRaisesRegex(Refused, "q_proj.weight"):
            drafter.Checkpoint(self.folder, ck.drafter)
        with self.assertRaisesRegex(Refused, "gate"):
            self.read(settings | dict(enable_qwen35_gated_q_proj=True))

    def test_old_library_window_and_anchor(self):
        layers = LIBRARY["transformer_layer_config"].copy()
        del layers["use_sliding_window"]
        data = LIBRARY | dict(architectures=["DFlashDraftModel"], speculators_config=spec("dflash"), transformer_layer_config=layers,
                              sliding_window_non_causal=False)
        del data["sample_from_anchor"]
        self.assertEqual(self.checkpoint(data).drafter, self.read(LIBRARY))
        for bad in (dict(shift_label=True), dict(speculators_config=spec("dflash", 6)), dict(use_sliding_window=False),
                    dict(pure_draft_prefix_len=0), dict(sliding_window_non_causal=None)):
            with self.assertRaises(Refused):
                self.read(data | bad)

    def test_markov_after_anchor(self):
        settings = LIBRARY | dict(speculators_model_type="dspark", markov_rank=16, speculators_config=spec("dspark"))
        d = self.checkpoint(settings).drafter
        self.assertEqual((d.kind, d.front, d.most, d.rows(4)), ("dspark", 1, 5, 5))
        proved(LANGUAGE, d, 3)
        with self.assertRaisesRegex(Refused, "speculative_tokens"):
            self.read(settings | dict(speculators_config=spec("dspark", 6)))

    def test_paired_tables(self):
        head = np.random.default_rng(7).normal(size=(LANGUAGE.vocab, LANGUAGE.hidden)).astype("f4")
        for settings in (DFLASH, SMALL):
            data = settings | dict(tie_word_embeddings=False)
            ck = self.checkpoint(data, table=True, **{"lm_head.weight": head})
            d = ck.drafter
            self.assertTrue(d.full_head)
            self.assertEqual(d.short, 0)
            if d.kind == "dflash2":
                d = with_kernels(ck)
                ck.drafter = d = replace(d, back=True)
            with ThreadPoolExecutor(1) as pool:
                weights = matrices(ck, pool, groups=4, turned=True)
            self.assertIn("draft.head", weights)
            self.assertNotIn("draft.turn", weights)
            self.assertNotIn("draft.names", weights)
            proved(LANGUAGE, d, 3)
            for table, tied, matrix in [(False, False, head), (True, True, head), (True, False, head[:-1])]:
                with self.assertRaisesRegex(Refused, "lm_head"):
                    self.checkpoint(data | dict(tie_word_embeddings=tied), table=table, **{"lm_head.weight": matrix})

    def test_draftfit(self):
        data = SMALL | dict(architectures=["DFlash2DraftModel"], model_type="qwen3_dflash2", fc_norm=False, pretraining_tp=1,
                            num_target_layers=1, target_num_hidden_layers=2, target_layer_ids=[1], is_causal=None,
                            layer_types=["full_attention"] * 2, sample_from_anchor=False)
        self.assertEqual(self.checkpoint(data).drafter, self.read(SMALL | dict(target_layer_ids=[1])))
        for field, value in dict(num_target_layers=2, target_num_hidden_layers=3, fc_norm=0, pretraining_tp=True,
                                 layer_types=["sliding_attention"] * 2).items():
            with self.assertRaises(Refused):
                self.read(data | {field: value})

    def test_second_duplicates(self):
        data = SMALL | dict(is_causal=False, sliding_window=32, layer_types=["sliding_attention"] * 2)
        extra = dict(causal=False, swa_window_size=32, has_lm_head=False, dynamic_size=16)
        d = self.checkpoint(data | dict(dflash_config=extra)).drafter
        self.assertEqual((d.windows, d.causal), ((32, 32), (False, False)))
        for key, value in dict(causal=0, swa_window_size=16, has_lm_head=True, dynamic_size=32).items():
            with self.assertRaisesRegex(Refused, key):
                self.read(data | extra | {key: value})

    def test_second_selector(self):
        for rank, limit in ((32, 16), (128, 32)):
            data = SMALL | dict(architectures=["DFlash2DraftModel"], selector_rank=rank, selector_top_k=limit, tap_shift=0)
            ck = self.checkpoint(data)
            self.assertEqual((ck.drafter.selector, ck.drafter.best), (rank, limit))
            proved(LANGUAGE, with_kernels(ck), 3)
            with self.assertRaisesRegex(Refused, "tap_shift"):
                self.read(data | dict(tap_shift=1))
            with self.assertRaisesRegex(Refused, "selector"):
                self.read(data | dict(selector_top_k=48))
            with self.assertRaisesRegex(Refused, "predecessor_codebook"):
                drafter.Checkpoint(self.folder, self.read(SMALL))("pred")

    def test_llama3_turns(self):
        rope = dict(rope_type="llama3", factor=32., low_freq_factor=1., high_freq_factor=4., original_max_position_embeddings=8192)
        d = self.checkpoint(DSPARK | dict(rope_parameters=rope)).drafter
        self.assertEqual(d.config.frequencies, hf_rotation.read_rotation(rope, 1e5, 16, None).frequencies)
        proved(LANGUAGE, d, 3)
        for key, value in dict(low_freq_factor=4., factor=True, high_freq_factor=None).items():
            with self.assertRaises(Refused):
                self.read(DSPARK | dict(rope_parameters=rope | {key: value}))

    def test_float_look_ahead_with_compressed_decoder(self):
        import json
        from types import SimpleNamespace
        from test_draft_kinds import checkpoint
        from fast import read_hf, look_ahead_weights
        from fast.find_model import Source

        weights = checkpoint(self.folder)
        source = Source(self.folder, "local")
        matrix = SimpleNamespace(at=1, shape=(1024, 64), bits=16, block=0, scale_bits=0)
        old = SimpleNamespace(config=read_hf.read_settings(self.folder)[2], matrices=dict(embed=matrix, head=matrix))
        path = self.folder / "config.json"
        raw = json.loads(path.read_text())
        excluded = [k.removesuffix(".weight") for k in weights if k.startswith("mtp.") and weights[k].ndim == 2]
        for fmt in ("nvfp4", "mxfp4"):
            q = dict(quant_method="compressed-tensors", format=fmt + "-pack-quantized",
                     config_groups={"group_0": dict(targets=["Linear"])}, ignore=excluded)
            path.write_text(json.dumps(raw | dict(quantization_config=q)))
            with self.assertRaises(Refused):
                read_hf.read_settings(self.folder)
            layer = look_ahead_weights.Checkpoint(source, old, print)
            np.testing.assert_array_equal(layer.matrix("fc"), weights["mtp.fc.weight"])
            for bad in (dict(ignore=excluded[1:]), dict(config_groups={}), dict(transform_config={"enabled": True})):
                path.write_text(json.dumps(raw | dict(quantization_config=q | bad)))
                with self.assertRaisesRegex(Refused, "quantization_config"):
                    look_ahead_weights.read_settings(self.folder)
        path.write_text(json.dumps(raw | dict(quantization_config=q)))
        weights["mtp.fc.weight"] = weights["mtp.fc.weight"].astype("i8")
        write_tensors(self.folder / "model.safetensors", weights)
        with self.assertRaisesRegex(Refused, "I64"):
            look_ahead_weights.Checkpoint(source, old, print)

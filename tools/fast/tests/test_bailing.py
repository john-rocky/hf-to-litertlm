"""Ling 3 Tiny, including a checkpoint with the names used by the public repository."""
import json
from unittest.mock import patch

import numpy as np

from bailing_compare import PROMPTS, blocks, prepare, programs, rounded, scores
from test_original import Folder, run_model, write_original

from fast import bailing, decoder, kimi_delta, read_hf
from fast.check_agreement import next_scores
from fast.check_file import TYPE, File
from fast.check_half import fault, for_cpu
from fast.check_rounding import compare_with_original
from fast.errors import Differs, Refused
from fast.grouped_experts import choice
from fast.prove_new import ExpertWeights as ExpertProofWeights
from fast.prove_new import prove_graph
from fast.record import Config


def public(weights):
    for name, x in weights.items():
        name = name.replace("model.embed_tokens.", "model.word_embeddings.")
        name = name.replace(".self_attn.", ".attention.").replace(".forget_gate.", ".")
        name = name.replace("3.attention.o_proj.", "3.attention.dense.")
        name = name.replace(".gate.e_score_correction_bias", ".gate.expert_bias")
        if name.endswith(".conv1d.weight"):
            for part, a in zip("qkv", np.split(x, 3)):
                yield name.replace("conv1d", part + "_conv1d"), a
        elif ".experts." in name:
            prefix, op = name.split(".experts.")
            parts = ["gate", "up"] if op == "gate_up_proj" else ["down"]
            for e, expert in enumerate(x):
                for role, a in zip(parts, np.split(expert, len(parts))):
                    yield f"{prefix}.experts.{e}.{role}_proj.weight", a
        else:
            yield name, x


# BailingHybridForCausalLM 5.27.1, eager CPU, full prompt, first eight final logits.
LAST = [
    [.14962536, -.30100870, .10595852, -1.42010880, .04115664, -.71811157, -.13714260, .47739008],
    [-.12918201, -.00511849, -.49655253, 1.31695187, .24860770, -.06815578, -.88099331, -.36268267],
    [.48902777, .32405800, .53808117, -.11209727, -.44908005, -.29014784, .13077512, .09376793],
    [-.65830541, .70821518, -.06517243, .18843807, .00457423, -.54907572, -.31179893, -.35674399],
    [-.04870827, .12235335, .49704736, -.43541175, -1.03490579, .13216084, .14023943, -.64994198],
]


class Ling(Folder):
    def setUp(self):
        super().setUp()
        prepare(self.folder)
        self.model = read_hf.read_model(self.folder, 256)

    def test_author(self):
        for ids, expected in zip(PROMPTS, LAST, strict=True):
            scores = next_scores(self.model, ids, 1)
            np.testing.assert_allclose(scores[-1, :8], expected, atol=2e-5, rtol=0)

    def test_split_filters_and_experts(self):
        ids = PROMPTS[1]
        before = next_scores(self.model, ids, 1)
        with np.load(self.folder / "original.npz") as f:
            weights = dict(public(f))
        changes = dict(architectures=["BailingMoeV3ForCausalLM"], no_kda_lora=True, rope_interleave=True)
        write_original(self.folder, "bailing_hybrid", weights, **changes)
        after = next_scores(read_hf.read_model(self.folder, 256), ids, 1)
        np.testing.assert_array_equal(after, before)
        ids = PROMPTS[2]
        for bits in (4, 8):
            path = self.folder / f"{bits}.litertlm"
            code, told = run_model(self.folder, path, "--bits", bits, "--context", "256", "--threads", "1")
            self.assertEqual(code, 0, told)
            file = File(path)
            line = compare_with_original(file, self.folder, 1)
            self.assertTrue(line.passed, line.sentence)
            calls = programs(file.decoder)
            expected = next_scores(rounded(self.folder, bits), ids, 1)[-1, :8]
            for cuts in (blocks(len(ids)), [1] * len(ids)):
                last = scores(calls, ids, cuts)[-1, :8]
                np.testing.assert_allclose(last, expected, atol=2e-5, rtol=0)
        del weights["model.layers.0.attention.k_conv1d.weight"]
        write_original(self.folder, "bailing_hybrid", weights, **changes)
        with self.assertRaises(Refused):
            read_hf.read_model(self.folder)

    def test_closeness_in_16_bits(self):
        """Only a file that a GPU computes in 16 bits has to stay close there. Ling's asks for 32 bits."""
        for kind, asked in ((bailing.KIND, False), ("llama", True)):
            with self.subTest(kind=kind), patch("fast.model.prove_graph", side_effect=prove_graph) as proof:
                folder = self.folder / kind
                folder.mkdir()
                self.assertEqual(run_model(write_original(folder, kind), self.folder / f"{kind}.litertlm", "--bits", "8", "--context", "256", "--no-test")[0], 0)
                self.assertEqual({call.kwargs["rounded"] for call in proof.call_args_list}, {asked})

    def test_products_in_16_bits(self):
        """The decay, the gates and the short keys stay in 32 bits. The check knows them."""
        path = self.folder / "half.litertlm"
        code, told = run_model(self.folder, path, "--bits", 4, "--context", "256", "--threads", "1", "--form", "products.fp16", "--no-gpu")
        self.assertEqual(code, 0, told)
        file = File(path)
        self.assertTrue(file.half_products)
        self.assertIsNone(fault(file))
        line = compare_with_original(for_cpu(file), self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        sub = file.decoder.subgraph("decode")
        for role in ("b", "forget", "output_gate", "qa", "qb", "kva"):
            with self.subTest(role=role):
                op = next(o for o in sub.operators if file.decoder.name(o) == "FULLY_CONNECTED" and sub.tensors[o.inputs[1]].name.endswith(f".{role}".encode()))
                with patch.object(sub.tensors[op.outputs[0]], "type", TYPE.FLOAT16):
                    self.assertIsNotNone(fault(file))

    def test_configuration(self):
        c = self.model.config
        self.assertEqual(Config.from_dict(json.loads(json.dumps(c.as_dict()))), c)
        self.assertEqual(c.conv_layers, (0, 1, 2))
        self.assertEqual(c.expert_layers, (1, 2, 3))
        for key, value in dict(topk_group=5, n_group=3, kda_safe_gate=False, kda_lower_bound=1,
                               expert_swiglu_limit_list=[0, 0, 1, 0], use_qkv_bias=True, unknown=1,
                               linear_head_dim=16, qk_head_dim=48, sliding_window=64).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                write_original(self.folder, "bailing_hybrid", **{key: value})
                read_hf.read_settings(self.folder)

    def test_library_aliases(self):
        path = self.folder / "config.json"
        saved = json.loads(path.read_text())
        saved.update(linear_head_dim=32, head_dim=16, linear_num_heads=4, linear_conv_kernel_dim=4,
                     layer_types=["linear_attention"] * 3 + ["full_attention"],
                     mlp_layer_types=["dense"] + ["sparse"] * 3,
                     rope_parameters=dict(rope_type="default", rope_theta=saved["rope_theta"]))
        for short, long in (("num_experts_per_tok", "num_experts_per_token"), ("n_group", "num_expert_group"),
                            ("max_position_embeddings", "model_max_length"), ("norm_topk_prob", "moe_renormalize")):
            saved[long] = saved.pop(short)
        path.write_text(json.dumps(saved))
        self.assertEqual(read_hf.read_settings(self.folder, 256)[2], self.model.config)
        saved["n_group"] = 1
        path.write_text(json.dumps(saved))
        with self.assertRaises(Refused):
            read_hf.read_settings(self.folder)

    def test_a_strong_expert_in_a_weak_group(self):
        m = self.model.config.mixture
        p = np.array([[.99, .01, .75, .72, .74, .66, .1, .2]])
        ids, shares = choice(np.log(p / (1-p)), m, [0, 0, 0, 0, .02, 0, 0, 0])
        np.testing.assert_array_equal(ids, [[4, 2]])
        np.testing.assert_allclose(shares, np.array([[.74, .75]]) * m.total / 1.49)

    def test_proof_catches_wrong_decay(self):
        c = self.model.config
        shapes = {k: (1, int(np.prod(v))) if len(v) == 1 or k.endswith(".filter") else v
                  for k, v in bailing.stored_shapes(c, read_hf.shapes(c)).items() if len(v) < 3}
        real = kimi_delta.update

        def twice(g, state, q, k, v, beta, keep):
            return real(g, state, q, k, v, beta, g.multiply(keep, keep))

        def prove():
            graph = decoder.write_graph(c, "max", (4,))
            return prove_graph(graph, c, ExpertProofWeights(shapes))

        self.assertLess(prove(), 1e-6)
        with patch.object(kimi_delta, "update", twice), self.assertRaises(Differs):
            prove()

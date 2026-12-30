"""One matrix for the three inputs of a Nemotron-H layer: in the graphs, in new files and in finished ones."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_command_forms import cli
from test_nemotron_experts import EXPERTS, make, proof, settings
from test_original import Folder
from fast import decoder, forms, model, read_lm, simulate
from fast.check_file import File
from fast.check_run import Program
from fast.check_text import TEXT
from fast.container import Source
from fast.errors import Refused
from fast.hf_config import to_config
from fast.old_graph import Model

ROLES = "z", "channels", "dt"
JOINED = "--form", "mamba_input.joined"


def choose(c, joined, half=True):
    switches = ["steps.short"] + ["products.fp16"] * half + ["mamba_input.joined"] * joined
    return forms.choose(c, "nemotron_h", 4, switches=switches)[0]


def results(c, form):
    """Every output of the prompt and of decode, bit for bit, from the numbers that the proof gives them."""
    outputs = []

    def run(graph, inputs, weights, kernels, watch, **kwargs):
        def capture(t, value):
            if t in graph.outputs:
                outputs.append((value.dtype, value.shape, value.tobytes()))
            watch(t, value)
        return simulate.run(graph, inputs, weights, kernels, capture, **kwargs)

    with patch("fast.prove.run", run):
        proof(c, form, (16, 1))
    return outputs


class Graphs(unittest.TestCase):
    def test_outputs(self):
        for pattern in ("M", "ME*M", "MEM*E"):
            c = to_config(settings(pattern) | (EXPERTS if "E" in pattern else {}), 256)
            for half in (False, True):
                with self.subTest(pattern=pattern, half=half):
                    old = results(c, choose(c, False, half))
                    self.assertTrue(old)
                    self.assertEqual(results(c, choose(c, True, half)), old)

    def test_decode(self):
        c = to_config(settings("M", 8) | dict(hidden_size=2688, mamba_num_heads=64, mamba_head_dim=64, ssm_state_size=128), 4096)

        def ops(joined):
            data = decoder.write_graph(c, choose(c, joined), (16, 1))
            return Model(Source(data)).signature("decode").graph.operators

        old, new = ops(False), ops(True)
        self.assertEqual([o.inputs[1].shape[0] for o in old if o.kind == "FULLY_CONNECTED"][:4], [4096, 6144, 64, 2688])
        self.assertEqual(len(new), len(old) - 1)  # two products and their two casts less, three slices more
        fc, out = [o for o in new if o.kind == "FULLY_CONNECTED"][:2]
        self.assertEqual((fc.inputs[1].shape, out.inputs[1].shape), ((10304, 2688), (2688, 4096)))
        self.assertEqual((fc.inputs[0].type, fc.outputs[0].type), ("FLOAT16", "FLOAT16"))
        cast, = [o for o in new if fc.outputs[0] in o.inputs]
        self.assertEqual((cast.kind, cast.outputs[0].type), ("CAST", "FLOAT32"))
        cuts = [o for o in new if cast.outputs[0] in o.inputs]
        self.assertEqual([(o.kind, o.outputs[0].shape) for o in cuts], [("SLICE", (1, 1, n)) for n in (4096, 6144, 64)])

    def test_who_can_have_it(self):
        with self.assertRaisesRegex(forms.LedgerError, "Mamba layer"):
            choose(to_config(settings("*-"), 256), True)
        for place in ("decode", "prompt"):
            with self.assertRaisesRegex(forms.LedgerError, "together"):
                forms.choose(to_config(settings("M"), 256), "nemotron_h", 4, switches=[f"{place}:mamba_input.joined"])


class Files(Folder):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(model, "check_template", return_value=("ok", True, None)))
        self.enterContext(patch.object(model, "LENGTHS", (16, 1)))
        make(self.folder, "ME*M")

    def build(self, name, *flags):
        path = self.folder / (name + ".litertlm")
        cli("model", self.folder, path, "--context", 256, "--bits", 4, "--threads", 1, "--no-test", "--form", "steps.short", *flags)
        return path

    def same_numbers(self, a, b, joined):
        for i in (0, 3):
            for role in ROLES:
                x, y = a.matrices[f"{i}.{role}"], b.matrices[f"{i}.{role}"]
                self.assertEqual((x.bits, x.block, x.shape), (y.bits, y.block, y.shape))
                for part in ("codes", "scales"):
                    self.assertEqual(bytes(getattr(x, part)(0, x.shape[0])), bytes(getattr(y, part)(0, y.shape[0])))
            self.assertEqual(len({b.matrices[f"{i}.{role}"].at for role in ROLES}), 1 if joined else 3)

    def test_a_finished_file(self):
        path, new = self.build("old", "--form", "products.fp16"), self.folder / "joined.litertlm"
        cli("file", path, new, *JOINED, "--threads", 1, "--no-test")
        told = json.loads(cli("look", new, "--json"))["form_before"]
        for place in ("decode", "prompt"):
            self.assertEqual((told[place]["products"], told[place]["mamba_input"]), ("fp16", "joined"))
        self.assertEqual(told["decode"]["steps"], "short")
        old, joined = read_lm.read(path), read_lm.read(new)
        joined.prove()
        self.same_numbers(old, joined, True)
        program = Program(File(new).decoder, "decode")
        rows = [(d, op.inputs[0]) for d, group in program.operators.items() for op in group if program.graph.name(op) == "odml.short_conv_step"]
        self.assertEqual(len(rows), 2)
        for d, x in rows:
            self.assertIn(x, program.gives(d))

    def test_a_new_file_and_one_for_its_layers(self):
        apart, joined = self.build("apart"), self.build("joined", *JOINED)
        self.same_numbers(read_lm.read(apart), read_lm.read(joined), True)
        again = self.build("again", "--layers-from", joined)
        self.same_numbers(read_lm.read(apart), read_lm.read(again), False)
        both = self.build("both", "--layers-from", apart, *JOINED)
        self.same_numbers(read_lm.read(apart), read_lm.read(both), True)

    def test_a_matrix_of_another_size(self):
        path = self.build("joined", *JOINED)
        read = Model.signature

        def other(self, name):
            call = read(self, name)
            for t in call.graph.tensors:
                if t.place and t.name == "0.in_proj":
                    t.shape = (t.shape[0] - 1, t.shape[1])
            return call

        with patch.object(Model, "signature", other), self.assertRaisesRegex(Refused, "size of 0.in_proj"):
            read_lm.read(path)

    def test_the_runtime(self):
        import litert_lm as lm

        def scores(path):
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=256,
                           cache_dir=str(self.folder), enable_ynnpack=False) as engine:
                with engine.create_session(apply_prompt_template=False) as session:
                    session.run_prefill([" ".join(TEXT.split()[:16])])
                    return session.run_text_scoring([" ".join(TEXT.split()[70:76])]).token_scores[0]

        plain = scores(self.build("apart"))
        self.assertGreater(len(plain), 1)
        np.testing.assert_array_equal(scores(self.build("joined", *JOINED)), plain)


if __name__ == "__main__":
    unittest.main()

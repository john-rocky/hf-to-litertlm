"""Count operations beside the target, including the verified prefix."""
import unittest
from dataclasses import replace
from math import prod

import numpy as np

from fast.drafted import Drafted
from fast.drafter import Drafter
from fast.eagle import Recurrent
from fast.eagle_settings import Eagle
from fast.graph import Model, OP
from fast.parts import forms_of
from fast.record import Config

C = Config(4, 4096, 32, 8, 128, 12288, 151936, 4096, 1e6, 1e-6, prefill_input="tokens")
EAGLE = Eagle(replace(C, layers=1), "eagle3", (0, 1, 2), 7, 0, causal=(True,), windows=(0,),
              short=32000, has_table=True, norm_before_residual=True, position=1)
DFLASH = Drafter(replace(C, layers=5), "dflash2", (0, 1, 2), 8, 0, causal=(True,) * 5, windows=(0,) * 5,
                 bases={f"d{i}.{r}_conv": np.zeros(4 * C.hidden) for i in range(5) for r in ("attention", "mlp")})


def count(d, drafts, prompt=False):
    class Count(Recurrent if d.kind == "eagle3" else Drafted):
        skip = ()

        def layers(self, h):
            h = super().layers(h)
            self.target = len(self.g.sub.operators)
            return h

        def scores(self, h, all_rows=False):
            start = len(self.g.sub.operators)
            result = super().scores(h, all_rows)
            self.skip = range(start, len(self.g.sub.operators))
            return result

    model = Model()
    kind = "prompt" if prompt else "verify"
    g = model.graph(kind)
    form = forms_of("max")[0]
    call = Count(g, C, form if prompt else replace(form, end="logits", input="tokens"),
                 kind, 16 if prompt else drafts + 1, d, drafts, "one_operator")
    call.experts, call.banks = None, None
    call.build()
    model.signature(g, call.inputs, call.outputs)
    dense = products = starts = 0
    for i, op in enumerate(g.sub.operators):
        if i < call.target or i in call.skip:
            continue
        code = model.schema.operatorCodes[op.opcodeIndex].builtinCode
        starts += code != OP.RESHAPE
        if code == OP.FULLY_CONNECTED:
            dense += 1
            products += prod(g.shapes[op.outputs[0]]) * g.shapes[op.inputs[1]][-1]
    return products, dense, starts


class Work(unittest.TestCase):
    def test_verify(self):
        for i, n in enumerate((1, 3, 5, 7)):
            with self.subTest(n=n):
                self.assertEqual(count(EAGLE, n), (67108864 * (n + 1) + 349175808 * n, 3 + 7 * n, (78, 166, 252, 338)[i]))
                self.assertEqual(count(DFLASH, n), (1098907648 * (n + 1) + 623378432 * n, 34, (274, 304, 328, 352)[i]))

    def test_prompt(self):
        self.assertEqual(count(EAGLE, 7, prompt=True)[:2], (16 * 67108864, 3))


class Settings(unittest.TestCase):
    def test_depth_and_numbering(self):
        from fast import draft_settings, drafter, eagle_settings
        from fast.errors import Refused
        from tests.test_draft_eagle import FLAT, SPEC, model

        raw = {k: v for k, v in FLAT.items() if k != "target_layer_ids"}
        for depth in (28, 32, 36, 40):
            self.assertEqual(model(raw, replace(model().config, layers=depth, prefill_input="tokens")).taps,
                             (1, depth // 2 - 1, depth - 4))
        with self.assertRaisesRegex(Refused, "--eagle-taps"):
            model(raw | {"eagle_config": {eagle_settings.AUX: [3, 1, 2]}})
        self.assertEqual(model(raw | {eagle_settings.AUX: [3, 1, 2], "eagle_taps": "2,0,1"}).taps, model(SPEC).taps)
        for settled in (dict(target_layer_ids=[3, 1, 2]), dict(aux_hidden_state_layer_ids=[4, 2, 3])):  # a second declaration leaves one reading
            with self.assertRaisesRegex(Refused, "--eagle-taps disagrees"):
                model(raw | settled | {eagle_settings.AUX: [3, 1, 2], "eagle_taps": "2,0,1"})
        resolving = eagle_settings.resolve(raw, dict(eagle_taps="2,0,1", eagle_position="token", draft_bits=8))
        found = drafter.configured(draft_settings.read(resolving), None)
        self.assertEqual((found.position, found.bits, found.taps), (1, 8, (2, 0, 1)))
        for settings in (raw | dict(architectures=["EagleForCausalLM"]), raw | dict(model_type="eagle2")):
            with self.assertRaisesRegex(Refused, "EAGLE and EAGLE 2"):
                model(settings)

    def test_zip_corruption(self):
        from fast import torch_zip
        from fast.errors import Refused
        from tests.test_draft_eagle_files import AUTHOR, BASE, FILE, archive, model, stored, write_drafter
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            items = stored(write_drafter(root, AUTHOR, BASE))
            valid = archive(items)
            damaged = bytearray(valid)
            damaged[damaged.index(items["fc.weight"].tobytes())] ^= 1
            q = "layers.0.self_attn.q_proj.weight"
            for data in (damaged, valid[:-80], archive(items | {q: items[q].T}), archive(items | {"d2t": items["d2t"][:-1]})):
                with self.assertRaises(Refused):
                    torch_zip.read_checked(lambda i, n: data[i:i+n], len(data), root / FILE, model(AUTHOR, BASE))

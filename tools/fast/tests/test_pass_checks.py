"""Checks on the stored decoder before and after adding draft weights."""
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_draft_kinds import arguments
from test_drafter import LANGUAGE, write_drafter
from test_dflash2 import SMALL
from test_original import read_model, write_original
from test_pass_drafts import SETTINGS

from fast import check_draft_source as source, check_drafts as checks, drafting, drafter, metadata, pack, pass_graph, quantize, spread
from fast.check_file import File, TYPE
from fast.condition import Row
from fast.errors import Refused, Unusable
from fast.find_model import find_model
from fast.pass_file import Language, Plan
from fast.prove import Weights
from fast.prove_new import stand_in_by_name
from fast.prove_states import Memory, settings as linear_settings


class Stored(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.old = cls.folder / "old.litertlm"
        original = read_model(write_original(cls.folder, "dory2"), 128)
        cls.c = original.config
        cls.graph = pass_graph.write(cls.c, [16])
        cls.items = dict(model_type="tf_lite_prefill_decode", model_passes="2")
        with ThreadPoolExecutor(1) as pool:
            cls.weights = dict(quantize.rounded(original.weights, 4, pool)) | original.vectors
            pack.write_file(cls.old, cls.graph, cls.weights, [], items=cls.items)
        cls.file = File(cls.old)
        cls.language = Language(cls.file)
        cls.weights = cls.language.matrices
        cls.sizes = {k: v.shape for k, v in cls.language.matrices.items()}

    def test_draft_packaging_preserves_the_base_weights(self):
        args = SimpleNamespace(old=self.old, form=[], runtime=None)
        plan = Plan(args, checks.check_looped)
        plan.graph = self.graph
        path = self.folder / "repacked.litertlm"
        pack.write_sections(path, plan._parts())
        self.assertTrue(checks.compare_numbers(File(path), self.graph, self.weights).passed)

    def test_decision_rows(self):
        tokens = [4, 5, 7, 9]
        rows = checks.scores_behind(self.old, tokens, 1, 1)
        singles = [checks.scores_behind(self.old, tokens[:i], i-1, 1)[0] for i in range(2, 5)]
        np.testing.assert_allclose(rows, singles, atol=1e-5)
        # The last row gives both choices the same score.
        rows[0], rows[-1] = 0, 0
        rows[0, 2] = 10
        self.assertFalse(checks.follow(rows, 1, [1, 2], [1, 3], 2)[1])

    def damaged(self, name, change, dtype=TYPE.FLOAT32):
        g = self.file.decoder
        t = next(x for x in g.subgraph("prefill_16").tensors if x.name == name.encode())
        b = g.model.buffers[t.buffer]
        data = change(b.data.view("<f4").copy())
        with patch.object(t, "type", dtype), patch.object(b, "data", data.view("u1")):
            with self.subTest(name=name, check="prepared"):
                self.assertFalse(checks.compare_numbers(self.file, self.graph, self.language.matrices).passed)
            with self.subTest(name=name, check="source"), self.assertRaises(Refused):
                source.weights(self.file, self.sizes)

    def test_fade_length_and_type(self):
        for count in (0, 1, 15, 17):
            with self.subTest(count=count):
                self.damaged("1.fade", lambda x: np.tile(x[:12], count))
        self.damaged("1.fade", lambda x: x, TYPE.FLOAT16)
        self.damaged("1.fade", lambda x: np.append(x.view("u1"), np.uint8(0)))

    def test_fade_steps(self):
        for value in (1., -0., np.inf, np.nan):
            def change(x):
                x[-1] = value
                return x
            with self.subTest(value=value):
                self.damaged("1.fade", change)

    def test_filters(self):
        self.damaged("1.filter", lambda x: np.r_[np.zeros(self.c.channels, "f4"), x])
        self.damaged("1.filter", lambda x: x[:-1])
        self.damaged("1.filter", lambda x: x, TYPE.FLOAT16)

    def altered(self, values, **items):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "other.litertlm"
        pack.write_file(path, self.graph, self.weights | values, [], items=self.items | items)
        return File(path)

    def test_decay(self):
        for value in (-1., 0.):
            file = self.altered(dict.fromkeys(("1.fade", "4.fade"), Row(np.full(self.c.linear_heads, value))))
            with self.subTest(value=value, check="prepared"), self.assertRaises(Refused):
                checks.check_looped(file, Language(file))
            with self.subTest(value=value, check="source"), self.assertRaises(Refused):
                source.weights(file, self.sizes)

    def test_sharing(self):
        checks.check_looped(self.file, self.language)
        source.compare_weights(self.file, self.file, self.language)
        for key, other in (("4.fade", "7.fade"), ("4.filter", "7.filter"), ("4.vkq", "7.vkq"),
                           ("5.qkv", "8.qkv"), ("6.reduce", "5.reduce"), ("6.update", "2.o")):
            file = self.altered({key: self.weights[other]})
            language = Language(file)
            with self.subTest(key=key, check="prepared"), self.assertRaisesRegex(Refused, key):
                checks.check_looped(file, language)
            with self.subTest(key=key, check="source"), self.assertRaisesRegex(Refused, key):
                source.compare_weights(file, file, language)

    def test_buffers(self):
        g = self.file.decoder
        good = metadata.caches(self.c).SerializeToString()
        source.executor(good, good, g)
        for name, field, value in (("kv_cache_mc_1", "maximum_sequence_length", 7),
                                   ("kv_cache_mr_1", "type", metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE),
                                   ("kv_cache_k_2", "maximum_sequence_length", 7),
                                   ("kv_cache_v_2", "type", metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE)):
            bad = metadata.caches(self.c)
            state = next(b for b in bad.llm_executor_metadata.state_buffers if b.decode_input_name == name)
            setattr(state, field, value)
            with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                source.executor(bad.SerializeToString(), bad.SerializeToString(), g)

    def test_constants(self):
        g = self.file.decoder
        for sub in (g.subgraph("decode"), next(s for s in g.model.subgraphs if b"body" in s.name)):
            t = next(x for x in sub.tensors if x.buffer and g.model.buffers[x.buffer].data is not None and b"." not in x.name)
            for obj, field, value in ((t, "isVariable", True), (t, "externalBuffer", 11), (g.model.buffers[t.buffer], "offset", 99)):
                with self.subTest(sub=sub.name, field=field), patch.object(obj, field, value):
                    self.assertIsNotNone(checks.difference(pack.tfl.ModelT.InitFromPackedBuf(self.graph, 0), g.model, self.language.matrices))

    def test_long_prompt(self):
        with patch("fast.pass_file.check_signatures", return_value=[2049]), self.assertRaisesRegex(Refused, "2,048"):
            Language(self.file)

    def test_cache_size(self):
        with patch("fast.pass_file.config", return_value=replace(self.c, cache=130)), self.assertRaisesRegex(Refused, "multiple"):
            Language(self.file)

    def test_spread(self):
        with self.assertRaisesRegex(Refused, "spread"):
            Language(self.altered({}, model_spread=spread.KIND))

    def test_float_head(self):
        with self.assertRaisesRegex(Refused, "32 bits"):
            head = quantize.Kept(read_model(self.folder, 128).weights["head"])
            Language(self.altered({"head": head}))

    def test_original(self):
        folder = write_drafter(self.folder / "draft", SETTINGS, self.c)
        other = self.folder / "other"
        other.mkdir()
        write_original(other, "llama")
        both = drafting.Both.__new__(drafting.Both)
        both.a = arguments(self.old, folder, self.folder / "out.litertlm", "--original", str(other))
        both.source, both.plan, both.asked = find_model(str(folder)), SimpleNamespace(old=self.language), None
        with self.assertRaisesRegex(Unusable, "original"):
            both._factor(7)
        both.a.author = str(self.folder)
        self.assertEqual(both._factor(7), 1)

    def test_missing_visit_count(self):
        for setting in (SETTINGS | dict(num_target_layers=None), {k: v for k, v in SETTINGS.items() if k != "num_target_layers"}):
            with redirect_stdout(StringIO()) as out:
                drafter.configured(setting, self.c)
            self.assertIn("10 visits", out.getvalue())

    def test_layout(self):
        for group, rank in ((16., 256.), (32., 128.)):
            d = drafter.configured(SMALL | dict(conv_group_size=group, selector_rank=rank), LANGUAGE)
            self.assertTrue(all(type(n) is int for shape in d.shapes().values() for n in shape))

    def test_nested_layout_sizes_must_match_exactly(self):
        sizes = dict(conv_group_size=16.0, selector_rank=256.0)
        settings = {k: v for k, v in SMALL.items() if k not in sizes}
        d = drafter.configured(settings | dict(dflash_config=sizes), LANGUAGE)
        self.assertTrue(all(type(n) is int for shape in d.shapes().values() for n in shape))
        for key in sizes:
            for value in (True, str(sizes[key]), sizes[key] + 0.01):
                with self.subTest(key=key, value=value), self.assertRaises(Refused):
                    drafter.configured(settings | dict(dflash_config=sizes | {key: value}), LANGUAGE)

    def test_conflicting_kinds(self):
        for kind in ("dspark", "dflash", "qwen3_5"):
            with self.subTest(kind=kind), self.assertRaises(Refused):
                drafter.configured(SMALL | dict(model_type=kind), LANGUAGE)

    def test_joined(self):
        weights = Weights({"0.qkv": (6, 4), "0.q": (2, 4), "0.k": (2, 4), "0.v": (2, 4)})
        with self.assertRaises(Refused):
            stand_in_by_name(weights)(SimpleNamespace(name="weight:0.qkv", shape=(6, 4)))

    def test_operator(self):
        state = self.language.model.signature("decode").inputs["kv_cache_mr_1"]
        result = SimpleNamespace(name="out")
        op = SimpleNamespace(kind="gated_delta_update", inputs=[None]*5+[state], outputs=[None, result], attributes=dict(mode=42))
        s = SimpleNamespace(name="decode", graph=SimpleNamespace(operators=[op]), inputs={state.name: state}, outputs={state.name: result})
        memory = Memory({}, looped=True)
        memory.check(s)
        with patch.object(s, "outputs", {state.name: SimpleNamespace(name="other")}):
            with self.assertRaisesRegex(Refused, "no unique owner"):
                memory.check(s)
        with patch.object(op, "inputs", [None]*4 + [state, None]):
            with self.assertRaisesRegex(Refused, "unbound state input"):
                memory.check(s)
        with self.assertRaisesRegex(Refused, "settings of gated_delta_update"):
            linear_settings(s, self.c, SimpleNamespace(config=LANGUAGE))

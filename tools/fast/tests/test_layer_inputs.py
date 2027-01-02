import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fast import metadata, pack, prompt_graphs
from fast.check_file import File, KIND, OPERATORS
from fast.kinds import OtherModel
from fast.plans import plan_for
from fast.prove_new import prove_graph
from fast.check_kernels import compare_kernels
from fast.check_logits import Comparison
from fast.check_run import Program, attributes
from fast.graph import encoded
from fast.check_weights import compare_weights
from fast.errors import Refused
from fast.read_lm import read
from fast.rewrite import Rewrite, kinds

from layer_fixture import APART, config, write
from test_command_forms import cli
from test_line_ends import packed, tokenizer, with_tokenizer
from test_precision import changed
from test_stop_list import entries, with_stops
from wrong_files import File as Changed


class Layers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.old = write(Path(folder.name) / "old.litertlm")
        cls.result = cls.old.with_name("new.litertlm")
        cls.plan = Rewrite(cls.old)
        cls.plan.write(cls.result)

    def setUp(self):
        self.new = self.old.with_name(self._testMethodName + ".litertlm")

    def test_read(self):
        old = read(self.old)
        self.assertEqual(old.config, config())
        self.assertEqual([x.shape for x in old.tables], [(258, 64), (258, 96)])
        self.assertLess(old.prove(), 1e-11)

    def convert(self, *forms, **options):
        plan = Rewrite(self.old, forms, **options)
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        return plan

    def test_rewrite(self):
        p = self.plan
        self.assertTrue(p.compare(self.result)["same"])
        self.assertEqual(kinds(p.new)["odml.qkv_norm_rope"], 6)
        self.assertEqual(kinds(p.new)["odml.sdpa_transposed"], 6)
        self.assertEqual(kinds(p.new)["odml.swiglu"], 6)
        self.assertEqual(kinds(p.new)["RESHAPE"], 4)
        after = read(self.result)
        self.assertEqual(after.config, config())
        self.assertLess(after.prove(), 1e-11)

    def test_projection_and_groups(self):
        old = read(self.old)
        self.assertEqual(old.matrices["layer_projection"].shape, (96, 64))
        self.assertEqual(old.matrices["projection_norm"].shape, (1, 16))
        for i in range(6):
            self.assertEqual(old.matrices[f"{i}.layer_gate"].shape, (16, 64))
            self.assertEqual(old.matrices[f"{i}.layer_out"].shape, (64, 16))
        steps = self.plan.new.signature("decode").graph.operators
        starts = [o.inputs[1].values().tolist() for o in steps if o.kind == "SLICE" and o.outputs[0].shape == (1, 1, 16)]
        self.assertEqual(starts, [[0, 0, 16 * i] for i in range(6)])

    def test_widths_and_rotations(self):
        steps = self.plan.new.signature("decode").graph.operators
        turns = [o for o in steps if o.kind == "odml.qkv_norm_rope"]
        for i, op in enumerate(turns):
            a = op.attributes
            self.assertEqual((a["head_dim"], a["max_timescale"], a["proportion"]),
                             (32, 1e6, .25) if i % 2 else (16, 10000., 1.))
            self.assertEqual((len(op.inputs), len(op.outputs), a["has_v_norm"]), (4, 3, True) if i < 4 else (3, 1, False))

    def test_norms_and_factors(self):
        steps = self.plan.new.signature("decode").graph.operators
        norms = [o for o in steps if o.kind == "odml.rms_norm"]
        self.assertEqual(len(norms), 2 + 5 * 6)
        factors = [o.inputs[1].values().item() for o in steps if o.kind == "MUL" and o.inputs[1].place]
        c = config()
        self.assertEqual(factors, [c.projection_scale, c.group_scale, *c.factors])

    def test_checks(self):
        old, new = File(self.old), File(self.result)
        line = compare_weights(old, new, 1)
        self.assertTrue(line.passed, line.sentence)
        line = compare_kernels([Program(new.decoder, name) for name in new.decoder.signatures], 1)
        self.assertTrue(line.passed, line.sentence)
        for line in Comparison(old, new, 1).run():
            self.assertTrue(line.passed, line.sentence)

    def test_wrong_kernel(self):
        graph = File(self.result).decoder
        op = next(o for o in graph.subgraph("decode").operators if graph.name(o) == "odml.qkv_norm_rope")
        op.builtinOptions2.compositeAttributes = bytearray(encoded(attributes(op) | {"has_v_norm": False}))
        line = compare_kernels([Program(graph, "decode")], 1)
        self.assertFalse(line.passed)
        self.assertIn("qkv_norm_rope", line.sentence)

    def test_wrong_gain(self):
        old, new = File(self.old), File(self.result)
        graph = new.decoder
        norms = [o for o in graph.subgraph("decode").operators if graph.name(o) == "odml.rms_norm"]
        norms[1].inputs = norms[1].inputs.copy()
        norms[1].inputs[1] = norms[2].inputs[1]
        line = compare_weights(old, new, 1)
        self.assertFalse(line.passed)
        self.assertIn("gains", line.sentence)

    def test_prompt_with_logits(self):
        with patch.dict(APART, end="logits"):
            self.old = write(self.new.with_suffix(".old.litertlm"))
        self.convert()
        line = compare_weights(File(self.old), File(self.new), 1)
        self.assertTrue(line.passed, line.sentence)

    def test_restored_gains(self):
        short = self.new.with_name("short.litertlm")
        Rewrite(self.result, lengths=[8]).write(short)
        Rewrite(short, lengths=[4]).write(self.new)
        old, new = File(short), File(self.new)
        line = compare_weights(old, new, 1)
        self.assertTrue(line.passed, line.sentence)
        graph = new.decoder
        norms = [o for o in graph.subgraph("prefill_4").operators if graph.name(o) == "odml.rms_norm"]
        norms[1].inputs = norms[1].inputs.copy()
        norms[1].inputs[1] = norms[2].inputs[1]
        line = compare_weights(old, new, 1)
        self.assertFalse(line.passed)
        self.assertIn("prefill_4", line.sentence)

    def test_look(self):
        plan = plan_for(self.old, ["logits.softcap"], preview=True)
        words = " ".join(plan.words(plan.report()))
        for part in ["two embedding tables", "normalized projection", "layers 2, 3", "width 32", "soft cap of 30"]:
            self.assertIn(part, words)

    def test_two_products(self):
        self.old = write(self.new.with_suffix(".old"), cache=16)  # keys and values have the same shape
        p = self.convert("attention.two_products")
        self.assertEqual(kinds(p.new)["odml.runtime_bmm"], 12)
        self.assertLess(read(self.new).prove(), 1e-11)
        line = compare_kernels([Program(File(self.new).decoder, "decode")], 1)
        self.assertTrue(line.passed, line.sentence)

    def test_square_caches(self):
        old = File(write(self.new.with_name("square.litertlm"), cache=16))
        self.assertFalse(old.made_here)
        Rewrite(old.path).write(self.new)
        for line in Comparison(old, File(self.new), 1).run():
            self.assertTrue(line.passed, line.sentence)

    def test_square_product(self):
        graph = File(write(self.new, cache=16)).decoder
        for name in ("decode", "prefill_4"):
            program = Program(graph, name)
            op = next(o for o in program.sub.operators if graph.name(o) == "odml.runtime_bmm" and o.inputs[1] == program.outputs["kv_cache_k_2"])
            op.builtinOptions2.compositeAttributes = bytearray(encoded(attributes(op) | {"is_src": True}))
            line = compare_kernels([program], 1)
            with self.subTest(name=name):
                self.assertFalse(line.passed)
                self.assertIn("is_src", line.sentence)

    def test_prompt(self):
        p = self.convert(lengths=[4])
        self.assertEqual(set(p.new.signature_names), {"decode", "prefill_4"})
        prompt = kinds(p.new, "prefill_4")
        self.assertEqual(prompt["odml.cache_update"], 4)
        self.assertEqual(prompt["odml.qkv_norm_rope"], 3)
        self.assertEqual(prompt["odml.rope"], 1)
        self.assertEqual(prompt["odml.sdpa_transposed"], 3)
        self.assertEqual(prompt["TANH"], 0)

    def test_cap_asked_for(self):
        p = self.convert("logits.softcap")
        self.assertEqual(kinds(p.new)["TANH"], 1)
        self.assertEqual(read(self.new).config, config(30.))
        for line in Comparison(File(self.old), File(self.new), 1).run():
            self.assertTrue(line.passed, line.sentence)

    def test_keeps_cap(self):
        self.old = write(self.old.with_name("capped.litertlm"), cap=30.)
        self.convert()
        self.assertEqual(read(self.new).config, config(30.))

    def test_explicit_name(self):
        path = write(self.new, template="{{ messages }}", system={"model_name": "NVIDIA-Nemotron-3.5-Bolt-E4B"})
        self.assertEqual(read(path).config, config())

    def test_gemma_after_underscore(self):
        with self.assertRaisesRegex(OtherModel, "Gemma 4"):
            read(write(self.new, system={"model_name": "google_gemma-4-E4B-it"}))
        other = write(self.new.with_suffix(".other"), system={"model_name": "notgemma-4"})
        self.assertEqual(read(other).config, config())

    def test_identity(self):
        for size in ["E2B", "E4B", "12B", "26B", "31B"]:
            with self.subTest(size=size), self.assertRaisesRegex(OtherModel, r"^This tool does not rewrite Gemma 4\.$"):
                plan_for(write(self.old.with_name(size), system={"model_name": f"Gemma-4-{size}"}))
        for generic in (False, True):
            with self.subTest(generic=generic), self.assertRaises(OtherModel):
                plan_for(write(self.old.with_name(str(generic)), template="{{ messages }}", generic=generic))

    def test_proof(self):
        plan = Rewrite(self.old, ["logits.softcap"], for_check=True)
        weights, _ = plan.old.stand_ins()
        c = plan.old.config
        self.assertLess(prove_graph(plan.graph, c, weights), 1e-11)
        for mistake in ["cache", "group", "norm", "cap"]:
            with self.subTest(mistake=mistake):
                model = pack.tfl.ModelT.InitFromPackedBuf(plan.graph)
                graph = model.subgraphs[next(s.subgraphIndex for s in model.signatureDefs if s.signatureKey == b"decode")]

                def name(o):
                    if o.builtinOptions2:
                        return o.builtinOptions2.name.decode()
                    code = model.operatorCodes[o.opcodeIndex]
                    return OPERATORS[max(code.builtinCode, code.deprecatedBuiltinCode)]

                ops = graph.operators
                if mistake == "cache":
                    attention = [o for o in ops if name(o) == "odml.sdpa_transposed"]
                    attention[4].inputs = attention[4].inputs.copy()
                    attention[4].inputs[1:3] = attention[0].inputs[1:3]
                if mistake == "group":
                    slices = [o for o in ops if name(o) == "SLICE" and tuple(graph.tensors[o.outputs[0]].shape) == (1, 1, c.layer_width)]
                    self.assertEqual(len(slices), c.layers)
                    slices[0].inputs = slices[0].inputs.copy()
                    slices[0].inputs[1] = slices[1].inputs[1]
                if mistake == "norm":
                    self.assertEqual(name(ops[-5]), "odml.rms_norm")
                    ops[-4].inputs = ops[-4].inputs.copy()
                    ops[-4].inputs[0] = ops[-5].inputs[0]
                    del ops[-5]
                if mistake == "cap":
                    ops[-4].outputs = ops[-1].outputs
                    del ops[-3:]
                with self.assertRaises(Refused):
                    prove_graph(pack.packed(model, b"TFL3"), c, weights)

    def test_keeps_room(self):
        for command in (("look", self.old), ("file", self.old, self.new, "--no-test")):
            with self.subTest(command=command):
                self.assertIn("keeps its room", cli(*command, "--context", "open", code=3))
        self.assertFalse(self.new.exists())

    def test_bolt_in_readme(self):
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
        bolt = " ".join(line for line in readme.splitlines() if "Bolt" in line)
        for word in (f"LiteRT-LM {self.plan.oldest_runtime}", "text.original", "tokenizer.thought_marks", "metadata.stop_list"):
            self.assertIn(word, bolt)

    def test_only_a_rewrite(self):
        edits = [("--form", name) for name in ("order", "tokenizer.line_ends", "tokenizer.thought_marks", "metadata.stop_list", "weights.outside", "expert_bias.centred")]
        edits += [("--in-place",), ("--past", "author"), ("--form", "text.original", "--original", self.old.parent)]
        for i, args in enumerate(edits):
            with self.subTest(args=args):
                new = self.new.with_name(f"edit{i}.litertlm")
                self.assertIn("write the decoder anew", cli("file", self.old, new, *args, "--no-test", code=3))
                self.assertFalse(new.exists())

    def test_edits_of_other_models(self):
        edits = [("--form", name) for name in ("metadata.stop_list", "tokenizer.line_ends", "order")] + [("--in-place",)]
        for i, system in enumerate(({}, {"model_name": "Gemma 3n"}, {"model_name": "Gemma 4"})):
            base = write(self.new.with_suffix(f".base{i}"), template="{{ messages }}", generic=True, system=system)
            old = self.new.with_suffix(f".old{i}.litertlm")
            self.with_lines_and_stops(base, old)
            with self.assertRaises(OtherModel):
                Rewrite(old)
            for j, args in enumerate(edits):
                with self.subTest(system=system, args=args):
                    out = self.new.with_suffix(f".{i}.{j}.litertlm")
                    text = cli("file", old, out, *args, "--no-test", "--no-gpu")
                    self.assertTrue(out.exists(), text)

    def test_stop_list_rewrite(self):
        with_stops(self.result, self.new, ["</s>", "?</s>"])
        plan = plan_for(self.new)
        self.assertEqual(plan.report()["rewrite"], "whole")
        plan.write(out := self.new.with_name("mended.litertlm"))
        self.assertEqual(entries(out), ["?</s>", "</s>"])

    def with_lines_and_stops(self, source, path):
        doc = tokenizer()
        doc["model"]["vocab"] = {f"<0x{i:02X}>": i for i in range(256)} | {"<s>": 256, "</s>": 257}
        with_tokenizer(source, lines := path.with_suffix(".lines"), packed(doc))
        with_stops(lines, path, ["</s>", "?</s>"])

    def test_mend_advice(self):
        self.with_lines_and_stops(self.old, self.new)
        for args in ((), ("--json",), ("--form", "products.fp16")):
            text = cli("look", self.new, *args, code=3 if "--form" in args else 0)
            with self.subTest(args=args):
                self.assertNotIn("tokenizer.line_ends", text)
                self.assertNotIn("metadata.stop_list", text)
                if "--form" not in args:
                    self.assertIn("Keeping line ends", text)
                    self.assertIn("Putting the end tokens last", text)

    def test_product_advice(self):
        changed(self.old, self.new, lambda *_: False, note=True)
        text = cli("look", self.new)
        self.assertIn("activations.fp32", text)
        self.assertNotIn("products.fp16", text)

    def test_order_and_retained_embedders(self):
        cli("file", self.old, self.new, "--prompt-lengths", 8, "--form", "order", "--no-test")
        self.assertLess(read(self.new).prove(), 1e-11)
        self.old, self.new = self.new, self.new.with_suffix(".again")
        self.convert(lengths=[4])

    def test_cache_metadata(self):
        for field in ("prefill_input_name", "prefill_output_name", "decode_input_name", "decode_output_name", "type", "sequence_axis"):
            file = Changed(self.result)
            i, section = next((i, s) for i, s in enumerate(file.sections) if s.dataType == KIND.ExecutorMetadataProto)
            meta = metadata.ExecutorMetadata.FromString(file.bytes[section.beginOffset:section.endOffset])
            state = meta.llm_executor_metadata.state_buffers[-1]
            setattr(state, field, {"type": metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE, "sequence_axis": 2}.get(field, "kv_cache_v_2"))
            file.changed[i] = meta.SerializeToString()
            file.write(self.new)
            for check in (Rewrite, self.plan.compare):
                with self.subTest(field=field, check=check), self.assertRaisesRegex(Refused, "cache metadata"):
                    check(self.new)

    def test_missing_value_norm(self):
        for name, pos in (("decode", -1), ("prefill_8", 0)):
            file = Changed(self.result)
            op = file.operators(file.graphs[name], "odml.qkv_norm_rope")[pos]
            a = attributes(op)
            self.assertEqual(a.pop("has_v_norm"), name == "prefill_8")
            op.builtinOptions2.compositeAttributes = bytearray(encoded(a))
            file.write(self.new)
            if name == "prefill_8":
                with self.assertRaisesRegex(Refused, "has_v_norm"):
                    Rewrite(self.new)
            else:
                self.assertLess(read(self.new).prove(), 1e-11)

    def test_open_preview(self):
        old = write(self.new, cache=17, layer_width=34)
        self.assertIn("OLD lets the app choose", cli("look", old, code=3))

    def test_above_fallback(self):
        self.old = write(self.new.with_suffix(".old"), cache=263, asked=260, lengths=[260, 8])
        plan = self.convert(lengths=[260])
        self.assertEqual(plan.old.room, 260)
        sizes, slots = prompt_graphs.sizes_of(self.new)
        self.assertEqual(prompt_graphs.room_for(sizes, slots, 512), 260)
        if importlib.util.find_spec("litert_lm"):
            from fast.check_answers import _ask

            for graphs in (None, []):  # First run and retry.
                _, error, _ = _ask(self.new, 256, "cpu", 1, "0", graphs)
                self.assertIsNone(error)

    def test_projection_readback(self):
        for name in ("decode", "prefill_4"):
            file = Changed(self.result)
            g = file.graphs[name]
            norms = [o for o in file.operators(g, "odml.rms_norm") if g.tensors[o.inputs[1]].name.endswith(b".layer_norm")]
            norms[1].inputs = norms[1].inputs.copy()
            norms[1].inputs[0] = norms[0].inputs[0]
            file.write(self.new)
            with self.subTest(name=name), self.assertRaisesRegex(Refused, name):
                self.plan.compare(self.new)

    def test_slice_readback(self):
        for name in ("decode", "prefill_4"):
            for mistake in ("start", "consumer"):
                file = Changed(self.result)
                g = file.graphs[name]
                slices = [o for o in file.operators(g, "SLICE") if g.tensors[o.outputs[0]].shape[-1] == config().layer_width]
                gate = next(o for o in file.operators(g, "MUL") if o.inputs[1] == slices[1].outputs[0])
                op, wrong = (slices[0], slices[1].inputs[1]) if mistake == "start" else (gate, slices[0].outputs[0])
                op.inputs = op.inputs.copy()
                op.inputs[1] = wrong
                file.write(self.new)
                with self.subTest(name=name, mistake=mistake), self.assertRaisesRegex(Refused, name):
                    self.plan.compare(self.new)

    def test_product_name(self):
        name = "NVIDIA-Nemotron-3.5-Bolt-E4B"
        with self.subTest("shared family"):
            path = write(self.new, template="{{ messages }}", system={"model_name": name, "model_family": "gemma4"})
            self.assertEqual(read(path).config, config())
        for other in ("OtherNemotron-3.5-Bolt-E4B", name + "igger"):
            with self.subTest(other), self.assertRaises(OtherModel):
                read(write(self.new.with_name(other), template="{{ messages }}", system={"model_name": other}))
        for i, template in enumerate(("<|turn>user{{ messages }}<turn|>", "<|channel>thought<channel|>", "{# Gemma 4 chat template #}")):
            with self.subTest(template), self.assertRaisesRegex(OtherModel, "Gemma 4"):
                read(write(self.new.with_suffix(f".gemma{i}"), template=template, system={"model_name": name}))

    def test_table_copies(self):
        with patch.object(pack, "SHARED", ()):  # Give each copy its own scales too.
            old = read(write(self.new, copies=True))
        self.assertEqual(old.config, config())
        table = old.tables[1]
        for offset in (table.at, table.scales_at):
            data = bytearray(self.new.read_bytes())
            data[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaisesRegex(Refused, "token table"):
                read(bytes(data))

    def test_smallest_context(self):
        old = write(self.new.with_suffix(".old"), cache=257, asked=256)
        plan = plan_for(old, lengths=[8])
        report = plan.report()
        self.assertEqual(report["adjustable_room"], [8, 256])
        self.assertIn("choose 8 to 256 tokens", " ".join(plan.words(report)))
        plan.write(self.new)
        self.assertEqual(plan_for(self.new, preview=True).report()["adjustable_room"], [8, 256])
        short = write(self.new.with_suffix(".short"), cache=257, asked=4, lengths=[8])
        for check in (Rewrite, plan.compare):
            with self.subTest(check=check), self.assertRaisesRegex(Refused, "prompt"):
                check(short)

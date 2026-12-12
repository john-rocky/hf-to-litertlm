"""The min-spark checkpoints share their graph but have distinct code and source rows."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from remote_code import MINSPARK_16, MINSPARK_17, Refused, minspark_recipe, vet
from verify_continuation import NEW_TOKENS, OPENINGS


class MinSparkRecipe(unittest.TestCase):
    def test_revision_bindings(self):
        for source, vocab in ((MINSPARK_16, 4096), (MINSPARK_17, 4160)):
            with self.subTest(source=source):
                rc = minspark_recipe(source)
                entry = vet("minspark", rc.requires, rc.code_blobs, "text-generation", None, source)
                self.assertEqual(entry.requires["vocab_size"], vocab)
                self.assertEqual(entry.recipes, ("int8",))
                ref = json.loads((ROOT / entry.reference[source]).read_text())
                self.assertEqual((ref["source"], ref["stop"], ref["new_tokens"]), (source, [2], NEW_TOKENS))
                self.assertEqual([r["prompt"] for r in ref["prompts"]], list(OPENINGS))
                self.assertTrue(all(r["source_prompt_ids"][0] == 2 for r in ref["prompts"]))

    def test_rejects_unreviewed_combinations(self):
        rc = minspark_recipe(MINSPARK_16)
        for name, other in minspark_recipe(MINSPARK_17).code_blobs.items():
            with self.subTest(name=name), self.assertRaises(Refused) as exc:
                vet("minspark", rc.requires, {**rc.code_blobs, name: other}, "text-generation", None, MINSPARK_16)
            self.assertEqual(exc.exception.reason, "remote_recipe_code_changed")
        for src, changes, template in ((MINSPARK_17, {}, None), (MINSPARK_16, {"effort": "high"}, None),
                                       (MINSPARK_16, {}, ""), (MINSPARK_16 + "0", {}, None)):
            with self.subTest(source=src, changes=changes, template=template), self.assertRaises(Refused):
                vet("minspark", {**rc.requires, **changes}, rc.code_blobs, "text-generation", template, src)

    def test_document_mask_and_rotary_tables_use_axis_zero_gathers(self):
        from tempfile import TemporaryDirectory
        from ai_edge_litert import schema_py_generated as fb

        sys.path.insert(0, str(ROOT / "minspark_work"))
        from convert_minspark import export_graph
        from minspark_model import MinSpark

        # Two blocks keep attention (and its document mask) live in prefill.
        cfg = dict(dim=16, ffn_hidden=32, n_heads=2, n_kv_heads=1, prelude_layers=1, coda_layers=1,
                   body_blocks=0, train_loops=1, max_loops=1, vocab_size=16, doc_mask_eos=2,
                   max_seq_len=12, rope_base=10000.)
        with TemporaryDirectory() as directory:
            graph_path = Path(directory) / "float.tflite"
            export_graph(MinSpark(cfg).eval(), 4, cfg["max_seq_len"], graph_path)
            model = fb.Model.GetRootAs(graph_path.read_bytes(), 0)
        self.assertEqual(model.SubgraphsLength(), 2)
        for i in range(2):
            graph = model.Subgraphs(i)
            with self.subTest(graph=graph.Name()):
                tables = []
                for j in range(graph.OperatorsLength()):
                    op = graph.Operators(j)
                    code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                    self.assertNotEqual(code, fb.BuiltinOperator.GATHER_ND)
                    if code == fb.BuiltinOperator.GATHER:
                        options = fb.GatherOptions()
                        options.Init(op.BuiltinOptions().Bytes, op.BuiltinOptions().Pos)
                        self.assertEqual(options.Axis(), 0)
                        tables.append(tuple(graph.Tensors(op.Inputs(0)).ShapeAsNumpy()))
                self.assertCountEqual(tables, [(12,), (12, 8)])

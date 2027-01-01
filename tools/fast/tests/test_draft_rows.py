"""An attention operator must see the rows that its draft cache update writes."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import contract, drafted
from fast.check_draft_source import draft_info
from fast.container import Source
from fast.errors import Differs, Refused
from fast.graph import INT32, OP
from fast.old_graph import Model
from tests.test_drafted import DFLASH, DSPARK, LANGUAGE, LAYERS, made, proved


class DraftRows(unittest.TestCase):
    def test_heads_in_order(self):
        language = replace(LANGUAGE, heads=8, window=12, window_layers=(1, 3))
        block = replace(DSPARK, windows=(9, 0), causal=(False, True))
        graph, worst = proved(language, block, 4, "rows", "rows")
        self.assertLess(worst, 1e-12)
        model = Model(Source(graph))
        self.assertEqual(contract.broken(model), [])
        call = model.signature("verify")
        self.assertEqual(draft_info(call, "dspark 4 rows")["check"], "rows")
        for wrong in ("pairs", "one_operator"):
            with self.assertRaisesRegex(Refused, "model_drafts"):
                draft_info(call, f"dspark 4 {wrong}")
        net = contract.Net(call)
        ops = [o for o in call.graph.operators if o.kind == contract.ATTENTION]
        self.assertEqual(len(ops), language.layers + LAYERS.layers)
        masks = [o.inputs[3] for o in ops]
        self.assertEqual(masks[:2], masks[2:4])
        self.assertEqual(len(set(masks)), 4)
        for i, op in enumerate(ops):
            q, k, v, mask, live = op.inputs
            c, rows = (language, 5) if i < language.layers else (LAYERS, block.block)
            folded = rows * (c.heads // c.kv_heads)
            self.assertEqual(q.shape, (1, c.kv_heads, folded, c.head_dim))
            slots = language.cache if i < language.layers else language.cache + 8
            self.assertEqual(k.shape[2], slots)
            self.assertEqual(mask.shape, (*q.shape[:3], slots))
            self.assertEqual(mask.type, "BOOL")
            self.assertFalse(op.attributes["is_causal"])
            self.assertEqual(list(net.live_range(op)), [])
            if i < language.layers:
                self.assertIs(live, ops[0].inputs[4])
                places = 23 + np.arange(rows)[:, None]
                seen = np.arange(language.cache) <= places
                if i in language.window_layers:
                    seen &= np.arange(language.cache) > places - language.window
                np.testing.assert_array_equal(net.value(mask, 23), np.tile(seen, (1, c.kv_heads, c.heads // c.kv_heads, 1)))

    def test_equal_heads_and_one_key_head(self):
        for j in (1, LANGUAGE.heads):
            c = replace(LANGUAGE, kv_heads=j)
            d = replace(DFLASH, config=replace(LAYERS, kv_heads=j))
            graph, worst = proved(c, d, 3, "max", "rows")
            self.assertLess(worst, 1e-12)
            model = Model(Source(graph))
            self.assertEqual(contract.broken(model), [])
            call = model.signature("verify")
            draft_info(call, "dflash 3 rows")
            op = next(o for o in call.graph.operators if o.kind == contract.ATTENTION)
            self.assertEqual(op.inputs[0].shape, (1, c.heads, 4, c.head_dim))
            self.assertEqual(op.inputs[3].shape, (1, c.heads, 4, c.cache))

    def test_short_and_wide_layers(self):
        for c, count, rows in ((replace(LANGUAGE, head_dim=128), 2, [6]), (replace(LANGUAGE, head_dim=256), 4, [2, 2, 1]),
                               (replace(LANGUAGE, heads=1, kv_heads=1), 3, [2, 2]), (LANGUAGE, 1, [2])):
            with self.subTest(c=c, count=count):
                call = Model(Source(made(c, DSPARK, count, check="rows"))).signature("verify")
                draft_info(call, f"dspark {count} rows")
                actual = [op.inputs[0].shape[2] for op in call.graph.operators if op.kind == contract.ATTENTION]
                self.assertEqual(actual, rows * c.layers + [10] * LAYERS.layers)

    def test_longer_rows_for_the_language_model_only(self):
        language = replace(LANGUAGE, heads=16, head_dim=128)
        block = replace(DSPARK, config=replace(LAYERS, head_dim=256))
        for check in ("rows", "pairs", "one_operator"):
            call = Model(Source(made(language, block, 4, "max", check))).signature("verify")
            draft_info(call, f"dspark 4 {check}")
            ops = [op for op in call.graph.operators if op.kind == contract.ATTENTION]
            widths = [op.inputs[0].shape[2] for op in ops]
            if check == "rows":
                self.assertEqual(widths, [40] * language.layers + [2, 2, 1] * LAYERS.layers)
                self.assertEqual(ops[0].inputs[3].shape, (1, 2, 40, language.cache))
            else:
                self.assertEqual(widths, ([2, 2, 1] if check == "pairs" else [5]) * (language.layers + LAYERS.layers))

    def test_one_mask_for_folded_rows_is_wrong(self):
        for i in (0, -1):
            for dropped in (False, True):
                model = Model(Source(made(check="rows")))
                call = model.signature("verify")
                op = [o for o in call.graph.operators if o.kind == contract.ATTENTION][i]
                if dropped:
                    op.attributes["is_causal"] = True
                else:
                    op.inputs[3].shape = (1, 1, *op.inputs[3].shape[2:])
                self.assertIn(("rows_of_heads", contract.WRONG), [(f.check, f.effect) for f in contract.broken(model)])
                with self.assertRaisesRegex(Refused, "model_drafts"):
                    draft_info(call, "dspark 4 rows")

    def test_proof_needs_the_rows_in_order(self):
        copies = drafted.mask_heads

        def wrong(g, mask, heads, group):
            _, _, t, slots = g.shapes[mask]
            row = g.slice(mask, [0, 0, 0, 0], [1, 1, 1, slots])
            return copies(g, g.concat([row] * t, 2), heads, group)

        with patch.object(drafted, "mask_heads", wrong), self.assertRaises(Differs):
            proved(LANGUAGE, DSPARK, 4, "max", "rows")
        with patch.object(drafted, "mask_heads", wrong):
            call = Model(Source(made(check="rows"))).signature("verify")
            with self.assertRaisesRegex(Refused, "model_drafts"):
                draft_info(call, "dspark 4 rows")

    def attention_ranges(self, offset):
        attention = drafted.sdpa
        changed = []

        def with_range(graph, queries, keys, values, mask, live, **options):
            if offset and not changed:
                extra = graph.constant([0, offset, offset, 0, 0, 0, 0], [1, 1, 1, 7], INT32)
                live = graph.op(OP.ADD, [live, extra], [1, 1, 1, 7], INT32)
                changed.append(True)
            return attention(graph, queries, keys, values, mask, live, **options)

        with patch.object(drafted, "sdpa", with_range):
            graph = Model(Source(made()))
        self.assertEqual(len(changed), int(bool(offset)))
        net = contract.Net(graph.signature("verify"))
        operators = [op for op in net.graph.operators if op.kind == contract.ATTENTION]
        rows = [net.rows_behind(op) for op in operators]
        self.assertEqual(rows, [0, 0, 0, 0, DSPARK.block, DSPARK.block])
        writes = [op for op in net.graph.operators if op.kind == contract.WRITE]
        self.assertEqual([net.rows_behind(op) for op in writes], rows)
        return [list(net.live_range(op)) for op in operators]

    def test_the_attention_sees_all_written_rows(self):
        self.assertEqual(self.attention_ranges(0), [[]] * 6)

    def check_wrong_range(self, offset):
        lines = self.attention_ranges(offset)
        faults = [line for group in lines for line in group]
        end = 7 + 5 + DSPARK.block
        self.assertEqual(faults, [
            ("live_range", contract.WRONG,
             f"for 10 tokens from position 7 on it is told [7, {end + offset}, {end + offset}], and right is [7, {end}, {end}]."),
        ])
        self.assertEqual(lines[0:4] + lines[5:], [[]] * 5)

    def test_the_attention_is_told_one_row_too_many(self):
        self.check_wrong_range(1)

    def test_the_attention_is_told_one_row_too_few(self):
        self.check_wrong_range(-1)


if __name__ == "__main__":
    unittest.main()

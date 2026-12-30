"""An attention operator must see the rows that its draft cache update writes."""

import unittest
from unittest.mock import patch

from fast import contract, drafted
from fast.container import Source
from fast.graph import INT32, OP
from fast.old_graph import Model
from tests.test_drafted import DSPARK, made


class DraftRows(unittest.TestCase):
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

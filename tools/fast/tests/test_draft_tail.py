"""Overlapping verifier calls at the last slots, with a fresh plain draft for each."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from fast import drafted, prove_verify
from fast.container import Source
from fast.errors import Differs
from fast.graph import INT32, OP
from fast.prove import LIMIT, Weights
from fast.prove_drafts import Model, Passes, prove_drafts, stand_ins
from tests.test_dflash2 import C, D
from tests.test_drafted import DFLASH, DSPARK, made, shapes


class Tail(unittest.TestCase):
    def test_last_starts(self):
        c = replace(C, cache=80)
        for draft, first in ((DFLASH, 73), (D, 73), (DSPARK, 72), (replace(DSPARK, causal=(True, True)), 74)):
            d = replace(draft, config=replace(draft.config, cache=c.cache, vocab=c.vocab))
            data = made(c, d, 3)
            p = Passes(Model(Source(data)), "prefill_16", c, d, 3, stand_ins(Weights(shapes(c)), d))
            at = p.one(p.prompt, 0)
            while at < first - 1:
                at = p.one("decode", at)
            # Check the last exact fit, then reject at every possible start.
            with (patch.object(p, "context_rows", wraps=p.context_rows) as prefix,
                  patch.object(p, "next_drafts", wraps=p.next_drafts) as proposals):
                for start in range(at, 77):
                    with self.subTest(kind=d.kind, first=first, start=start):
                        end = p.one("verify", start, 0)
                        self.assertEqual(end, start + 1)
                        self.assertEqual(prefix.call_args.args[:3], ("verify", start, end))
                        self.assertEqual(proposals.call_args.args[:2], (start, end))

    def test_draft_capacity_equals_selector_size_and_grouped_prompt(self):
        c = replace(C, cache=252)
        d = replace(D, config=replace(D.config, cache=c.cache))
        data = made(c, d, 3, prompts=(16, 128))
        prove_drafts(data, c, d, 3, stand_ins(Weights(shapes(c)), d))

    def test_executor_checks_both_layouts(self):
        from types import SimpleNamespace
        from fast import check_draft_source, draft_caches, metadata
        from fast.check_file import Graph
        from fast.errors import Refused

        before = metadata.caches(C).SerializeToString()

        def notes(rows):
            return b"".join(draft_caches.with_caches(before, C, D.config.layers, rows=rows)())

        for extra in (0, 4):
            with patch.object(drafted, "scratch", return_value=extra):
                data = made(C, D, 3)
            graph = Graph(SimpleNamespace(map=data, sections=[]), None, None, 0, len(data))
            self.assertEqual(graph.slots(), C.cache)
            check_draft_source.executor(before, notes(extra), graph)
            with self.assertRaisesRegex(Refused, "kv_cache"):
                check_draft_source.executor(before, notes(4 - extra), graph)

    def test_old_cache_and_clipped_range_fail_both_proofs(self):
        c = replace(C, cache=80)
        d = replace(DFLASH, config=replace(DFLASH.config, cache=c.cache, vocab=c.vocab))
        views = drafted.Drafted.views

        def clipped(call, *args):
            masks, live = views(call, *args)
            limit = call.g.constant([c.cache], [1, 1, 1, 1], INT32)
            return masks, call.whole(OP.MINIMUM, [live, limit], [1, 1, 1, 7])

        with patch.object(drafted, "scratch", return_value=0), patch.object(drafted.Drafted, "views", clipped):
            old = made(c, d, 3)
        weights = stand_ins(Weights(shapes(c)), d)
        with self.assertRaisesRegex(Differs, "kv_cache_k_4.*position 73"):
            prove_drafts(old, c, d, 3, weights)
        with self.assertRaisesRegex(Differs, "draft cache range"):
            prove_verify.trials(Model(Source(old)), c, d, 3, weights, LIMIT)
        # A long enough range alone cannot repair a shifted write.
        with patch.object(drafted, "scratch", return_value=0):
            short = made(c, d, 3)
        with self.assertRaisesRegex(Differs, "overwrites earlier rows"):
            prove_verify.trials(Model(Source(short)), c, d, 3, weights, LIMIT)

"""Numerical challenges for the new attention paths."""
from unittest.mock import patch

from test_kimi import Calls
from fast import kimi_delta, latent
from fast.errors import Differs
from fast.prove import LIMIT


class Proof(Calls):
    def test_prompt_scores(self):
        # A cache-only prompt on this fixture stops before its only attention.
        both = dict(cache="written", attention="written", mask="float", kimi_cache="split")
        prompt = dict(both, end="logits", kimi="block")
        self.assertLess(self.prove(prompt, both), LIMIT)
        attend = latent.split_attention

        def incorrect(call, q, k, v, gate):
            if not call.decode:
                plain, tail = q
                q = plain, call.g.multiply(tail, call.g.number(0))
            return attend(call, q, k, v, gate)

        with patch.object(latent, "split_attention", incorrect), self.assertRaises(Differs):
            self.prove(prompt, both)

    def test_wrong_matrix(self):
        read = kimi_delta.two_reads

        def incorrect(g, old, *args):
            y, new = read(g, old, *args)
            return y, g.multiply(new, g.number(.9))

        both = dict(cache="written", attention="written", mask="float")
        with patch.object(kimi_delta, "two_reads", incorrect), self.assertRaises(Differs):
            self.prove(both, dict(both, kimi_read="direct", kimi_unit="rms"))

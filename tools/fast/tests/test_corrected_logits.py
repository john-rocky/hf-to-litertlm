"""Compare both signatures on the same tokens, with unrounded weight ports."""
from dataclasses import replace
from itertools import product

from fast import forms
from fast.container import Source
from fast.decoder import write_graph
from fast.old_graph import Model
from fast.read_hf import read_model
from fast.rewrite import without_precision
from tests.corrected_model import CLASSES, checkpoint
from tests.corrected_plain import logits
from tests.test_latent_logits import arrays, gap, TOKENS
from tests.test_original import Folder


def graphs(c, kind):
    ledger = forms.load()
    # Enumerate each selectable layout in both signatures. Distinct layouts
    # sharing a signature need only one comparison of that signature.
    for attn, rotation, inside in product(("rows", "one_operator", "two_products"),
                                         ("fused", "written", "operator"), (False, True)):
        switches = ["attention." + attn, "rotation." + rotation] + ["experts.with_dense"] * inside
        if attn == "rows":
            switches[0] = "decode:attention.rows"
        try:
            form = forms.choose(c, kind, 4, switches=switches, ledger=ledger)[0]
        except forms.LedgerError:
            continue
        layout = forms.model_layout(c, form)
        result = without_precision(form)
        result["prompt"]["end"] = "logits"
        yield switches, layout, Model(Source(write_graph(layout, result, (20, 16, 4))))


class Logits(Folder):
    def test_graphs(self):
        for kind in CLASSES:
            c, w = checkpoint(self.folder, kind)
            expected = logits(c, w, TOKENS)
            original = read_model(self.folder, 128)
            count, worst = 0, 0
            for names, layout, graph in graphs(replace(original.config, prefill_input="tokens"), kind):
                with self.subTest(kind=kind, switches=names):
                    data = arrays(original, layout.mixture.inside)
                    err = max(gap(graph, data, steps, expected) for steps in
                              ([1]*25, [20]+[1]*5, [16, 4]+[1]*5))
                    self.assertLess(err, 1e-4)
                    count += 1
                    worst = max(worst, err)
            self.assertGreaterEqual(count, 4)
            print(kind, count, worst, flush=True)

    def test_dots_unnormalized(self):
        c, w = checkpoint(self.folder, "dots1", norm_topk_prob=False)
        expected = logits(c, w, TOKENS)
        original = read_model(self.folder, 128)
        layout = replace(original.config, prefill_input="tokens")
        graph = Model(Source(write_graph(layout, {"prompt": {"end": "logits"}}, (20,))))
        self.assertLess(gap(graph, arrays(original, 0), [20]+[1]*5, expected), 1e-4)

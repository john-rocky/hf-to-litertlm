"""One query and key reduction, with the original epsilon and gate signs."""
from test_kimi import Calls


class Norms(Calls):
    def test_joined(self):
        file = self.packed("kimi_norm.joined")
        for signature in file.decoder.signatures:
            sub = file.decoder.subgraph(signature)
            ops = [file.decoder.name(op) for op in sub.operators]
            self.assertNotIn("NEG", ops)
            self.assertEqual(ops.count("SQUARE"), len(self.c.conv_layers))
        self.compare(file)

    def test_one_graph_at_a_time(self):
        for place, signature in (("prompt", "prefill_16"), ("decode", "decode")):
            with self.subTest(place=place):
                graph = self.packed(place + ":kimi_norm.joined").decoder
                (self.folder / "4.litertlm").rename(self.folder / f"{place}.litertlm")
                for name in graph.signatures:
                    tensors = graph.subgraph(name).tensors
                    self.assertEqual(any((t.name or b"").endswith(b".positive_rate") for t in tensors), name == signature)
                    self.assertEqual(any((t.name or b"").endswith(b".rate") for t in tensors), name != signature)

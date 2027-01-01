"""Reply forms on an independent random checkpoint."""
from test_kimi import Calls
from test_kimi_products import ALL
from test_forms import EIGHT
from fast import forms

NEW = ("kimi_cache.split", "kimi_read.direct", "kimi_unit.rms", "kimi_router.reuse")


class Reply(Calls):
    def test_split(self):
        file = self.packed(NEW[0])
        graph = file.decoder
        for name in graph.signatures:
            sub = graph.subgraph(name)
            for ports in graph.ports(name):
                for part, shape in (("k", [1, 1, 256, 16]), ("v", [1, 1, 32, 256])):
                    self.assertEqual(list(sub.tensors[ports[f"kv_cache_{part}_3"]].shape), shape)
        self.compare(file)

    def test_direct(self):
        file = self.packed(NEW[1])
        sub = file.decoder.subgraph("decode")
        for i in self.c.conv_layers:
            state = file.decoder.ports("decode")[1][self.c.states(i)[1]]
            self.assertEqual([file.decoder.name(o) for o in sub.operators if state in o.inputs], ["BATCH_MATMUL"])
        self.compare(file)

    def test_rms(self):
        file = self.packed(NEW[2])
        ops = [file.decoder.name(o) for o in file.decoder.subgraph("decode").operators]
        self.assertNotIn("RSQRT", ops)
        self.compare(file)

    def test_reuse(self):
        self.compare(self.packed(NEW[3]))

    def test_combined(self):
        self.compare(self.packed(*ALL[:-1], *NEW))

    def test_choices(self):
        for switch in NEW:
            with self.assertRaises(forms.LedgerError):
                forms.choose(EIGHT, "", 4, switches=[switch])
            with self.assertRaises(forms.LedgerError):
                forms.choose(self.c, "", 4, switches=["prompt:" + switch])

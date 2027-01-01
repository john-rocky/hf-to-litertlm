"""The names that connect the states of Mamba between prefill and decode, and the check of the token table under another spelling."""
import unittest
from types import SimpleNamespace

from fast import check_conditions, metadata
from fast.container import Source
from fast.graph import Model as Writer
from fast.old_graph import Model

STATES = "kv_cache_mc_0", "kv_cache_mr_0"
FIELDS = "prefill_input_name", "prefill_output_name", "decode_input_name", "decode_output_name"


def graphs():
    model = Writer()
    for name in ("prefill_16", "decode"):
        g = model.graph(name)
        x = {state: g.tensor([1, 4, 8]) for state in STATES}
        model.signature(g, x, {state: g.concat([t], 2) for state, t in x.items()})
    return Model(Source(bytes(model.serialize())))


class Names(unittest.TestCase):
    def found(self, **other):
        meta = metadata.ExecutorMetadata()
        for i, state in enumerate(STATES):
            meta.llm_executor_metadata.state_buffers.add(**{field: other.get(f"{field}_{i}", state) for field in FIELDS})
        file = SimpleNamespace(others=lambda: {("ExecutorMetadataProto", None): meta.SerializeToString()})
        return [(b.check, b.where) for b in check_conditions._states(file, graphs())]

    def test_right(self):
        self.assertEqual(self.found(), [])

    def test_wrong_name(self):
        for field in FIELDS[:2] + FIELDS[3:]:
            for name in ("wrong", "", STATES[1]):
                with self.subTest(field=field, name=name):
                    where = "decode" if field.startswith("decode") else "prefill_16"
                    self.assertEqual(self.found(**{field + "_0": name}), [("states", where)])

    def test_two_states_exchanged(self):
        self.assertEqual(self.found(decode_output_name_0=STATES[1], decode_output_name_1=STATES[0]), [("states", "decode")])

    def test_missing(self):
        file = SimpleNamespace(others=dict)
        self.assertEqual([b.check for b in check_conditions._states(file, graphs())], ["states"])


if __name__ == "__main__":
    unittest.main()

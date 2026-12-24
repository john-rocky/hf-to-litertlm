"""The table of the tokens in a file whose decoder takes vectors: a small graph of its own turns tokens into them."""
import numpy as np

from .errors import Refused
from .old_graph import OUTSIDE, Model, constant
from .pack import RUN
from .prove import LIMIT, difference
from .simulate import StandIn, random, run
from .stored import StoredMatrix

EMBEDDER = "tf_lite_embedder"
FORM = "input.tokens"
SAMPLE_ROWS = 64


def table_of(container, config):
    """The matrix behind the embedder of a file. It is refused when the embedder does more than take rows out of one table."""
    found = [s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER]
    if len(found) != 1:
        raise Refused(f"The decoder takes vectors, and the file has {len(found)} graphs that make them from tokens, not one.")
    model = Model(container.source, found[0].begin, lambda group: outside(container, group))
    size, tables = (config.vocab, config.hidden), []
    for name in model.signature_names:
        graph = model.signature(name).graph
        rows = {t.place[0]: t for o in graph.operators for t in o.inputs if constant(graph, t) and t.shape == size}
        if len(rows) != 1:
            raise Refused(f"The graph {name} has {len(rows)} tables of {size[0]} tokens, not one.")
        tables.append(StoredMatrix(graph, *rows.values()))
        if not same_numbers(tables[0], tables[-1]):
            raise Refused(f"The graph {name} takes the vectors of the tokens from another table than the others.")
        prove_table(name, graph, tables[-1])
    return tables[0]


def outside(container, group):
    name, _, other = group.partition(":")
    return container.weights_of(other.lower() or EMBEDDER) if name == OUTSIDE else None


def same_numbers(a, b):
    """Whether two matrices of a file have the same numbers, scales included."""
    alike = (a.at, a.shape, a.bits, a.block, a.scale_bits) == (b.at, b.shape, b.bits, b.block, b.scale_bits)
    return alike and (a.scale_bits == 0 or a.scales_at == b.scales_at or a.scales(0, a.shape[0]) == b.scales(0, b.shape[0]))


def equal(a, b, *, sample=False):
    """Compare the layout, all scales and all codes, or only evenly spaced rows of codes for a file at an address."""
    if (a.shape, a.bits, a.block, a.scale_bits) != (b.shape, b.bits, b.block, b.scale_bits):
        return False
    rows = max(1, RUN * 8 // (a.shape[1] * a.bits))
    parts = [(start, min(rows, a.shape[0] - start)) for start in range(0, a.shape[0], rows)]
    if not all(bytes(a.scales(*p)) == bytes(b.scales(*p)) for p in parts):
        return False
    if sample and a.shape[0] > SAMPLE_ROWS:
        parts = [(i * (a.shape[0] - 1) // (SAMPLE_ROWS - 1), 1) for i in range(SAMPLE_ROWS)]
    return all(bytes(a.codes(*p)) == bytes(b.codes(*p)) for p in parts)


def prove_table(name, graph, table):
    """Shows with random numbers that the graph gives the row of the table for every token, and nothing else."""
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise Refused(f"The graph {name} takes more than the tokens, which this tool does not know.")
    stand_in = StandIn("embed", table.shape)
    tokens = np.abs(random("tokens", graph.inputs[0].shape) * 1000).astype(np.int64) % table.shape[0]
    vectors = run(graph, [tokens], lambda t: stand_in if t.place and t.place[0] == table.at else None)[0]
    want = stand_in.take(tokens.reshape(-1))
    if vectors.size != want.size or difference(vectors.reshape(want.shape), want) > LIMIT:
        raise Refused(f"The graph {name} does more to the vectors of the tokens than to read them from the table.")

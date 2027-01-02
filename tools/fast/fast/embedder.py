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
INT8_BLOCKS = "The processor's EMBEDDING_LOOKUP needs one scale per INT8 row. Only INT4 and INT2 can have block scales."
WARNING = (
    "The checks of this tool do not show whether the answers stay as good with the token table inside decode. "
    "Ask the old file and the new one the same 600 questions or more on your GPU, and compare the right answers, before you use the new one."
)
SAMPLE_ROWS = 64
LARGEST_SHARE = 0.1  # of the old file: a second copy of the table that is larger goes in only by name


def table_of(container, config, *, padding=0):
    """The matrix behind the embedder of a file. It is refused when the embedder does more than take rows out of one table."""
    found = [s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == EMBEDDER]
    if len(found) != 1:
        raise Refused(f"The decoder takes vectors, and the file has {len(found)} graphs that make them from tokens, not one.")
    model = Model(container.source, found[0].begin, lambda group: outside(container, group))
    size, tables = (config.vocab, config.hidden), []
    for name in model.signature_names:
        call = model.signature(name)
        graph = call.graph
        rows = {t.place[0]: t for o in graph.operators for t in o.inputs if constant(graph, t) and t.shape == size}
        if len(rows) != 1:
            raise Refused(f"The graph {name} has {len(rows)} tables of {size[0]} tokens, not one.")
        tables.append(StoredMatrix(graph, *rows.values()))
        if tables[-1].bits == 8 and tables[-1].block and any(o.kind == "EMBEDDING_LOOKUP" for o in graph.operators):
            raise Refused(INT8_BLOCKS)
        if not same_numbers(tables[0], tables[-1]):
            raise Refused(f"The graph {name} takes the vectors of the tokens from another table than the others.")
        prove_table(call, tables[-1], padding)
    if not tables:
        raise Refused("The embedder graph has no readable token table.")
    return tables[0]


def for_a_graph(table, head, half=False):
    """The table, when it can stand in the graph of the last matrix. A GPU makes one matrix of all tensors that name the same bytes, and reads every
    one of them with the scales of the first: no error tells that the others are wrong then."""
    if table.at == head.at and not same_numbers(table, head):
        raise Refused("The token table and output matrix share a storage address but differ in layout or scales. Keep the token lookup in its separate graph.")
    if table.bits == 16:
        raise Refused(f"The token table has 16-bit numbers, and a GPU does not look tokens up in such a table. "
                      f"Omit --form {FORM} to keep the separate token lookup.")
    if half and table.bits in (4, 8):
        check_range(table)
    return table


def check_range(table):
    """A lookup moved from the processor must also fit the GPU's range after scaling."""
    from .precision import LARGEST

    width = table.block or table.shape[1]
    rows = max(1, RUN // table.shape[1])
    bound = 1 << (table.bits - 1)
    for start in range(0, table.shape[0], rows):
        count = min(rows, table.shape[0] - start)
        scales = np.frombuffer(table.scales(start, count), f"<f{table.scale_bits // 8}").reshape(count, -1)
        if not np.isfinite(scales).all() or (np.abs(scales) > LARGEST).any():
            raise Refused("A scale of the token table is outside the range of 16 bits.")
        for i in np.flatnonzero((np.abs(scales) > LARGEST / bound).any(1)):
            codes = np.frombuffer(table.codes(start + int(i), 1), "i1")
            if table.bits == 4:
                codes = np.stack(((codes << 4) >> 4, codes >> 4), axis=1)
            peaks = np.abs(codes.astype("i2")).reshape(-1, width).max(1)
            if (peaks * np.abs(scales[i].astype("f8")) > LARGEST).any():
                raise Refused("A token vector is outside the range of 16 bits.")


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


def prove_table(call, table, padding=0, scale=1.):
    """Check that sampled tokens give their own table rows with any picture columns set to zero."""
    from .accounted import check_rounding, token_indices
    from .flow import Flow
    from .rotation import LOOKUPS

    name, graph = call.name, call.graph
    if len(graph.inputs) != 1 or len(graph.outputs) != 1:
        raise Refused(f"The graph {name} takes more than the tokens, which this tool does not know.")
    flow = Flow(call)
    token_input, = flow.inputs.values()
    for s in flow.forward([token_input])[0]:
        if s.kind == "CAST":
            check_rounding(flow, name, s)
        if s.kind in LOOKUPS:
            rows, indices = s.inputs[LOOKUPS[s.kind]], s.inputs[1 - LOOKUPS[s.kind]]
            if rows in flow.fixed and flow.tensors[rows].place[0] == table.at:
                token_indices(flow, name, token_input, indices)
    stand_in = StandIn("embed", table.shape)
    tokens = np.abs(random("tokens", graph.inputs[0].shape) * 1000).astype(np.int64) % table.shape[0]

    def check(ids):
        vectors = run(graph, [ids], lambda t: stand_in if t.place and t.place[0] == table.at else None)[0]
        want = stand_in.take(ids.reshape(-1)) * scale
        if padding:
            if vectors.shape != (*ids.shape, table.shape[1] + padding) or vectors[..., -padding:].any():
                raise Refused("The token table must give zeros in the picture columns of a word.")
            vectors = vectors[..., :-padding]
        if vectors.size != want.size or difference(vectors.reshape(want.shape), want) > LIMIT:
            raise Refused(f"The graph {name} does more to the vectors of the tokens than to read them from the table.")

    check(tokens)
    if tokens.size == 1 or padding:
        # A one-token call can miss clipping at either end of the vocabulary.
        check(np.zeros_like(tokens))
        check(np.full_like(tokens, table.shape[0] - 1))


def same_scales(file):
    """The new file holds every matrix once, as decode reads it, so the old prompt graphs must read the same numbers in the same way."""
    decode = file.model.signature("decode").graph
    pieces = [(n, x) for n, m in file.matrices.items() for x in getattr(m, "pieces", (m,))]
    stored = {m.at: type(m)(decode, m.tensor) for _, m in pieces if m.scale_bits and m.tensor.model is decode.model}
    names = {m.at: n for n, m in pieces}
    for name in file.model.signature_names:
        graph = file.model.signature(name).graph
        for tensor in graph.tensors:
            one = stored.get(tensor.place[0]) if tensor.place else None
            if one is not None and tensor is not one.tensor and not same_numbers(one, type(one)(graph, tensor)):
                raise Refused(f"The graph {name} reads the weight {names[tensor.place[0]]} with other scales than decode, and the new file can hold only one kind.")

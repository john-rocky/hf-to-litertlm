"""The table of cosine and sine that some graphs turn their heads by: how many positions it has to hold, and that its numbers are right."""
from dataclasses import replace

import numpy as np

from .errors import Refused
from .flow import Flow
from .graph import frequencies
from .rotation import Tables, agrees, before_sizes, factors_of, in_pieces, looked_up, pairs_of
from .roles import hidden_values
from .simulate import Part


def table_of(signature):
    """The Tables of cosine and sine in which a graph looks up its rotation, or None."""
    flow = Flow(signature)
    return looked_up(flow, hidden_values(flow)[1])


def end_of_table(signature, cache):
    """Return the number of rotation rows when the table ends before the cache."""
    tables = table_of(signature)
    rows = len(tables.cosine) if tables else cache
    return rows if rows < cache else None


def worked_out(signature, rows):
    """The Tables of a graph that finds its angle in pieces, for the positions 0 to rows - 1; None for every other graph. Comparisons tell the pieces
    apart, so no position speaks for another one: each of them is run."""
    flow = Flow(signature)
    factors = before_sizes(flow, factors_of(flow, hidden_values(flow)[1]))
    if not in_pieces(flow, factors):
        return None
    part = Part(signature, [flow.tensors[x] for x in factors])
    if len(factors) != 2 or set(part.ports) != {"input_pos"}:
        raise Refused("The graph finds the angle of a position in pieces, which it tells apart by comparisons, and not once for all layers; this tool can not run every position then.")
    t = part.inputs[0].shape[0]
    found = [[x.reshape(t, -1) for x in part.values(input_pos=np.arange(at, at + t))] for at in range(0, rows, t)]
    cosine, sine = (np.concatenate(x)[:rows] for x in zip(*found))
    return Tables(cosine, sine, ()) if np.any(cosine[0]) else Tables(sine, cosine, ())  # at position 0 the sine is 0


def loses_length(old, new, cache):
    """Whether the new model can not be made longer than its cache, though the old one could: it has a table where the old one computes.

    Only a runtime that is told --allow_context_length_expansion goes beyond the length that a placeholder in the file stands for."""
    return cache % 2 == 1 and table_of(old.signature("decode")) is None and table_of(new.signature("decode")) is not None


def check_rows(rows, cache, old=False):
    """A table of the rotation needs a row for every position that the runtime can reach, and a length of its own. An old file may end its table
    at the length that the runtime takes when it is asked for none: the largest multiple of 256 below a placeholder."""
    if rows < (cache // 256 * 256 if old and cache % 2 else cache):
        raise Refused(f"The table for the rotation of the heads has {rows} rows and the cache {cache} places: behind the last row a CPU stops and a GPU goes on with wrong numbers.")
    if rows == cache and cache % 2:  # the runtime replaces a placeholder in every shape where it stands, and would cut the table
        raise Refused(f"The table for the rotation of the heads has {rows} rows, the number that stands for the length of the context in this file: a runtime that is asked for less cuts the table too.")


def with_tables(model, config, weights, old=False):
    """(config, weights, the number of positions its table holds or None) for a model whose graphs may look up cosine and sine.

    A table that is no weight, as the graph writer makes it, holds numbers rounded to 32 bits, and so does a graph that finds its angle in pieces. It is
    shown here that they are those of the frequencies in the Config, in every graph the same ones; the comparison number by number then takes
    them as they are."""
    if getattr(config, "dash", False):
        from .check_ocr_dash import check_tables
        check_tables(model, config)
        return config, weights, config.cache
    if config.learned_positions:
        from .given import largest_room
        if largest_room(config.cache) > config.learned_positions:
            raise Refused("The context cannot exceed the number of learned positions.")
        return config, weights, config.learned_positions
    if config.given_rotation:  # front.py shows for these that every graph has the same numbers at every position
        return config, weights, None
    rows = len(weights("cos")) if config.tables else None
    if config.tables:
        check_rows(rows, config.cache, old)
    find, near = table_of, 0.0
    if (tables := find(model.signature("decode"))) is None:
        find, near = lambda signature: worked_out(signature, config.cache + config.cache % 2), 1e-12  # both compute in 64 bits
        if (tables := find(model.signature("decode"))) is None:
            return config, weights, rows
    rows = len(tables.cosine)
    check_rows(rows, config.cache, old)
    for name in model.signature_names:
        other = tables if name == "decode" else find(model.signature(name))
        if other is None or any(a.shape != b.shape or np.abs(a - b).max() > near for a, b in zip(other[:2], tables[:2])):
            raise Refused(f"The graph {name} turns the heads by other numbers than decode.")
    if config.tables:
        return config, weights, rows
    width = 2 * len(config.frequencies) or config.turned or config.head_dim
    if not agrees(pairs_of(tables, width), config.frequencies or frequencies(config.theta, width), config.rope_gain):
        if find is table_of:
            raise Refused("The table for the rotation of the heads does not hold the cosine and sine of the model's frequencies.")
        raise Refused("The numbers that turn the heads are not, at every position, the cosine and sine of the model's frequencies.")
    known = {"cos": tables.cosine, "sin": tables.sine}
    return replace(config, tables=True), lambda name: known[name] if name in known else weights(name), rows

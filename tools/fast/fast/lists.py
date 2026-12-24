"""Whether every list of whole numbers in a graph has a place of its own.

The runtime puts the real number of tokens into the shapes of a graph where they lie in the file (UpdateMagicNumberInDimensions in LiteRT).
If the inputs of an operator were the same bytes as such a shape, the operator would read another tensor from then on. The tables look
right all the same, and only an answer shows it."""
from .errors import Refused

SUBGRAPHS = 2  # fields of the tables, by their numbers in the schema of TFLite
TENSORS, INPUTS, OUTPUTS, OPERATORS = 0, 1, 2, 3  # of a graph; those of an operator have the same numbers for its inputs and outputs
SHAPE, OPEN_SHAPE = 0, 7  # of a tensor


def each_once(table):
    """Refuses the graph with the root `table` (see container.Table) when two of its lists begin at the same place."""
    seen = {}
    for place, what in lists(table):
        if place in seen:
            raise Refused(f"The new graph is packed wrongly: {seen[place]} and {what} are the same bytes, and the runtime writes into some of them.")
        seen[place] = what
    return len(seen)


def lists(table):
    """(where it begins, what it is) for every shape, and for the inputs and outputs of every operator and graph."""
    for number, graph in enumerate(table.tables(SUBGRAPHS)):
        named = [(graph, INPUTS, f"the inputs of graph {number}"), (graph, OUTPUTS, f"the outputs of graph {number}")]
        for i, tensor in enumerate(graph.tables(TENSORS)):
            named += [(tensor, field, f"the shape of tensor {i} in graph {number}") for field in (SHAPE, OPEN_SHAPE)]
        for i, operator in enumerate(graph.tables(OPERATORS)):
            named += [(operator, INPUTS, f"the inputs of operator {i} in graph {number}"), (operator, OUTPUTS, f"the outputs of operator {i} in graph {number}")]
        for owner, field, what in named:
            place, count = owner.vector(field)
            if count:
                yield place, what

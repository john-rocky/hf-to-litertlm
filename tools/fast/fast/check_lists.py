"""Does the runtime change the operators of a graph when it writes the real lengths into the shapes?

A graph file names the shape of each tensor, and the inputs and outputs of each operator, as a list of 32-bit whole numbers. A writer may
store equal lists once. But a graph can be made for a length that only holds a place: a prime number, such as 4,099 slots or 53 tokens.
The runtime puts the real length there when it opens the file, and also in place of its multiples, in the very bytes of the shapes. If the inputs of an operator that reads
tensor 53 are the same bytes as the shape [53], this operator reads another tensor from then on. Equal lists without such a number, or
one list for two shapes, do no harm."""
from litert_lm_builder import tflite_schema_py_generated as tfl


def shared_lists(file):
    """[(the length, the shape it stands in, what else these bytes are)] for each list that the runtime would spoil."""
    found = []
    for graph in [file.decoder, *file.helpers]:
        model = tfl.Model.GetRootAs(memoryview(file.map)[graph.begin :], 0)  # not at graph.begin: it can be above 4 GiB, and places count in 32 bits
        subs = [model.Subgraphs(i) for i in range(model.SubgraphsLength())]
        lengths, shapes = replaced_lengths(graph), {}
        for s, sub in enumerate(subs if lengths else []):
            for i in range(sub.TensorsLength()):
                shape = sub.Tensors(i).ShapeAsNumpy() if sub.Tensors(i).ShapeLength() else ()
                if (here := changed_number(shape, lengths)) is not None:
                    shapes.setdefault(_address(shape), (here, f"the shape of tensor {i} in graph {s}"))
        for s, sub in enumerate(subs if shapes else []):
            for what, numbers in _lists_of_tensors(sub):
                if _address(numbers) in shapes:
                    found.append((*shapes[_address(numbers)], f"{what} in graph {s}"))
    return found


def changed_number(shape, lengths):
    """The first number of a shape that the runtime changes, or None: a placeholder or a multiple of one."""
    return next((int(n) for n in shape if n > 0 and any(n % length == 0 for length in lengths)), None)


def replaced_lengths(graph):
    """The numbers that the runtime takes for placeholders: primes from 11 on that stand last in the shape of a mask or of positions,
    second in that of blocks of the context, or first in that of the scores."""
    found = set()
    for signature in graph.signatures:
        tensors, (inputs, outputs) = graph.subgraph(signature).tensors, graph.ports(signature)
        ports = [(name, tensors[i].shape, ("mask", -1), ("pos", -1), ("idx_block", 1)) for name, i in inputs.items()]
        ports += [(name, tensors[i].shape, ("logits", 0)) for name, i in outputs.items()]
        for name, shape, *places in ports:
            found |= {int(shape[at]) for part, at in places if part in name and shape is not None and len(shape) > max(at, 0)}
    return {n for n in found if n > 10 and all(n % d for d in range(2, int(n**0.5) + 1))}


def _lists_of_tensors(sub):
    for i in range(sub.OperatorsLength()):
        op = sub.Operators(i)
        if op.InputsLength():
            yield f"the inputs of operator {i}", op.InputsAsNumpy()
        if op.OutputsLength():
            yield f"the outputs of operator {i}", op.OutputsAsNumpy()
    if sub.InputsLength():
        yield "the inputs", sub.InputsAsNumpy()
    if sub.OutputsLength():
        yield "the outputs", sub.OutputsAsNumpy()


def _address(numbers):
    return numbers.__array_interface__["data"][0]

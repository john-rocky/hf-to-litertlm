"""Open a MiniCPM5-2B file and list its int4 weights with their block scales."""
import litertlm_section_swap as swap
from ai_edge_litert.schema_py_generated import TensorType as T
from graph import Graph, mapped

LAYERS = 42


def sections(path):
    data = mapped(path)
    return [data[s.beginOffset:s.endOffset] for s in swap.read_header(path).sectionMetadata.objects]


def open_graph(path):
    return Graph(*sections(path)[3:])


def tables(graph, key="decode"):
    """The weight and scale tensors of every fully connected operator, in operator order."""
    root = graph.m.subgraphs[graph.sigs[key].subgraphIndex]
    for t in graph.weights(key):
        if t.type == T.INT4:
            d = t.quantization.details
            s = root.tensors[d.scales]
            assert d.blockSize == 32 and s.type == T.FLOAT16 and list(s.shape) == [t.shape[0], t.shape[1]//32]
            yield t, s

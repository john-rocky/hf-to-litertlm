"""The export of an N-layer graph that holds the big weights of one layer.

Load a one-layer float32 cut, then add layers 1 .. N-1 built by the author's own layer class whose q/k/v/o and MLP
weights are the mapped tensors of layer 0. The exporter keys its constants by storage address, shape and stride (it has
to: every signature reads the same weights), so the graph is the N-layer one and the file holds one layer. Norm weights
are small and get one distinct stand-in each (common.norm_tag). untie() then gives every layer its own weight tensors,
still over the shared data; quant.py quantizes that graph, and pack.py --fill puts each layer's own values in."""
import copy
import json

import numpy as np
import torch
import mkl_warm  # noqa: F401  before any other torch call

from common import LAYER, norm_tag

BIG = LAYER[:7]


def set_layers(cfg, n):
    cfg.num_hidden_layers = n
    for key in ("mlp_only_layers", "layer_types"):
        v = getattr(cfg, key, None)
        if v:
            setattr(cfg, key, list(range(n)) if key == "mlp_only_layers" else [v[0]] * n)


def grow(name, model, n):
    cfg, layers = model.config, model.model.layers
    assert len(layers) == 1 and cfg.num_hidden_layers == 1
    first = dict(layers[0].named_parameters())
    assert set(first) == {f"{k}.weight" for k in LAYER} and not list(layers[0].buffers()), list(first)
    set_layers(cfg, n)
    for i in range(n):
        if i:
            with torch.device("meta"):
                layer = type(layers[0])(cfg, i)
            assert {k: tuple(p.shape) for k, p in layer.named_parameters()} == {k: tuple(p.shape) for k, p in first.items()}
            layers.append(layer.eval())
        for k in LAYER:
            mod = layers[i].get_submodule(k)
            data = first[f"{k}.weight"].data if k in BIG else torch.from_numpy(norm_tag(name, i, LAYER.index(k) - 7).copy()).view(first[f"{k}.weight"].shape)
            mod.weight = torch.nn.Parameter(data, requires_grad=False)
    assert not [k for k, p in model.named_parameters() if p.is_meta] and not [k for k, b in model.named_buffers() if b.is_meta]
    for key, attr in (("layer_idx", "layer_idx"),):
        assert all(getattr(m, attr, i) == i for i, l in enumerate(layers) for m in l.modules()), key
    model.eval()
    print(f"tied: {n} layers over the big weights of one", flush=True)


def install(name, n):
    from litert_torch.generative.export_hf.core import export_lib
    load = export_lib.load_model

    def load_model(*args, **kwargs):
        art = load(*args, **kwargs)
        grow(name, art.model, n)
        for c in (art.model_config, art.text_model_config):  # transformers keeps its own copy in the model
            set_layers(c, n)
        return art

    export_lib.load_model = load_model


def untie(path):
    """One weight tensor per FULLY_CONNECTED op (the converter merges equal constants of one subgraph)."""
    from litert_quantizer import qtyping
    from litert_quantizer.utils import tfl_flatbuffer_utils as fu
    from litert_quantizer.model_modifier import ModelModifier, _PackedBufferData
    m = fu.read_model(str(path))
    fc = [i for i, c in enumerate(m.operatorCodes) if max(c.builtinCode, c.deprecatedBuiltinCode) == qtyping.BuiltinOperator.FULLY_CONNECTED]
    added = 0
    for g in m.subgraphs:
        seen = set()
        for op in g.operators:
            if op.opcodeIndex not in fc:
                continue
            w = int(op.inputs[1])
            if w in seen:
                t = copy.copy(g.tensors[w])
                t.name = t.name + b"/op%d" % len(g.tensors)
                g.tensors.append(t)
                op.inputs = np.array([op.inputs[0], len(g.tensors) - 1, *op.inputs[2:]], np.int32)
                added += 1
            seen.add(w)
    out = path.with_suffix(".untied")
    mod = ModelModifier(m)
    mod._serialize_model(m, _PackedBufferData(m), serialize_to_path=str(out))
    out.replace(path)
    print("UNTIED", path, json.dumps(dict(tensors_added=added, bytes=path.stat().st_size)), flush=True)

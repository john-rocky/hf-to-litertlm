"""Make a sharded checkpoint and run generated graphs with the original float matrices."""
import json
from unittest.mock import patch

import numpy as np

from fast import decoder, simulate
from fast.container import Source
from fast.expert_weights import Bank
from fast.graph import WEIGHT
from fast.old_graph import Model
from fast.pack import JOINED
from tests.plain_router import TOKENS
from tests.test_expert_checks import byte_tokenizer
from tests.test_expert_weights import save
from tests.test_original import TEMPLATE


def checkpoint(folder, settings, weights):
    (folder / "config.json").write_text(json.dumps(settings))
    special = [dict(id=i, content=w, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False)
               for i, w in enumerate(("<unk>", "<|start|>", "<|end|>"))]
    path = folder / "tokenizer.json"
    path.write_text(json.dumps(dict(added_tokens=special)))
    byte_tokenizer(path)
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    names = list(weights)
    np.random.default_rng(99).shuffle(names)
    index = {}
    for i in range(2):
        shard = f"part{i}.safetensors"
        some = {key: weights[key] for key in names[i::2]}
        save(folder / shard, some, "F32")
        index.update(dict.fromkeys(some, shard))
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def float_graph(original):
    """Run the real operators with float checkpoint weights in place of codes and unit expert scales."""
    graph = decoder.write_graph(original.config, {"prompt": {"end": "logits", "input": "tokens"}}, (20, 16, 4, 1))
    model = Model(Source(graph))
    arrays = {}
    for key, w in original.weights.items():
        if isinstance(w, Bank):
            data = np.stack([w.expert(e) for e in range(w.experts)], axis=1)
            arrays[key + "_codes"] = np.pad(data, ((0, 0), (0, -w.experts % 4), (0, 0)))
        elif key.endswith(".expert_router"):
            arrays[key] = np.pad(w.rows(0, w.shape[0]), ((0, -w.shape[0] % 4), (0, 0)))
        else:
            arrays[key] = w.rows(0, w.shape[0])
    for key, w in original.vectors.items():
        arrays[key] = np.frombuffer(w.codes(0, 1), "<f4")

    def weight(t):
        if not t.name.startswith(WEIGHT):
            return None
        name = t.name[len(WEIGHT):]
        layer, _, role = name.rpartition(".")
        if role.endswith("_scales"):
            return np.ones(t.shape, "f4")
        if role in JOINED:
            return np.concatenate([arrays[layer + "." + part] for part in JOINED[role]]).reshape(t.shape)
        return arrays[name].reshape(t.shape)

    def run(lengths):
        cache, start, outputs = {}, 0, {}
        for n in lengths:
            sig = model.signature(f"prefill_{n}" if n else "decode")
            end = start + (n or 1)
            positions = np.arange(start, end)
            data = dict(tokens=TOKENS[start:end], input_pos=positions, param_tensor=np.array([start, end, end, 0, 0, 0, 0]),
                        mask=np.arange(original.config.cache) <= positions[:, None]) | cache
            values = {t: data[name].reshape(t.shape) if name in data else np.zeros(t.shape, "f4")
                      for name, t in sig.inputs.items()}
            number_type = simulate.number_type
            with patch.object(simulate, "number_type", lambda t: np.float32 if t.type == "FLOAT32" else number_type(t)):
                result = simulate.run(sig.graph, [values[t] for t in sig.graph.inputs], weight)
            found = dict(zip(sig.graph.outputs, result))
            cache = {name: found[t] for name, t in sig.outputs.items()}
            outputs[end - 1] = cache.pop("logits").ravel()
            start = end
        return outputs

    return run

"""Write the SHA-256 of small decoder graphs, one per line. Run from tools/fast."""
import hashlib
from dataclasses import replace

import test_fields as fields
import test_model_parts as parts
import test_original as original
import test_short_proof as short
import test_writer as writer
from fast.decoder import write_graph
from fast.hf_config import settled, to_config
from fast.record import MambaConfig


def show(name, data):
    if not isinstance(data, str):
        print(hashlib.sha256(data).hexdigest(), name)


def graphs():
    for kind, t in original.TYPES.items():
        settings = original.BASE | dict(model_type=kind, architectures=[t.name]) | original.OWN.get(kind, {})
        c = to_config(settled(settings), 256)
        show(kind, write_graph(c, "max", (8, 1)))
    for parallel in (True, False):
        c = MambaConfig(**(writer.SIZES | dict(layers=2 if parallel else 3)), conv_layers=(0, 1),
                        mamba_heads=2, mamba_width=16, state_size=32, parallel_attention=parallel)
        show(f"Mamba {parallel}", write_graph(c, "max", (8, 1)))
    for form in writer.FORMS:
        for name, c in parts.MODELS.items():
            show(f"{name} {form}", write_graph(c, form, (8, 4)))
        for name, c in short.MODELS.items():
            show(f"short {name} {form}", write_graph(c, form, short.LENGTHS))
        for name, (c, x) in (fields.MODEL | fields.WRITING).items():
            show(f"field {name} {form}", fields.graph(replace(c, **{name: x}, **fields.FOLLOW.get(name, {})), form))
    for seed in range(writer.COUNT):
        show(f"writer {seed}", writer.written(writer.random_case(seed)))


if __name__ == "__main__":
    graphs()

"""Float32 Depthformer with the pinned model's streaming layers and checkpoint mapper."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import sequence_layers.mlx as sl
from flax.traverse_util import unflatten_dict
from magenta_rt.mlx import depthformer, load_weights, model
from magenta_rt.mlx.export import _flatten_state, _unflatten_state
from safetensors import safe_open
from variants import PARAMETERS


class Generator:
    def __init__(self, variant="mrt3_base"):
        mx.set_default_device(mx.cpu)
        self.variant = variant
        exp = model.get_model_class(variant)()
        exp.compute_dtype = mx.float32
        self.input_spec = sl.ChannelSpec((exp.input_num_channels,), mx.int32)
        self.model = exp.depthformer_config().make()
        self.sampler = self.model.get_sampler_sequence_layer()

    def initial(self):
        raw = self.sampler.get_initial_state(1, self.input_spec, training=False, constants={})
        flat, self.structure = _flatten_state(raw)
        return flat

    def step(self, condition, forced, *flat):
        state = _unflatten_state(list(flat), self.structure)
        scores = []

        def argmax(logits, *, valid_range, logits_window, **_kwargs):
            start, end = valid_range
            if logits_window is None:
                logits = logits.apply_values(lambda v: v[..., start:end])
            scores.append(logits.values)
            return logits.apply_values(lambda v: mx.argmax(v, axis=-1).astype(mx.int32) + start)

        with patch.object(depthformer, "_sample_categorical_with_temperature", argmax):
            x = sl.Sequence(condition, mx.ones((1, 1), mx.bool_))
            out, next_state = self.sampler.step(x, state, training=False, constants={"forced_output": forced})
        return [out.values, mx.stack(scores, axis=-2), *_flatten_state(next_state)[0]]

    def load(self, checkpoint):
        # Build deferred layers lazily. The upstream mapper replaces these parameters
        # before the first inference, so eager allocation of random weights is unnecessary.
        flat = self.initial()
        self.step(mx.zeros((1, 1, *self.input_spec.shape), mx.int32), mx.full((1, 12), -1, mx.int32), *flat)
        sampler = SimpleNamespace(
            depthformer=self.model, spectrostream=None, parameters=self.model.parameters
        )

        # safe_open reads each requested tensor on demand. The pinned mapper still
        # performs all the kernel reshapes, transposes and concatenations.
        with safe_open(str(checkpoint), framework="np") as checkpoint_file, ExitStack() as ctx:

            class Tensor:
                def __init__(self, key):
                    self.key = key

                def __array__(self, dtype=None, copy=None):
                    return np.asarray(checkpoint_file.get_tensor(self.key), dtype=dtype)

            checkpoint_keys = checkpoint_file.keys()
            tree = unflatten_dict(
                {
                    tuple(key.split("/")): Tensor(key)
                    for key in checkpoint_keys
                    if key.startswith("params/depthformer/")
                }
            )
            tree["params"]["soundstream"] = {}
            ctx.enter_context(patch.object(load_weights, "_load_jax_params", return_value=tree))
            ctx.enter_context(patch.object(load_weights, "materialize_deferred", lambda *a, **k: None))
            ctx.enter_context(patch.object(load_weights, "load_spectrostream_weights", return_value=0))
            ctx.enter_context(patch.object(load_weights, "convert_to_bf16", lambda _: None))
            print(
                "Loading original float32 parameters with the upstream final bfloat16 cast disabled",
                flush=True,
            )
            load_weights.load_weights(sampler, checkpoint, self.input_spec.shape[0])
            count = load_weights._loaded_param_count[0]
            if count != PARAMETERS[self.variant]:
                raise ValueError(f"Incomplete {self.variant} checkpoint mapping: loaded {count} parameters")

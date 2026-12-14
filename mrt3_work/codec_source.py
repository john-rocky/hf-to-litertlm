"""Load just the three SpectroStream resources into the pinned upstream MLX codec."""

from pathlib import Path

import mlx.core as mx
from magenta_rt.mlx import model, spectrostream
from magenta_rt.mlx.spectrostream.load_weights import _load_jax_params, load_spectrostream_weights


def load_codec(snapshot, variant="mrt3_base"):
    mx.set_default_device(mx.cpu)
    resources = Path(snapshot) / "resources/spectrostream"
    depth = model.get_model_class(variant)().spectrostream.rvq_truncation_level
    codec = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
        rvq_truncation_level=depth, use_unique_codes=False
    ).make()
    params = _load_jax_params(resources / "decoder.safetensors")["params"]
    params["quantizer"] = _load_jax_params(resources / "quantizer.safetensors")["params"]["soundstream"][
        "quantizer"
    ]
    load_spectrostream_weights(
        codec, None, soundstream_params=params, encoder_path=resources / "encoder.safetensors"
    )
    codec.quantizer.precompute_codebook_norms()
    return codec, depth

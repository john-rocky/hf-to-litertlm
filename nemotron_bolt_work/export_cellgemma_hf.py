"""Use the pinned exporter's Gemma 4 per-layer embedding path for a flat text checkpoint."""
from dataclasses import replace
from functools import partial
import os
from pathlib import Path
import runpy
from unittest import mock

import torch
from transformers import Gemma4Config, Gemma4ForCausalLM, Gemma4ForConditionalGeneration


class CappedHead(torch.nn.Module):
    """The Gemma 4 export calls lm_head directly. Restore CellGemma's final softcap."""

    def __init__(self, linear, cap):
        super().__init__()
        self.linear = linear
        self.cap = cap

    def forward(self, hidden_states):
        return torch.tanh(self.linear(hidden_states) / self.cap) * self.cap


def with_per_layer_embedder(artifacts):
    flat = artifacts.model
    if flat.config.model_type != "gemma4_text" or not flat.config.hidden_size_per_layer_input:
        raise ValueError("expected a Gemma 4 text checkpoint with per-layer embeddings")
    config = Gemma4Config(text_config=flat.config, dtype=flat.dtype)
    # The pinned exportables address model.language_model and config.text_config.
    # Create only their outer container. Reuse every parameter from the loaded LM.
    with torch.device("meta"):
        wrapped = Gemma4ForConditionalGeneration(config)
    wrapped.model.language_model = flat.model
    cap = flat.config.final_logit_softcapping
    wrapped.lm_head = flat.lm_head if cap is None else CappedHead(flat.lm_head, cap)
    wrapped.generation_config = flat.generation_config
    wrapped.generation_config.eos_token_id = [
        artifacts.tokenizer.eos_token_id, artifacts.tokenizer.convert_tokens_to_ids("<turn|>")
    ]
    wrapped.eval()
    if {id(p) for p in wrapped.parameters()} != {id(p) for p in flat.parameters()}:
        raise ValueError("the export wrapper changed the parameter set")
    if any(b.is_meta for b in wrapped.buffers()):
        raise ValueError("the export wrapper has an uninitialized buffer")
    return replace(artifacts, model=wrapped, model_config=config)


def main():
    # Match the import order of export_clamped_hf, including its schema shim.
    from litert_torch.generative.export_hf import export_main  # noqa: F401
    from litert_torch.generative.export_hf.core import export_lib
    from litert_torch.generative.export_hf.model_ext.gemma4 import patch  # noqa: F401

    window = os.environ.get("CELLGEMMA_WINDOW_DECODE")
    if window in ("1", "slice"):
        from cellgemma_cpu_attention import enable_windowed_decode
        enable_windowed_decode(use_slice=window == "slice")

    load = export_lib.load_model

    def load_cellgemma(*args, **kwargs):
        # Both HF constructors see the same flat config. Avoid inferring a
        # grouped expert kernel on this dense model when LiteRT patches the inner class.
        dense_loader = partial(Gemma4ForCausalLM.from_pretrained, experts_implementation="eager")
        with mock.patch.object(Gemma4ForCausalLM, "from_pretrained", dense_loader):
            return with_per_layer_embedder(load(*args, **kwargs))

    export_lib.load_model = load_cellgemma
    runpy.run_path(str(Path(__file__).with_name("export_clamped_hf.py")), run_name="__main__")


if __name__ == "__main__":
    main()

"""Run a pinned family's float export with the installed builder."""
import sys
from types import SimpleNamespace
from unittest.mock import patch

from bundle_types import build_bundle, model_type
from inline_weights import inline_export_flags
from quantizer_compat import checkout_export


def run_cli(argv):
    checkout_export()  # load the pinned checkout before importing its CLI
    from litert_torch.cli import main
    from litert_torch.generative.export_hf.core import litert_lm_builder as packager

    flags = inline_export_flags()
    with patch.object(sys, "argv", argv + flags):
        if flags or hasattr(packager.litertlm_builder, "TfLiteModelType"):
            return main()
        # 115a136 expects enum members and calls build(stream) with no
        # placement option. Adapt just its module reference for this call.
        with patch.object(packager, "litertlm_builder", checkout_builder(packager.litertlm_builder)):
            return main()


def checkout_builder(builder):
    class InlineBuilder(builder.LitertLmFileBuilder):
        def build(self, stream):
            return build_bundle(super(), stream)

    sections = ("PREFILL_DECODE", "EMBEDDER", "VISION_ENCODER", "VISION_ADAPTER", "AUX", "PER_LAYER_EMBEDDER")
    return SimpleNamespace(
        LitertLmFileBuilder=InlineBuilder, Metadata=builder.Metadata, DType=builder.DType,
        TfLiteModelType=SimpleNamespace(**{name: model_type(name) for name in sections}),
    )

"""Use an external embedder for prefill and token IDs for decode."""
from litert_torch.generative.export_hf.core import exportable_module as core
from litert_torch.generative.export_hf.core.external_emb import exportable_module as external

from granite_ext import GraniteExtension


class GraniteTokenExtension(GraniteExtension):
    def get_prefill_decode_exportables(self, model_config, export_config):
        assert export_config.externalize_embedder and not getattr(export_config, "split_cache", False)
        # Generate passes input_ids through Granite's own embed_tokens. The
        # inherited patch checks embedding_multiplier == 1 for both paths.
        print("Granite prefill uses embeddings. Decode uses token IDs.")
        return (external.LiteRTExportableModuleForDecoderOnlyLMPrefillExternalEmbedder,
                core.LiteRTExportableModuleForDecoderOnlyLMGenerate)

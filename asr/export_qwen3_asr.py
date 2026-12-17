"""Qwen3-ASR mixed-precision export for the LiteRT-LM generic audio path."""
import dataclasses
import gc
import json
from pathlib import Path
import sys
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "qwen3_asr17_work"))

from litert_torch.generative.export_hf import export
from litert_torch.generative.export_hf.core import export_lib, litert_lm_builder
from litert_torch.generative.export_hf.core.exportable_module_config import ExportableModuleConfig, ExportTask
from litert_quantizer import quantizer

from convert import pin_system_metadata
from export_bundle import AudioEncoderR3, export_encoder
import encoder_window
from quant_recipes import fp16_recipe
from templates import JINJA_LITERT


class MaskedEncoder(AudioEncoderR3):
    """Keep the static graph but attend to, and prefill, only the clip's own rows."""

    def __init__(self, encoder, filters, frames, min_frames):
        super().__init__(encoder, filters)
        window = encoder_window.window_tokens(self._encoder.config)
        self.register_buffer("blocks", encoder_window.block_diagonal_mask(frames // 100 * 13, window))
        self.register_buffer("minimum", (torch.arange(frames) < min_frames).float().view(1, -1))
        # Stock 0.11.1 uses the correct windows but assumes every chunk is full.
        for layer in self._encoder.layers:
            attn = layer.self_attn
            attn.forward = MethodType(encoder_window._audio_attention_forward, attn)

    def forward(self, audio, segment_mask):
        valid = torch.maximum(segment_mask.float(), self.minimum)
        # The last centered 400-sample FFT reads 40 samples beyond the clip.
        # Reflect there, as torch.stft does. HfLogMel handles a full window.
        end = (valid[:, :-1] - valid[:, 1:]).unsqueeze(-1)
        reflection = torch.flip(audio[:, :-1, -41:-1], dims=[2]) * end
        head = torch.cat((audio[:, :1, :40], audio[:, 1:, :40] + reflection), dim=1)
        pcm = torch.cat((head, audio[:, :, 40:]), dim=2)
        mel = self.logmel(pcm.reshape(1, -1), valid[:, None, :] > 0) * valid[:, None, :]
        # Three stride-two convolutions restart every 100 mel frames. A partial
        # chunk has ceil(length / 8) tokens, giving 13 for a full chunk.
        rows = valid.reshape(1, -1, 100)[:, :, ::8].reshape(1, -1)
        bias = self.blocks + (1.0 - rows[:, None, None, :]) * encoder_window.MASK_VALUE
        features = self.encoder_body(mel, attention_mask=bias)
        return {"features": features, "mask": rows.to(torch.uint8)}


def check_graph(path, signatures, dtype):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path), num_threads=1)
    actual = interpreter.get_signature_list()
    if set(actual) != set(signatures):
        raise ValueError(f"{path.name} has unexpected signatures {list(actual)}")
    tensors = interpreter.get_tensor_details()
    if not any(t["dtype"].__name__ == dtype for t in tensors):
        raise ValueError(f"{path.name} lacks {dtype} tensors")
    if "encode" in actual:
        # Check the windowed DFT convolution, including its stored constant.
        basis = [t for t in tensors if tuple(t["shape"]) == (1, 1, 400, 402)]
        if not basis or any(t["dtype"].__name__ != "float32" for t in basis):
            raise ValueError("expected float32 log-mel Fourier basis")
    return actual


def audio(source, config, artifacts):
    encoder = source.model.get_encoder()
    extractor = source.model.get_processor()._processor.feature_extractor
    frames = int(config.input_sec * 100)
    wrapper = MaskedEncoder(encoder, extractor.mel_filters, frames, extractor.min_length // 160).eval()
    path = Path(config.work_dir) / "encoder.tflite"
    export_encoder(wrapper, int(config.input_sec), str(path),
                   segment_mask=torch.ones(1, frames, dtype=torch.uint8))
    gc.collect()
    output = path.with_name("encoder_fp16.tflite")
    recipe = fp16_recipe()
    # The Fourier basis is a fixed filter bank. Rounding its coefficients
    # introduces energy into quiet bins before the logarithm.
    recipe[0]["regex"] = r"^(?!.*HfLogMel).*"
    recipe[0]["op_config"]["explicit_dequantize"] = True
    quantizer.Quantizer(str(path), recipe).quantize().export_model(str(output))
    signature = check_graph(output, ["encode"], "float16")["encode"]
    if signature != {"inputs": ["audio", "segment_mask"], "outputs": ["features", "mask"]}:
        raise ValueError(f"unexpected audio signature {signature}")
    path.unlink()
    lm = check_graph(Path(artifacts.prefill_decode_model_path), ["prefill_128", "decode"], "int8")
    emb = check_graph(Path(artifacts.embedder_model_path), ["embedder"], "int8")
    record = dict(signatures=dict(lm=list(lm), embedder=list(emb), encode=signature),
                  front_end=dict(frame_samples=160, frames=frames, sample_rate=16000, n_fft=400, log_mel="float32"),
                  precision=dict(lm="dynamic_wi8_afp32", embedder="int8", encoder="fp16"))
    (Path(config.work_dir) / "export.json").write_text(json.dumps(record))
    return dataclasses.replace(artifacts, audio_encoder_model_path=str(output))


def package(source, config, artifacts):
    metadata = litert_lm_builder.build_llm_metadata(source, config, JINJA_LITERT, artifacts)
    metadata.llm_model_type.Clear()
    generic = metadata.llm_model_type.generic_model
    generic.audio_enabled = True
    generic.delimiter_regex = r"(<\|audio_pad\|>)"
    generic.audio_token_regex = r"<\|audio_pad\|>"
    generic.skip_mel_spectrogram_extraction = True
    generic.audio_sample_rate_hz = 16000
    generic.audio_num_channels = 1
    generic.audio_frame_length = generic.audio_hop_length = 160
    generic.audio_input_scale = 1.0
    generic.add_audio_end = False
    override = Path(config.work_dir) / "generic.pb"
    override.write_bytes(metadata.SerializeToString())
    config.litert_lm_llm_metadata_override = str(override)
    return litert_lm_builder.package_model(source, config, artifacts)


def main(model, work, uuid, timestamp):
    pin_system_metadata(uuid, timestamp)
    config = ExportableModuleConfig(
        model=model, output_dir=work, work_dir=work, task=ExportTask.AUTOMATIC_SPEECH_RECOGNITION,
        input_sec=30, cache_length=1024, prefill_lengths=[128], quantization_recipe="dynamic_wi8_afp32",
        externalize_weights=False, tokenizer_path_override=str(Path(model) / "tokenizer.json"),
        experimental_lightweight_conversion=True)
    export.run_export_tasks([export_lib.export_text_prefill_decode_model, export_lib.export_embedder_model,
                             audio, package], config)


if __name__ == "__main__":
    main(*sys.argv[1:])

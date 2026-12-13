"""Convert one static fp32 graph per process via LiteRT Torch (the graphs other than the DiT)."""
import argparse
import json
import resource
import time
import traceback

from environment import CAPTION_LEN, CHECKPOINT, CODEC, HOP, OUT, REF_FRAMES, TEXT_LEN

import numpy as np
import torch

from wrappers import (
    CaptionEncoder, DACVAEDecoder, DACVAEEncoder, DurationPredictor, SpeakerEncoder, TextEncoder,
)

PARTS = (
    "text_encoder", "caption_encoder", "duration_predictor",
    "dacvae_decoder", "dacvae_encoder", "speaker_encoder",
)


def graph(part, frames):
    def floats(*shape):
        return torch.zeros(shape, dtype=torch.float32)

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def mask(*shape):
        return torch.ones(shape, dtype=torch.bool)

    if part.startswith("dacvae"):
        from irodori_tts.codec import DACVAECodec
        codec = DACVAECodec.load(str(CODEC), "cpu", torch.float32).model
        if part == "dacvae_decoder":
            return DACVAEDecoder(codec), dict(latents=floats(1, frames, 32),
                                             valid_frames=torch.tensor([frames], dtype=torch.int32))
        return DACVAEEncoder(codec), dict(waveform=floats(1, 1, HOP * REF_FRAMES),
                                         valid_frames=torch.tensor([REF_FRAMES], dtype=torch.int32))

    from irodori_tts.checkpoint import build_model, load_checkpoint
    model = build_model(load_checkpoint(CHECKPOINT)).eval()
    if part == "text_encoder":
        return TextEncoder(model), dict(ids=ints(1, TEXT_LEN), mask=mask(1, TEXT_LEN))
    if part == "caption_encoder":
        return CaptionEncoder(model), dict(
            voice_ids=ints(1, CAPTION_LEN), voice_mask=mask(1, CAPTION_LEN),
            style_ids=ints(1, CAPTION_LEN), style_mask=mask(1, CAPTION_LEN),
        )
    if part == "speaker_encoder":
        return SpeakerEncoder(model), dict(latents=floats(1, REF_FRAMES, 32),
                                           mask=mask(1, REF_FRAMES))
    if part == "duration_predictor":
        dp = model.duration_predictor
        np.savez(OUT / "graphs" / "duration_layout.npz",
                 bracket_codes=dp.bracket_codes.numpy(),
                 scope_open_ids=dp.scope_open_ids.numpy(), scope_close_ids=dp.scope_close_ids.numpy())
        return DurationPredictor(model), dict(
            text=floats(1, TEXT_LEN, 512), text_mask=mask(1, TEXT_LEN),
            speaker_summary=floats(1, 768), has_speaker=mask(1),
            voice=floats(1, CAPTION_LEN, 512), voice_mask=mask(1, CAPTION_LEN),
            style=floats(1, CAPTION_LEN, 512), style_mask=mask(1, CAPTION_LEN),
            silent=mask(TEXT_LEN), unit=ints(TEXT_LEN),
            scope_source=ints(TEXT_LEN, model.duration_predictor.scope_open_ids.numel()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=PARTS)
    parser.add_argument("--frames", type=int, choices=(250, 750, 1500), default=250)  # decoder bucket
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    folder = OUT / "graphs"
    folder.mkdir(parents=True, exist_ok=True)
    name = args.part + (f"_{args.frames}" if args.part == "dacvae_decoder" else "")
    path = folder / f"{name}.tflite"
    stats = {"part": args.part, "frames": args.frames, "converter_v2": args.v2}
    begun = time.monotonic()
    try:
        module, inputs = graph(args.part, args.frames)
        module.eval().requires_grad_(False)
        stats["load_seconds"] = time.monotonic() - begun
        stats["inputs"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)}
                           for k, v in inputs.items()}
        print(f"{name}: loaded after {stats['load_seconds']:.1f}s", flush=True)
        import litert_torch

        started = time.monotonic()
        with torch.no_grad():
            converted = litert_torch.convert(module, sample_kwargs=inputs, use_v2=args.v2)
            staging = path.with_suffix(".partial.tflite")
            converted.export(str(staging))
            staging.replace(path)
        stats["conversion_seconds"] = time.monotonic() - started
        stats["bytes"] = path.stat().st_size
        stats["status"] = "converted"
    except Exception as exc:
        stats["status"] = "failed"
        stats["error"] = str(exc)
        traceback.print_exc()
        raise
    finally:
        stats["total_seconds"] = time.monotonic() - begun
        stats["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (folder / f"{name}.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

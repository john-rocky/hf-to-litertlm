"""Torch-free Irodori v5 Small PDD inference with the card's one-head-per-step sampler."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

import irodori_tts_litert as base


def pdd_schedule(steps):
    if steps < 2 or 128 % steps:
        raise ValueError("PDD needs multiple velocity heads and a step count dividing 128")
    grid = np.cos(np.arange(129, dtype=np.float64) * np.pi / 256)
    grid[0], grid[-1] = 1, 0
    return grid.astype(np.float32)[::128 // steps]


def sample_pdd(graph, cond, noise, width, steps):
    times = pdd_schedule(steps)
    frames = noise.shape[1]
    mask = (np.arange(width) < frames)[None]
    x = base.pad(noise, width)
    for i, t in enumerate(times[:-1]):
        out = graph(x_t=x, t=np.array([t]), latent_mask=mask, **cond)
        velocity = out.reshape(1, width, steps, 32)[:, :, i]
        x = x + (times[i + 1] - t) * velocity
    return x[:, :frames]


class Runner(base.Runner):
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.tokenizer = base.RequestTokenizer(self.model_dir)
        self.dit_name = "dit_pdd"

    def synthesize(self, text, *, voice_caption=None, style_caption=None, ref_wavs=(), seed=0):
        if ref_wavs and voice_caption:
            raise ValueError("A speaker reference and voice caption are mutually exclusive")
        tokens = self.tokenizer.request(text, voice_caption, style_caption)
        mask = tokens["text_mask"]
        states = self.graph("text_encoder")(ids=tokens["text_ids"], mask=mask)
        captions = self.graph("caption_encoder")(
            **{k: v for k, v in tokens.items() if k.startswith(("voice_", "style_"))}
        )
        speaker = self.speaker(ref_wavs) if ref_wavs else {
            "states": np.zeros((1, base.SPEAKER_WIDTH, 768), np.float32),
            "mask": np.zeros((1, base.SPEAKER_WIDTH), bool),
        }
        context = dict(text=states, text_mask=mask, voice_mask=tokens["voice_mask"],
                       style_mask=tokens["style_mask"], **captions)
        with np.load(self.model_dir / "duration_layout.npz") as layout:
            inputs = base.duration_layout(tokens["text_ids"], mask, layout)
        log_frames = self.graph("duration_predictor")(
            **context, speaker_summary=speaker["states"][:, 0],
            has_speaker=speaker["mask"].any(axis=1), **inputs,
        )
        frames = min(1500, max(13, round(float(np.expm1(log_frames[0])))))
        width = next(b for b in base.BUCKETS if b >= frames)
        cond = dict(**context, speaker=speaker["states"], speaker_mask=speaker["mask"],
                    prefix=np.zeros((1, base.PREFIX_WIDTH, 768), np.float32),
                    prefix_mask=np.zeros((1, base.PREFIX_WIDTH), bool),
                    prefix_positions=np.zeros((1, base.PREFIX_WIDTH), np.int32),
                    target_start=np.zeros(1, np.int32))
        graph = self.graph(self.dit_name, f"frames_{width}")
        output, = graph.runner.get_output_details().values()
        steps = int(output["shape"][-1]) // 32
        latents = sample_pdd(graph, cond, base.initial_noise(seed, frames), width, steps)
        del graph
        kept = base.kept_samples(latents, frames * base.HOP, base.TAIL)
        audio = base.decode(self.graph("dacvae_decoder_250"), latents)[:kept]
        return dict(latents=latents, frames=frames, audio=audio, num_steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice-caption")
    parser.add_argument("--style-caption")
    parser.add_argument("--ref-wav", action="append", default=[])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="out.wav")
    args = parser.parse_args()
    result = Runner(args.model_dir).synthesize(
        args.text, voice_caption=args.voice_caption, style_caption=args.style_caption,
        ref_wavs=args.ref_wav, seed=args.seed,
    )
    sf.write(args.out, result["audio"], base.SAMPLE_RATE, subtype="FLOAT")

"""Record free-running CPU output from the pinned float32 streaming generator."""

import sys
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from generator_check import (
    CLIPS,
    GENERATOR_FRAMES,
    LOGIT_SHAPE,
    OFFSETS,
    SAMPLE,
    PROBES,
    STYLES,
    raw_codes,
    require_shape,
)
from generator_source import Generator
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE
from magenta_rt.mlx import model, system


def record_probes(generator, host, style, codes, greedy, output):
    probes = {}
    forced_state = None
    for name in PROBES:
        n = int(name == "forced_next")
        channels = {MUSICCOCA.key: style, INPUT_SPECTROSTREAM.key: codes[n, :8]}
        scales = {name: 0.0} if name in host.cfg_scales else {}
        if name == "bass":
            channels[ROLE.key] = [0]
        block, _ = system.MagentaRTSystem._build_conditioning(host, channels, cfg_scales=scales)
        # Binned IDs follow the independent upstream channel offsets. Check
        # that each variant actually changes only its intended conditioning.
        expected = [6, 26, 16, 21]
        if name in ("bass", "musiccoca", "audio", "role"):
            index, value = {"bass": (0, 7), "musiccoca": (1, 11), "audio": (2, 6), "role": (3, 11)}[name]
            expected[index] = value
        np.testing.assert_array_equal(np.array(block.values)[0, 0, -4:], expected)
        force = SAMPLE.copy()
        if name == "forced":
            force[0, 0] = OFFSETS[0] + (int(greedy[0]) + 1) % 1024
        state = forced_state if n else generator.initial()
        ids, scores, *following = generator.step(block.values, mx.array(force), *state)
        mx.eval(ids, scores, *following)
        if name == "forced":
            forced_state = following
        probes.update(
            {
                name + "_condition": np.array(block.values),
                name + "_force": force,
                name + "_ids": np.array(ids),
                name + "_scores": np.array(scores),
            }
        )
    np.savez(output / "generator-probes.npz", **probes)


def record(snapshot, directory, output, clips=CLIPS, styles=STYLES):
    generator = Generator()
    generator.load(snapshot / "checkpoints/mrt3_base.safetensors")
    host = SimpleNamespace(
        _model=model.MagentaRTA2A(),
        cfg_scales={"musiccoca": 3.0, "audio": 1.0, "role": 2.0},
        temperature=0.0,
        top_k=1,
    )
    sample = mx.array(SAMPLE)
    for clip in clips:
        codes = raw_codes("source codec", np.load(directory / clip / "codes.npy"), (100, 64))
        (output / clip).mkdir(parents=True, exist_ok=True)
        for i, prompt in enumerate(styles):
            with np.load(directory / f"style-{i}.npz") as data:
                style = raw_codes("source style", data["tokens"], (12,))
            state = generator.initial()
            frames = []
            frame_logits = []
            for n, frame in enumerate(codes[: GENERATOR_FRAMES + 1]):
                block, _ = system.MagentaRTSystem._build_conditioning(
                    host, {MUSICCOCA.key: style, INPUT_SPECTROSTREAM.key: frame[:8]}
                )
                tokens, logits, *state = generator.step(block.values, sample, *state)
                mx.eval(tokens, logits, *state)
                require_shape("source frame", tokens, (1, 1, 12))
                frames.append(np.asarray(tokens)[0, 0] - OFFSETS)
                scores = np.array(logits)
                require_shape("source logits", scores, LOGIT_SHAPE)
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite upstream generator logits")
                frame_logits.append(scores[0, 0])
                if n == 0:
                    print(clip, prompt, "first frame", frames[0].tolist(), flush=True)
            np.savez(
                output / clip / f"generator-{i}.npz",
                tokens=np.stack(frames[:-1]),
                logits=frame_logits[0][None, None],
                rollout_logits=np.stack(frame_logits[:-1]),
                continuation_ids=np.asarray(tokens),
                continuation_logits=scores,
            )
            if clip == clips[0] and i == 0:
                record_probes(generator, host, style, codes, frames[0], output)
            print(clip, prompt, "50 frames and continuation", flush=True)


if __name__ == "__main__":
    record(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[2]))

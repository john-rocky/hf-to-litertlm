"""Compare whole-clip CPU inference with the pinned source fixtures."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrt3_work.host import FRAME_SAMPLES, MusicCoCa, PROMPTS, SpectroStream, codec_audio
from mrt3_work.limits import accepted, style_accepted


class FixtureError(ValueError):
    """The source or converted output does not satisfy the fixture contract."""


def require_shape(label, value, shape):
    if value.shape != shape:
        raise FixtureError(f"{label} shape {value.shape}, expected {shape}")


def max_embedding_error(expected, actual):
    require_shape("Predicted embedding", actual, expected.shape)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise FixtureError("Embedding contains non-finite values")
    return float(np.max(np.abs(actual - expected)))


def snr_channels(expected, actual):
    if expected.ndim != 2 or not len(expected):
        raise FixtureError(f"Invalid reference audio shape {expected.shape}")
    require_shape("Reference audio", expected, (len(expected), 2))
    require_shape("Decoded audio", actual, expected.shape)
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise FixtureError("Audio contains non-finite samples")
    if np.array_equal(actual[:, 0], actual[:, 1]) and not np.array_equal(expected[:, 0], expected[:, 1]):
        raise FixtureError("Decoded audio duplicated one channel of a distinct stereo reference")
    ref = expected.astype(np.float64)
    signal = (ref**2).sum(axis=0)
    noise = ((ref - actual) ** 2).sum(axis=0)
    # Finite sentinels for exact reconstruction and noise over silence, respectively.
    scores = []
    for power, err in zip(signal, noise, strict=True):
        if err == 0:
            score = 999.0
        elif power == 0:
            score = -999.0
        else:
            score = float(10 * np.log10(power / err))
        scores.append(score)
    return scores


def codec_check(fixture, reference, codec, precision):
    source_codes = np.load(reference / "codes.npy")
    source_embeddings = np.load(reference / "dequantized.npy")
    rate, source_audio = wavfile.read(reference / "decoded.wav")
    stereo = codec_audio(fixture)
    frames = len(stereo) // FRAME_SAMPLES
    if rate != 48000 or frames == 0:
        raise FixtureError("Codec fixture must have complete frames and a 48 kHz decoded reference")
    require_shape("Source tokens", source_codes, (frames, 64))
    require_shape("Source embeddings", source_embeddings, (1, frames, 256))
    require_shape("Source audio", source_audio, (frames * FRAME_SAMPLES, 2))

    def run(decode_codes=None):
        tokens, embeddings, audio = [], [], []
        outputs = codec.frames(stereo) if decode_codes is None else codec.frames(stereo, decode_codes)
        for codes, embedding, waveform in outputs:
            require_shape("Frame tokens", codes, (64,))
            require_shape("Frame embedding", embedding, (1, 256))
            require_shape("Decoded frame", waveform, (FRAME_SAMPLES, 2))
            tokens.append(codes)
            embeddings.append(embedding)
            audio.append(waveform)
        if len(tokens) != frames:
            raise FixtureError(f"Frame count {len(tokens)}, expected {frames}")
        return np.stack(tokens), np.stack(embeddings, axis=1), np.concatenate(audio)

    predicted, embeddings, decoded = run(source_codes[:, :12])
    require_shape("Predicted tokens", predicted, source_codes.shape)
    matches = int(np.count_nonzero(predicted == source_codes))
    row = dict(
        matches=matches,
        mismatches=source_codes.size - matches,
        entries=source_codes.size,
        token_agreement=matches / source_codes.size,
        max_embedding_error=max_embedding_error(source_embeddings, embeddings),
        snr_db=snr_channels(source_audio, decoded),
    )
    if precision == "float32":
        _, _, roundtrip = run()
        row["roundtrip_snr_db"] = snr_channels(source_audio, roundtrip)
    row["pass"] = accepted(row, precision)
    return row


def style_check(expected, embedding, tokens):
    for label, actual, shape in (("embedding", embedding, (768,)), ("tokens", tokens, (12,))):
        require_shape("Source style " + label, expected[label], shape)
        require_shape("Predicted style " + label, actual, shape)
    error = max_embedding_error(expected["embedding"], embedding)
    exact = np.array_equal(tokens, expected["tokens"])
    return dict(
        embedding_max_abs=error,
        tokens=tokens.tolist(),
        tokens_identical=exact,
        **{"pass": style_accepted(exact, error)},
    )


def check(graphs, fixtures, reference, precision, outfile):
    names = [record["name"] for record in json.loads((fixtures / "sources.json").read_text())]
    required = {"libri1", "vibeace", "nutcracker", "humpback"}
    if required.difference(names) or len(set(names)) != len(names):
        raise FixtureError(f"Expected all four named codec fixtures once, got {names}")
    for name in names:
        if not (fixtures / (name + ".wav")).is_file():
            raise FixtureError(f"Missing codec fixture {name}.wav")
    codec = SpectroStream(graphs)
    result = {"precision": precision, "clips": {}, "musiccoca": {}}
    for name in names:
        row = codec_check(fixtures / (name + ".wav"), reference / name, codec, precision)
        result["clips"][name] = row
        print(name, row, flush=True)
    style = MusicCoCa(graphs)
    for i, prompt in enumerate([*PROMPTS, "vibeace.wav"]):
        with np.load(reference / f"style-{i}.npz") as expected:
            embedding = (
                style.audio(fixtures / prompt)
                if i == len(PROMPTS)
                else style.text(prompt, use_mapper=(i == 3))
            )
            result["musiccoca"][prompt] = style_check(expected, embedding, style.tokens(embedding))
    outfile.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return all(r["pass"] for group in ("clips", "musiccoca") for r in result[group].values())


if __name__ == "__main__":
    graphs, fixtures, reference, precision, out = sys.argv[1:]
    try:
        passed = check(Path(graphs), Path(fixtures), Path(reference), precision, Path(out))
    except FixtureError as exc:
        Path(out).write_text(json.dumps({"precision": precision, "error": str(exc)}) + "\n")
        passed = False
    sys.exit(0 if passed else 1)

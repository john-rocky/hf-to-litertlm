"""Compare an independent LiteRT rollout, encoder and same-token DAC to the source."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pixai_work.check import inspect
from parler_work.contract import CODEBOOKS, SAMPLE_RATE, SHORT_LENGTH, pairs
from parler_work.speak import Speaker

MEL_LIMIT = 1e-4


def log_mel(wav):
    size, hop = 1024, 256
    padded = np.pad(wav, size // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    power = abs(np.fft.rfft(frames * np.hanning(size + 1)[:-1])) ** 2
    hz = np.fft.rfftfreq(size, 1 / SAMPLE_RATE)
    edges = 700 * np.expm1(np.linspace(0, np.log1p(hz[-1] / 700), 82))
    left = (hz - edges[:-2, None]) / np.diff(edges)[:-1, None]
    right = (edges[2:, None] - hz) / np.diff(edges)[1:, None]
    filters = np.maximum(0, np.minimum(left, right))
    return np.log(np.maximum(power @ filters.T, 1e-6))


def mel_distance(expected, actual):
    # Align at the start. Missing samples beyond EOS have zero amplitude.
    length = max(len(actual), len(expected))
    a, b = [log_mel(np.pad(x, (0, length - len(x)))) for x in (expected, actual)]
    return float(np.abs(a - b).mean())


def score_tokens(actual, ref, *, allow_tie=False):
    expected = ref["codes"]
    if any(x.ndim != 2 or x.shape[0] != CODEBOOKS for x in (actual, expected)):
        raise ValueError("expected nine codebooks")
    na, ne = actual.shape[1], expected.shape[1]
    shared = min(na, ne)
    same = actual[:, :shared] == expected[:, :shared]
    total = CODEBOOKS * max(na, ne)
    agreement = float(same.sum() / total) if total else 0.
    mismatch = None
    # Delayed step order determines the first diverging decision.
    differences = np.argwhere(~same)
    tie = False
    if len(differences):
        original = ref["frame_indices"]
        book, frame = min(differences.tolist(), key=lambda bf: (bf[0] + original[bf[1]], bf[0]))
        t = book + int(ref["frame_indices"][frame])
        mismatch = dict(book=book, frame=frame, delayed_step=t+1,
                        source=int(expected[book, frame]), actual=int(actual[book, frame]),
                        source_margin=float(ref["margins"][t, book]))
        tie = bool(allow_tie and na == ne and len(differences) == 1 and 0 <= mismatch["source_margin"] < 1e-4
                   and ref["winners"][t, book] == mismatch["source"]
                   and ref["runners"][t, book] == mismatch["actual"])
    passed = agreement == 1 or tie
    return dict(agreement=agreement, matching_tokens=int(same.sum()), compared_tokens=total,
                source_frames=ne, actual_frames=na, first_mismatch=mismatch,
                accepted_tie=tie, passed=bool(passed))


def passes_pair(row):
    return (row["tokens_pass"] and 0 <= row["encoder_max_abs"] <= 1e-4
            and 0 <= row["codec_max_abs"] <= 1e-3 and 0 <= row["mel_distance"] < MEL_LIMIT)


def check(folder, model, threads):
    lock = json.loads((folder / (model.split("/")[-1] + ".lock.json")).read_text())
    static = {}
    for name, entry in lock["artifacts"].items():
        path = folder / name
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"{name} hash differs from the build lock")
        if name.endswith(".tflite"):
            static[name] = inspect(path)
    speaker = Speaker(folder, threads=threads)
    rows = []
    for i, (text, voice) in enumerate(pairs(model)):
        with np.load(folder / "check" / f"pair-{i}.npz") as ref:
            desc, mask, prompt = speaker.tokenize(text, voice)
            for actual, name in ((desc, "description"), (mask, "mask"), (prompt, "prompt")):
                if not np.array_equal(actual, ref[name].flatten()):
                    raise ValueError(f"pair {i} {name} tokenizer differs from the source")
            hidden, context = speaker.encode(desc, mask)
            codes = speaker.generate(context, mask, prompt)
            row = score_tokens(codes, ref, allow_tie=speaker.max_length == SHORT_LENGTH)
            wave = speaker.decode(codes)
            same_token = speaker.decode(ref["codes"]) if not np.array_equal(codes, ref["codes"]) else wave
            if same_token.shape != ref["waveform"].shape:
                raise ValueError("DAC output length differs from source")
            row.update(prompt=text, description=voice, source_seconds=ref["waveform"].size / SAMPLE_RATE,
                       litert_seconds=wave.size / SAMPLE_RATE,
                       source_steps=ref["winners"].shape[0],
                       encoder_max_abs=float(np.abs(hidden - ref["encoder"][0]).max()),
                       codec_max_abs=float(np.abs(same_token - ref["waveform"]).max()),
                       mel_distance=mel_distance(ref["waveform"], wave))
            row["tokens_pass"] = row.pop("passed")
            row["passed"] = passes_pair(row)
            rows.append(row)
            print(f"float32 pair {i}: {row}", flush=True)
    passed = all(r["passed"] for r in rows) and all(not r["direct_int8"] and r["gpu_static_pass"]
                                                   for r in static.values())
    result = dict(model=model, revision=lock["source"]["revision"], precision="f32",
                  max_length=speaker.max_length, threads=threads, passed=passed, pairs=rows,
                  graphs=static, mel_limit=MEL_LIMIT)
    (folder / "check" / "f32.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if check(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])) else 1)

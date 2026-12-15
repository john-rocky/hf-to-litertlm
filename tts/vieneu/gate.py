"""Compare free runs, teacher-forced frames and MOSS PCM with the eight CPU references."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from .runner import Runner, frontend


def agreement(pred, ref):
    n = min(len(pred), len(ref))
    equal = pred[:n] == ref[:n]
    denominator = max(len(pred), len(ref))
    return dict(
        frames=len(pred),
        equal_frames=int(equal.all(axis=1).sum()),
        frame_match=float(equal.all(axis=1).sum() / denominator),
        code_match=float(equal.sum() / (denominator * ref.shape[1])),
    )


def waveform(a, b):
    n = min(len(a), len(b))
    return dict(
        samples=len(a),
        overlap=n,
        correlation=float(np.corrcoef(a[:n], b[:n])[0, 1]),
        rmse=float(np.mean((a[:n] - b[:n]) ** 2) ** 0.5),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "reference", "wavs", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    args.wavs.mkdir(parents=True, exist_ok=True)
    report = {}
    for mode in ("fp32", "int8"):
        runner = Runner(args.model, mode)
        report[mode] = []
        for i in range(1 if args.smoke else 8):
            f = np.load(args.reference / f"{i}.npz")
            codes = f["codes"]
            sr, wav = wavfile.read(args.reference / f"{i}.wav")
            phones, rows, cap = frontend(str(f["text"]), runner.tokens, runner.refs, runner.cfg)
            if str(f["phones"]) != phones or int(f["cap"]) != cap or not np.array_equal(f["prompt"], rows):
                raise ValueError(f"frontend differs for sentence {i}")
            generated = runner.generate(rows, cap)
            rendered = runner.decode(generated)
            wavfile.write(args.wavs / f"{mode}_{i}.wav", sr, rendered)
            np.save(args.wavs / f"{mode}_{i}.npy", generated)
            forced = runner.generate(rows, len(codes), force=codes)
            result = dict(
                text=str(f["text"]),
                reference_frames=len(codes),
                free=agreement(generated, codes),
                forced=agreement(forced, codes),
                waveform=waveform(rendered, wav),
            )
            if mode == "fp32":
                result["codec"] = waveform(runner.decode(codes), wav)
            report[mode].append(result)
            print(i, mode, result, flush=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    if not all(
        r["codec"]["correlation"] >= 0.99
        and r["forced"]["code_match"] >= 0.98
        and r["codec"]["samples"] == r["reference_frames"] * runner.cfg["codec"]["samples_per_frame"]
        for r in report["fp32"]
    ):
        raise SystemExit("float32 codec or code agreement failed")


if __name__ == "__main__":
    main()

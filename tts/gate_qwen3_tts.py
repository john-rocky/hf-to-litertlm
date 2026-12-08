"""The TTS route's gate: the LiteRT release against the author's qwen-tts output on the same texts and voice.

    python tts/gate_qwen3_tts.py <release dir> <reference dir> --json tts_gate.json [--voice V] [--language L]

The reference dir is tts/reference_qwen3_tts.py's (ref_<i>.npz, greedy, float32). Each part is checked on the
author's own inputs, so one early difference cannot hide or fake the rest:
  text side   the tokenizer's ids equal; the talker's prefill rows and the text track within 1e-3
  talker + code predictor   teacher forcing on the reference frames: at every frame the graph sees the reference
              history and picks its own first code (greedy, the same suppression and repetition penalty), and the
              code predictor fills the 15 residual codes from the graph's hidden state and the reference first
              code; agreement = the share of frames (first code) and of codes (residual) equal to the reference
  codec       the reference codes through the LiteRT codec against the reference waveform (correlation)
  free run    fp32: the graphs' own greedy generation, the author's generate() as is: frames, frames equal to the
              reference, the first frame that differs (recorded)
  speech      each form speaks each text with the first code sampled as the model does (top-k 50, T 0.9) and
              the residual codes greedy (the runner's --sample; --sample-seeds runs)
              and LiteRT-LM's stop criteria (tts/qwen3_tts_runner.py guards), the form the runtime speaks in, into
              --wav-dir/<form>_<i>_s<seed>.wav for tts/asr_score.py. Greedy decoding is not the speech yardstick:
              the author's own greedy run of Qwen3-TTS-12Hz-0.6B-Base (an enrolled LibriSpeech voice) went silent
              or dropped the second sentence on 3 of 4 texts
Pass line: text side and codec correlation >= 0.99 on every text; the fp32 talker's first-code and residual
agreement >= 0.98 on every text (the conversion is the author's model). The quantized talker's agreement is recorded,
not barred, because it does not tell good speech from bad: on spero-1 (4 sentences) blockwise int4 gave first-code
0.89-0.94 and residual 0.20-0.23 and the author's own transcripts, while dynamic int8 gave 0.94-1.00 and 0.42-0.51
and cut a sentence short. The quantized form's speech is judged by scripts/tts_route.py with tts/asr_score.py on
the free-run audio this script writes (--wav-dir). Exit 0 pass, 1 a check failed, 3 raised.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_tts_runner import Qwen3TTSLiteRT, write_wav  # noqa: E402

BARS = {"fp32": {"cb0": 0.98, "residual": 0.98}, "quantized": {"cb0": None, "residual": None}}
CODEC_BAR = 0.99


def corr(a, b):
    n = min(len(a), len(b))
    if n < 2:
        return None
    return float(np.corrcoef(a[:n], b[:n])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("ref")
    ap.add_argument("--json", required=True)
    ap.add_argument("--voice", help="a voice of the release (qwen3_tts_litert.json voices or speakers)")
    ap.add_argument("--voice-npy", help="an x-vector file instead (the Base gate's enrolled voice)")
    ap.add_argument("--language", default="english")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--wav-dir", help="write the free-run waveforms here (for listening)")
    ap.add_argument("--forms", default="fp32,quantized", help="the talker forms to check")
    ap.add_argument("--sample-seeds", type=int, default=2, help="sampled runs per text and form (seeds 0..N-1)")
    ap.add_argument("--sample-max-frames", type=int, default=512)
    a = ap.parse_args()
    if a.voice_npy:
        a.voice = np.load(a.voice_npy).astype(np.float32)
    ref_dir = Path(a.ref)
    refs = sorted(ref_dir.glob("ref_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    texts = json.loads((ref_dir / "reference.json").read_text())["texts"]
    m = json.loads((Path(a.release) / "qwen3_tts_litert.json").read_text())
    forms = [f for f in ["fp32"] + (["quantized"] if m["talker"].get("quantized") else [])
             if f in a.forms.split(",")]
    res = {"release": a.release, "reference": a.ref, "voice": a.voice_npy or a.voice, "language": a.language,
           "bars": BARS,
           "codec_bar": CODEC_BAR, "forms": {}, "text_side": [], "codec": []}
    ok = True
    wav_dir = Path(a.wav_dir) if a.wav_dir else None
    if wav_dir:
        wav_dir.mkdir(parents=True, exist_ok=True)
    for form in forms:
        t0 = time.time()
        tts = Qwen3TTSLiteRT(a.release, talker=form, threads=a.threads)
        voice = a.voice
        rows = []
        for i, p in enumerate(refs):
            r = np.load(p)
            text = texts[i]["text"]
            rc = r["codes"]
            if form == "fp32":
                ids, prefill, trailing, pad = tts.prefill_rows(text, a.language, voice)
                ts = {"text": text, "ids_equal": bool(np.array_equal(ids, r["input_ids"].reshape(-1))),
                      "prefill_max_abs_diff": float(np.abs(prefill - r["prefill_embeds"]).max())
                      if prefill.shape == r["prefill_embeds"].shape else None,
                      "trailing_max_abs_diff": float(np.abs(trailing - r["trailing_text_hidden"][0]).max())
                      if trailing.shape == r["trailing_text_hidden"][0].shape else None}
                ts["pass"] = bool(ts["ids_equal"] and ts["prefill_max_abs_diff"] is not None
                                  and ts["prefill_max_abs_diff"] <= 1e-3 and ts["trailing_max_abs_diff"] is not None
                                  and ts["trailing_max_abs_diff"] <= 1e-3)
                res["text_side"].append(ts)
                ok &= ts["pass"]
                wav_c = tts.decode(rc)
                c = corr(wav_c, r["wav"])
                res["codec"].append({"text": text, "corr": c, "samples": [len(wav_c), int(len(r["wav"]))]})
                ok &= c is not None and c >= CODEC_BAR
                print(f"[{i}] text side {'ok' if ts['pass'] else 'FAIL'} (ids {ts['ids_equal']}, prefill "
                      f"{ts['prefill_max_abs_diff']}, trailing {ts['trailing_max_abs_diff']}); codec corr {c}",
                      flush=True)
            _, fr = tts.generate(text, a.language, voice, forced=rc)
            cb0 = float(np.mean([x["cb0"] for x in fr["agree"]])) if fr["agree"] else 0.0
            resid = float(np.sum([x["residual_equal"] for x in fr["agree"]]) / (len(fr["agree"]) * (tts.steps - 1)))
            hid = r["hiddens"]
            hdiff = float(np.abs(fr["hiddens"] - hid[: len(fr["hiddens"])]).max()) \
                if fr["hiddens"].shape[1:] == hid.shape[1:] and len(hid) else None
            row = {"text": text, "ref_frames": int(len(rc)), "forced_cb0_agreement": round(cb0, 4),
                   "forced_residual_agreement": round(resid, 4), "forced_hidden_max_abs_diff": hdiff}
            if form == "fp32":
                # the author's generate() as is, greedy: frame equality with the reference (recorded)
                limit = len(rc) if bool(texts[i].get("hit_max_frames")) else len(rc) + 20
                codes, gr = tts.generate(text, a.language, voice, max_frames=limit, guards=False)
                n = min(len(codes), len(rc))
                eq = int(sum(np.array_equal(codes[k], rc[k]) for k in range(n)))
                first = next((k for k in range(n) if not np.array_equal(codes[k], rc[k])), None)
                row.update(free_frames=int(len(codes)), free_frames_equal=eq, free_first_difference=first,
                           free_eos=bool(gr["eos"]), free_seconds=round(gr["seconds"], 1))
            # speech: the first code sampled (top-k 50, T 0.9), residual codes greedy, with LiteRT-LM's stop
            # criteria; tts/asr_score.py scores these against the author's sampled audio
            row["sampled"] = []
            for seed in range(a.sample_seeds):
                codes_s, gs = tts.generate(text, a.language, voice, max_frames=a.sample_max_frames, sample=True,
                                           seed=seed, guards=True)
                row["sampled"].append({"seed": seed, "frames": int(len(codes_s)), "eos": bool(gs["eos"]),
                                       "stopped_by": gs["stopped_by"], "seconds": round(gs["seconds"], 1)})
                if wav_dir:
                    write_wav(wav_dir / f"{form}_{i}_s{seed}.wav", tts.decode(codes_s), m["codec"]["sample_rate"])
            bar = BARS[form]
            row["pass"] = bool((bar["cb0"] is None or cb0 >= bar["cb0"])
                               and (bar["residual"] is None or resid >= bar["residual"]))
            ok &= row["pass"]
            rows.append(row)
            print(f"[{i}] {form}: forced first-code {cb0:.4f}, residual {resid:.4f}, hidden max|d| {hdiff}; "
                  + (f"greedy free run {row['free_frames']} frames vs ref {len(rc)}, {row['free_frames_equal']} "
                     f"equal, first difference {row['free_first_difference']}; " if form == "fp32" else "")
                  + f"sampled frames {[s['frames'] for s in row['sampled']]}", flush=True)
        res["forms"][form] = {"talker": tts.talker_file, "texts": rows, "seconds": round(time.time() - t0, 1),
                              "pass": all(x["pass"] for x in rows)}
    res["pass"] = bool(ok)
    Path(a.json).write_text(json.dumps(res, indent=2))
    print(f"TTS_GATE {'PASS' if ok else 'FAIL'}")
    if not ok:
        print("FAIL gate: tts_gate.json names the text and the part that missed its bar", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(3)

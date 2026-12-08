"""The TTS route's reference: the author's qwen-tts 0.1.1 speaks each gate text greedily, CPU, float32.

    uv run --frozen --project tts python tts/reference_qwen3_tts.py <checkpoint dir> <out dir> --texts <json>
        [--voice-npy <file> | --speaker <name>] [--language english] [--max-frames 200]

The checkpoint is the one tts/export_qwen3_tts.py exports (for an adapter repo, scripts/tts_route.py's merged
folder), so the graphs and the reference read the same weights. Greedy on both levels (do_sample False,
subtalker_dosample False) with generate()'s own repetition penalty 1.05, suppressed control tokens and
min_new_tokens 2: the LiteRT host loop must then give the same codes frame by frame.

Writes <out>/ref_<i>.npz per text (input_ids, prefill_embeds = the talker input generate() built,
trailing_text_hidden, tts_pad_embed, codes [T,16], hiddens [T,H], wav at 24 kHz, seconds) and <out>/reference.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--texts", required=True, help="a JSON list of strings")
    ap.add_argument("--voice-npy", help="an x-vector (.npy) to speak with")
    ap.add_argument("--speaker", help="a named speaker (CustomVoice checkpoints)")
    ap.add_argument("--enroll-parquet", help="enrol the x-vector from this LibriSpeech parquet's first clip")
    ap.add_argument("--voice-out", help="where the enrolled x-vector goes (.npy)")
    ap.add_argument("--language", default="english")
    ap.add_argument("--max-frames", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sample-seeds", type=int, default=0,
                    help="also speak each text with generate()'s own sampling (do_sample, top-k 50, T 0.9, both "
                         "levels) for seeds 0..N-1 -> <out>/sample_wavs/ref_<i>_s<seed>.wav")
    ap.add_argument("--sample-max-frames", type=int, default=512)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    texts = json.loads(Path(a.texts).read_text())
    t0 = time.time()
    wrap = Qwen3TTSModel.from_pretrained(a.ckpt, device_map="cpu", dtype=torch.float32)
    model = wrap.model
    load_s = time.time() - t0
    vc, speakers = None, None
    if a.enroll_parquet:
        import io

        import librosa
        import pyarrow.parquet as pq
        import soundfile as sf
        audio = pq.read_table(a.enroll_parquet, columns=["audio"]).column("audio")[0].as_py()
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        wav = librosa.resample(wav, orig_sr=sr, target_sr=24000) if sr != 24000 else wav
        emb = model.extract_speaker_embedding(audio=wav.astype(np.float32), sr=24000)
        Path(a.voice_out).parent.mkdir(parents=True, exist_ok=True)
        np.save(a.voice_out, emb.detach().numpy().astype(np.float32).reshape(-1))
        a.voice_npy = a.voice_out
        print(f"enrolled the x-vector from the first clip of {a.enroll_parquet} -> {a.voice_out}")
    if a.voice_npy:
        vec = torch.tensor(np.load(a.voice_npy).astype(np.float32).reshape(-1))
        vc = wrap._prompt_items_to_voice_clone_prompt(
            [VoiceClonePromptItem(ref_code=None, ref_spk_embedding=vec, x_vector_only_mode=True, icl_mode=False)])
    elif a.speaker:
        speakers = [a.speaker]

    captured = {}
    orig = model.talker.generate

    def hook(*args, **kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"].detach().numpy()
        captured["trailing_text_hidden"] = kwargs["trailing_text_hidden"].detach().numpy()
        captured["tts_pad_embed"] = kwargs["tts_pad_embed"].detach().numpy()
        return orig(*args, **kwargs)

    model.talker.generate = hook
    rows = []
    for i, text in enumerate(texts):
        captured.clear()
        ids = wrap._tokenize_texts([wrap._build_assistant_text(text)])
        t1 = time.time()
        with torch.no_grad():
            codes_list, hiddens_list = model.generate(
                input_ids=ids, voice_clone_prompt=vc, speakers=speakers, languages=[a.language.lower()],
                non_streaming_mode=False, do_sample=False, top_k=1, temperature=1.0, subtalker_dosample=False,
                subtalker_top_k=1, subtalker_temperature=1.0, max_new_tokens=a.max_frames)
            codes = codes_list[0].numpy()
            wavs, sr = model.speech_tokenizer.decode({"audio_codes": [torch.tensor(codes)]})
        gen_s = time.time() - t1
        wav = np.asarray(wavs[0], np.float32)
        np.savez(out / f"ref_{i}.npz", input_ids=ids[0].numpy(), prefill_embeds=captured["inputs_embeds"],
                 trailing_text_hidden=captured["trailing_text_hidden"], tts_pad_embed=captured["tts_pad_embed"],
                 codes=codes, hiddens=hiddens_list[0].numpy(), wav=wav, sample_rate=sr, seconds=gen_s)
        hit_cap = len(codes) >= a.max_frames - 1  # runs that never stopped returned 199 frames for 200
        rows.append({"text": text, "frames": int(len(codes)), "seconds": round(gen_s, 1), "hit_max_frames": hit_cap})
        print(f"ref {i}: {len(codes)} frames{' (max)' if hit_cap else ''} in {gen_s:.1f} s: {text!r}", flush=True)
    if a.sample_seeds:
        import soundfile as sf
        sd = out / "sample_wavs"
        sd.mkdir(exist_ok=True)
        for i, text in enumerate(texts):
            ids = wrap._tokenize_texts([wrap._build_assistant_text(text)])
            for seed in range(a.sample_seeds):
                torch.manual_seed(seed)
                t1 = time.time()
                with torch.no_grad():
                    codes_list, _ = model.generate(
                        input_ids=ids, voice_clone_prompt=vc, speakers=speakers, languages=[a.language.lower()],
                        non_streaming_mode=False, do_sample=True, top_k=50, top_p=1.0, temperature=0.9,
                        subtalker_dosample=True, subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9,
                        max_new_tokens=a.sample_max_frames)
                    wavs, sr = model.speech_tokenizer.decode({"audio_codes": [codes_list[0]]})
                sf.write(str(sd / f"ref_{i}_s{seed}.wav"), np.asarray(wavs[0], np.float32), sr)
                print(f"sample ref {i} seed {seed}: {len(codes_list[0])} frames in {time.time() - t1:.1f} s",
                      flush=True)
    import qwen_tts
    import transformers
    rec = {"ckpt": a.ckpt, "language": a.language, "voice_npy": a.voice_npy, "speaker": a.speaker,
           "max_frames": a.max_frames, "load_seconds": round(load_s, 1), "texts": rows,
           "sample_seeds": a.sample_seeds, "sample_max_frames": a.sample_max_frames,
           "qwen_tts": getattr(qwen_tts, "__version__", None) or "0.1.1", "transformers": transformers.__version__,
           "torch": torch.__version__}
    (out / "reference.json").write_text(json.dumps(rec, indent=2))
    print("REFERENCE_DONE")


if __name__ == "__main__":
    main()

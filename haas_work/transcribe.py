"""Offline Haas TDT. Supply mono 16 kHz PCM16 WAV or a float32 .npy waveform."""
import argparse
import json
from pathlib import Path
import re
import unicodedata
import wave

import numpy as np
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.options import CpuOptions, HardwareAccelerator, Options

# SentencePiece punctuation rules from litert-community/Haas-ja-v1.0 tdt_text.py.
class Text:
    def __init__(self, model_file):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=model_file)
        self.blank = self.sp.get_piece_size()
        pats = [re.compile(r'^\[.*\]$'), re.compile(r'^<.*>$'), re.compile(r'^##'), re.compile(r'^▁'), re.compile(r'^\s*$')]
        vocab = [self.sp.id_to_piece(i) for i in range(self.blank)]
        punct = {c for tok in vocab for c in tok if unicodedata.category(c).startswith('P') and not any(p.match(tok) for p in pats)}
        self.punct_re = re.compile(r'(\s)(' + '|'.join(re.escape(p) for p in sorted(punct)) + ')') if punct else None

    def __call__(self, ids):
        """One window's ids -> its text (not stripped)."""
        t = self.sp.decode_pieces([self.sp.id_to_piece(int(i)) for i in ids if 0 <= int(i) < self.blank])
        return self.punct_re.sub(r'\2', t) if self.punct_re else t

    def windows(self, wins):
        """The window texts joined with "" and stripped (the utterance's text)."""
        return "".join(self(w) for w in wins).strip()


class Runner:
    def __init__(self, file, threads=4, options=None):
        self.cm = CompiledModel.from_file(
            str(file),
            options=options
            or Options(
                hardware_accelerators=HardwareAccelerator.CPU,
                cpu_options=CpuOptions(num_threads=threads),
            ),
        )
        self.fi = file
        self.buf = {}
        for key, d in self.cm.get_signature_list().items():
            a = {k: self.cm.create_input_buffer_by_name(key, k) for k in d["inputs"]}
            b = {k: self.cm.create_output_buffer_by_name(key, k) for k in d["outputs"]}
            self.buf[key] = (
                a,
                b,
                {k: tuple(v.get_tensor_details()["shape"]) for k, v in b.items()},
            )

    def __call__(self, key="serving_default", **inputs):
        a, b, shape = self.buf[key]
        assert inputs.keys() == a.keys(), (inputs.keys(), a.keys())
        for name, val in inputs.items():
            a[name].write(val)
        self.cm.run_by_name(key, a, b)
        return {
            name: v.read(int(np.prod(shape[name])), np.float32).reshape(shape[name])
            for name, v in b.items()
        }


def decode(dec, enc, mode):
    state = {
        f"kda{i}_{name}": np.zeros(sh, "f")
        for i in [0, 1]
        for name, sh in [("rec", (1, 5, 64, 64)), ("conv", (1, 960, 4))]
    }

    def predict(k):
        style = {} if mode is None else {"mode": mode}
        res = dec("predict", token=np.array([[k]], "i"), **style, **state)
        for name in state:
            state[name] = res[name + "_out"]
        return res["dec_out"]

    g = predict(3072)
    t = repeats = 0
    tokens = []
    while t < len(enc):
        z = dec("joint", enc_frame=enc[t : t + 1], dec_out=g)["logits"][0]
        label = int(z[:3073].argmax())
        duration = int(z[3073:].argmax())
        if not np.isfinite(z).all():
            raise ValueError("nonfinite joint logits")
        if label != 3072:
            tokens.append(label)
            g = predict(label)
            repeats += 1
        if label == 3072 or repeats == 10:
            duration = max(duration, 1)
        if duration:
            repeats = 0
        t += duration
    return tokens


def windows(audio):
    for start in range(0, len(audio), 480000):
        segment = audio[start:start + 480000]
        if len(segment) >= 320:
            yield 10 if len(segment) <= 160000 else 30, segment


def read_audio(path):
    if path.suffix == ".npy":
        audio = np.load(path, allow_pickle=False)
    else:
        with wave.open(str(path)) as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
                raise ValueError("expected mono 16 kHz PCM16")
            audio = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
    if audio.ndim != 1 or audio.dtype != np.float32 or not np.isfinite(audio).all():
        raise ValueError("expected a finite mono float32 waveform")
    return audio


def enroll(folder, audio):
    if len(audio) < 80000:
        raise ValueError("enrollment requires 5 seconds")
    return Runner(folder / "speaker5_f32.tflite")(audio=audio[None, :80000])["voiceprint"]


class Pipeline:
    def __init__(self, folder, settings, variant, seconds):
        self.mel = Runner(folder / f"mel{seconds}_f32.tflite")
        self.encoder = Runner(folder / f"encoder{seconds}_{variant}.tflite")
        self.decoder = Runner(folder / f"decoder_{variant}.tflite", threads=1)
        self.samples = 16000 * seconds
        self.speaker = settings["speaker"]
        self.modes = {"default": None}
        if "intended" in settings["modes"]:
            self.modes = {"verbatim": np.zeros((1, 640), "f"),
                          "intended": np.fromfile(folder / "intended.f32", "<f4").reshape(1, 640)}

    def encode(self, audio, voice=None, enabled=False):
        if not 320 <= len(audio) <= self.samples:
            raise ValueError("audio outside the selected window")
        padded = np.zeros((1, self.samples), "f")
        padded[0, :len(audio)] = audio
        features = self.mel(audio=padded, n_valid=np.array([len(audio)], "i"))
        frames = int(features.pop("frame_mask").sum())
        if self.speaker:
            features.update(speaker_embedding=np.zeros((1, 192), "f") if voice is None else voice,
                            speaker_weight=np.array([enabled], "f"))
        elif voice is not None or enabled:
            raise ValueError("no speaker condition")
        encoded = self.encoder(**features)
        if frames != (len(audio) // 160 + 7) // 8 or not all(np.isfinite(t).all() for t in encoded.values()):
            raise ValueError("invalid encoder result")
        return encoded, frames

    def ids(self, encoded, frames, mode):
        return decode(self.decoder, encoded["enc"][0, :frames], self.modes[mode])


def main(folder):
    settings = json.loads((folder / "runner.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--mode", choices=settings["modes"], default=settings["modes"][0])
    if settings["speaker"]:
        parser.add_argument("--enroll", type=Path)
    args = parser.parse_args()
    voice = enroll(folder, read_audio(args.enroll)) if getattr(args, "enroll", None) else None
    text = Text(str(folder / "tokenizer.model"))
    ids, current = [], None
    for seconds, segment in windows(read_audio(args.audio)):
        if seconds != current:
            pipeline = Pipeline(folder, settings, settings["variant"], seconds)
            current = seconds
        enc, frames = pipeline.encode(segment, voice, voice is not None)
        ids.append(pipeline.ids(enc, frames, args.mode))
    print(text.windows(ids))


if __name__ == "__main__":
    main(Path(__file__).resolve().parent)

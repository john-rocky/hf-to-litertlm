"""Qwen3-TTS (12 Hz) on LiteRT: the host loop over a release folder that tts/export_qwen3_tts.py wrote.

    python tts/qwen3_tts_runner.py <release dir> "Hello there." --voice <name> [--out out.wav] [--sample] [--fp32]

Qwen3-TTS speaks in 12.5 Hz frames of 16 codec tokens: the talker (a Qwen3 decoder) predicts the first codebook,
the code predictor fills the other 15 from the talker's last hidden state, and the codec decoder turns the frames
into 24 kHz PCM. LiteRT-LM's omni runtime runs this loop for 0.6B .litertlm bundles only (talker width 1024 fixed),
so this file drives the graphs of any size from Python with ai-edge-litert. It reproduces the author's
qwen-tts generate() in its streaming x-vector / named-speaker mode (no reference-audio prompt): the same prefill
rows, the same suppressed tokens, repetition penalty 1.05 and min_new_tokens 2 (tts/gate_qwen3_tts.py compares it
with the author's code token by token).

Voices: an x-vector checkpoint (tts_model_type base) speaks with a [hidden] vector from voices/<name>.npy (listed
in qwen3_tts_litert.json); a named-speaker checkpoint (custom_voice) with a name from its config's spk_id.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

NEG = -1e9
# LiteRT-LM v0.20.1 omni/text2speech/qwen3_tts/qwen3_tts_stop_criteria.h
GUARD_REPEAT_WHILE_TEXT = 4  # kMaxRepeatedFramesWhileText
GUARD_REPEAT_AFTER_TEXT = 8  # kMaxRepeatedFrames
GUARD_FRAMES_PER_TOKEN = 8  # kMaxFramesPerTextToken
GUARD_EXTRA_FRAMES = 40  # kExtraFrames


def _silu(x):
    return x / (1.0 + np.exp(-x))


class Qwen3TTSLiteRT:
    def __init__(self, release, talker="quantized", threads=4, codec_fp16=False):
        from ai_edge_litert.interpreter import Interpreter
        import tokenizers

        self.dir = Path(release)
        m = json.loads((self.dir / "qwen3_tts_litert.json").read_text())
        self.m = m
        tf = m["talker"]["quantized"] if talker == "quantized" and m["talker"]["quantized"] else m["talker"]["fp32"]
        self.talker_file = tf
        self.H = m["talker"]["hidden"]
        self.V = m["talker"]["codec_vocab"]
        self.cache = m["talker"]["cache"]
        self.P = m["talker"]["prefill"]
        self.steps = m["mtp"]["steps"]
        self.mv = m["mtp"]["vocab"]
        ids = m["codec_ids"]
        self.EOS, self.PAD, self.BOS = ids["codec_eos_token_id"], ids["codec_pad_id"], ids["codec_bos_id"]
        self.THINK, self.NOTHINK = ids["codec_think_id"], ids["codec_nothink_id"]
        self.THINK_BOS, self.THINK_EOS = ids["codec_think_bos_id"], ids["codec_think_eos_id"]
        t = m["tokens"]
        self.TTS_BOS, self.TTS_EOS, self.TTS_PAD = t["tts_bos_token_id"], t["tts_eos_token_id"], t["tts_pad_token_id"]
        tab = m["tables"]
        self.codec_emb = np.load(self.dir / tab["codec_embedding"]).astype(np.float32)
        self.text_emb = np.load(self.dir / tab["text_embedding"], mmap_mode="r")
        tp = np.load(self.dir / tab["text_projection"])
        self.tp = {k: tp[k].astype(np.float32) for k in ("w1", "b1", "w2", "b2")}
        self.mtp_emb = np.load(self.dir / tab["mtp_embeddings"]).astype(np.float32)  # [S-1, V, H]
        self.tok = tokenizers.Tokenizer.from_file(str(self.dir / m["tokenizer"]))

        it = Interpreter(model_path=str(self.dir / tf), num_threads=threads)
        sigs = it.get_signature_list()
        pre = [s for s in sigs if s.startswith("prefill")]
        self.pre = it.get_signature_runner(sorted(pre, key=lambda s: int(s.split("_")[-1]))[0])
        self.dec = it.get_signature_runner("decode")
        din = self.dec.get_input_details()
        self.kv_names = [n for n in din if n.startswith("kv_cache")]
        self.kv_shapes = {n: din[n]["shape"] for n in self.kv_names}
        self.has_mask = "mask" in din
        self.pre_len = int(self.pre.get_input_details()["embeddings"]["shape"][1])
        self.mtp = Interpreter(model_path=str(self.dir / m["mtp"]["file"]), num_threads=threads).get_signature_runner()

        c = m["codec"]
        self.a_win, self.b_win = (c["a_frames"], c["a_context"]), (c["b_frames"], c["b_context"])
        self.spf, self.ch, self.nq = c["samples_per_frame"], c["hidden"], c["num_quantizers"]
        flags = 4 if codec_fp16 else None  # 4 = XNNPACK FORCE_FP16 (the convnet half only)
        from ai_edge_litert.compiled_model import CompiledModel
        from ai_edge_litert.options import CpuOptions, Options

        def cm(path, fl):
            return CompiledModel.from_file(str(self.dir / path),
                                           options=Options(cpu_options=CpuOptions(num_threads=threads,
                                                                                  xnnpack_flags=fl)))
        self.cA, self.cB = cm(c["part_a"], None), cm(c["part_b"], flags)

    # ------------------------------------------------------------ text side
    def text_project(self, rows):
        h = rows @ self.tp["w1"].T + self.tp["b1"]
        return (_silu(h) @ self.tp["w2"].T + self.tp["b2"]).astype(np.float32)

    def embed_text(self, ids):
        return self.text_project(np.asarray(self.text_emb[np.asarray(ids)], np.float32))

    def input_ids(self, text):
        return np.array(self.tok.encode(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n",
                                        add_special_tokens=False).ids, np.int64)

    def speaker_row(self, voice):
        """[H] row of the codec prefill, or None (no speaker row)."""
        if voice is None:
            return None, None
        if isinstance(voice, np.ndarray):
            return voice.astype(np.float32).reshape(-1), None
        voices = self.m.get("voices") or {}
        if voice in voices:
            return np.load(self.dir / voices[voice]).astype(np.float32).reshape(-1), None
        spk = {k.lower(): v for k, v in (self.m.get("speakers") or {}).items()}
        if voice.lower() in spk:
            return self.codec_emb[spk[voice.lower()]], voice.lower()
        raise KeyError(f"unknown voice {voice!r}: voices {sorted(voices)}, speakers {sorted(spk)}")

    def prefill_rows(self, text, language="english", voice=None):
        """qwen-tts generate()'s talker input for one text (streaming mode): prefill [1,P,H], trailing [L,H], pad."""
        ids = self.input_ids(text)
        spk_row, spk_name = self.speaker_row(voice)
        lang = language.lower()
        langs = self.m.get("languages") or {}
        if lang == "auto":
            lang_id = None
        elif lang in langs:
            lang_id = langs[lang]
        else:
            raise KeyError(f"language {language!r} not in {sorted(langs)}")
        dialect = (self.m.get("dialects") or {}).get(spk_name) if spk_name else None
        if lang in ("chinese", "auto") and dialect:
            lang_id = langs[dialect]
        tts_bos, tts_eos, tts_pad = self.embed_text([self.TTS_BOS, self.TTS_EOS, self.TTS_PAD])
        head = ([self.NOTHINK, self.THINK_BOS, self.THINK_EOS] if lang_id is None
                else [self.THINK, self.THINK_BOS, lang_id, self.THINK_EOS])
        rows = [self.codec_emb[head]]
        if spk_row is not None:
            rows.append(spk_row[None])
        rows.append(self.codec_emb[[self.PAD, self.BOS]])
        codec_in = np.concatenate(rows, 0)
        role = self.embed_text(ids[:3])
        body = np.concatenate([np.repeat(tts_pad[None], len(codec_in) - 2, 0), tts_bos[None]], 0) + codec_in[:-1]
        first = self.embed_text(ids[3:4]) + codec_in[-1:]
        prefill = np.concatenate([role, body, first], 0)[None].astype(np.float32)
        trailing = np.concatenate([self.embed_text(ids[4:-5]), tts_eos[None]], 0).astype(np.float32)
        return ids, prefill, trailing, tts_pad.astype(np.float32)

    # ------------------------------------------------------------ graphs
    def _mask(self, rows, pos0, n):
        m = np.full((1, 1, rows, self.cache), NEG, np.float32)
        for i in range(rows):
            m[0, 0, i, : min(pos0 + i, pos0 + n - 1) + 1] = 0.0
        return m

    def talker_prefill(self, kv, embeds):
        n = embeds.shape[1]
        if n > self.pre_len:
            raise ValueError(f"prefill of {n} rows > the graph's {self.pre_len}")
        buf = np.zeros((1, self.pre_len, self.H), np.float32)
        buf[:, :n] = embeds
        feed = dict(embeddings=buf, input_pos=np.arange(self.pre_len, dtype=np.int32), **kv)
        if self.has_mask:
            feed["mask"] = self._mask(self.pre_len, 0, n)
        out = self.pre(**feed)
        return {k: out[k] for k in self.kv_names if k in out} or {k: v for k, v in out.items() if k.startswith("kv")}

    def talker_decode(self, kv, embed, pos):
        feed = dict(embeddings=embed.reshape(1, 1, self.H).astype(np.float32),
                    input_pos=np.array([pos], np.int32), **kv)
        if self.has_mask:
            mk = np.full((1, 1, 1, self.cache), NEG, np.float32)
            mk[..., : pos + 1] = 0.0
            feed["mask"] = mk
        out = self.dec(**feed)
        logits = out.pop("logits")[0, 0]
        return logits[: self.V], logits[self.V: self.V + self.H], {k: out[k] for k in self.kv_names}

    def mtp_frame(self, hidden, cb0, noise=None):
        noise = np.zeros((self.steps - 1, self.mv), np.float32) if noise is None else noise
        o = self.mtp(args_0=hidden.reshape(1, 1, self.H).astype(np.float32),
                     args_1=self.codec_emb[cb0].reshape(1, 1, self.H).astype(np.float32), args_2=noise)
        return [int(x) for x in o["output_0"]]

    # ------------------------------------------------------------ generation
    def generate(self, text, language="english", voice=None, max_frames=512, sample=False, seed=0,
                 temperature=0.9, top_k=50, forced=None, guards=True, sample_residual=False):
        """Codes [T,16] (and per-frame records). forced = reference codes [T,16]: teacher forcing, each frame's
        talker input comes from the reference, and the record says where this graph's own pick differs.

        sample = the first code by top-k / temperature sampling (the model's default 50 / 0.9); the 15 residual
        codes stay greedy unless sample_residual (then Gumbel-max over the whole vocabulary, no top-k: the folded
        code predictor runs its 15 steps in one call).

        guards = LiteRT-LM's Qwen3TtsStopCriteria (omni/text2speech/qwen3_tts, v0.20.1): while text is still fed,
        a first code generated 4 times in a row is masked out of the next frame (the talker can lock into a silence
        token and never speak the rest); after the text, 8 equal first codes in a row end the utterance; at most
        8 frames per text token + 40. guards=False is the author's generate() as is."""
        rng = np.random.default_rng(seed)
        ids, prefill, trailing, tts_pad = self.prefill_rows(text, language, voice)
        kv = {n: np.zeros(self.kv_shapes[n], np.float32) for n in self.kv_names}
        t0 = time.time()
        kv = self.talker_prefill(kv, prefill)
        pos = prefill.shape[1] - 1
        logits, hidden, kv = self.talker_decode(kv, prefill[0, -1], pos)
        suppress = np.zeros(self.V, np.float32)
        suppress[self.V - 1024:] = NEG  # qwen-tts suppresses the last 1024 ids (control tokens) except EOS
        suppress[self.EOS] = 0.0
        frames, hist, hiddens, agree = [], [], [], []
        limit = len(forced) if forced is not None else max_frames
        text_tokens = len(trailing)
        guard = guards and forced is None
        if guard:
            limit = min(limit, GUARD_FRAMES_PER_TOKEN * text_tokens + GUARD_EXTRA_FRAMES)
        last_cb0, repeated, stopped_by = -1, 0, None
        while len(frames) < limit:
            lg = logits + suppress
            if len(frames) < 2:
                lg[self.EOS] = NEG  # min_new_tokens 2
            if guard and len(frames) < text_tokens and repeated >= GUARD_REPEAT_WHILE_TEXT:
                lg[last_cb0] = NEG
            for gid in set(hist):
                lg[gid] = lg[gid] / 1.05 if lg[gid] > 0 else lg[gid] * 1.05
            if sample:
                top = np.argpartition(lg, -top_k)[-top_k:]
                p = np.exp((lg[top] - lg[top].max()) / temperature)
                cb0 = int(rng.choice(top, p=p / p.sum()))
            else:
                cb0 = int(lg.argmax())
            noise = None
            if sample and sample_residual:
                # Gumbel-max over the whole vocabulary: softmax(logits / T) without the author's top-k 50 (the
                # 15 steps run inside one graph, so the host cannot cut the tail between them)
                noise = (temperature * -np.log(-np.log(rng.uniform(1e-9, 1.0, (self.steps - 1, self.mv))))
                         ).astype(np.float32)
            if forced is not None:
                ref = [int(x) for x in forced[len(frames)]]
                sub = self.mtp_frame(hidden, ref[0])
                agree.append({"cb0": cb0 == ref[0], "residual_equal": int(sum(a == b for a, b in zip(sub, ref[1:])))})
                cb0, sub = ref[0], ref[1:]
            else:
                if cb0 == self.EOS:
                    break
                sub = self.mtp_frame(hidden, cb0, noise)
            hist.append(cb0)
            hiddens.append(hidden.copy())
            frames.append([cb0] + sub)
            repeated = repeated + 1 if cb0 == last_cb0 else 1
            last_cb0 = cb0
            if guard and len(frames) - 1 >= text_tokens and repeated >= GUARD_REPEAT_AFTER_TEXT:
                stopped_by = "repeat"
                break
            emb = self.codec_emb[cb0] + self.mtp_emb[np.arange(self.steps - 1), sub].sum(0)
            step = len(frames) - 1
            emb = emb + (trailing[step] if step < len(trailing) else tts_pad)
            pos += 1
            if pos >= self.cache:
                break
            logits, hidden, kv = self.talker_decode(kv, emb, pos)
        rec = {"input_ids": ids, "prefill": prefill, "trailing": trailing, "hiddens": np.array(hiddens),
               "seconds": time.time() - t0, "agree": agree, "stopped_by": stopped_by,
               "eos": forced is None and stopped_by is None and len(frames) < limit and pos < self.cache}
        return np.array(frames, np.int32).reshape(-1, self.steps), rec

    def decode(self, codes):
        """[T,16] codes -> 24 kHz float32 PCM. The codec's transformer half runs in windows with long left context
        (its 72-frame sliding window over 8 layers), the convnet half in short windows (it is frame-local)."""
        T = len(codes)
        if T == 0:
            return np.zeros(0, np.float32)
        (ta, ca), (tb, cb) = self.a_win, self.b_win
        hid, i = np.zeros((self.ch, T), np.float32), 0
        while i < T:
            ctx = min(ca, i)
            j = min(i + ta - ctx, T)
            buf = np.zeros((1, self.nq, ta), np.int32)
            buf[0, :, : j - i + ctx] = codes[i - ctx: j].T
            ia, oa = self.cA.create_input_buffers(0), self.cA.create_output_buffers(0)
            ia[0].write(buf.reshape(-1))
            self.cA.run_by_index(0, ia, oa)
            h = np.array(oa[0].read(self.ch * ta, np.float32)).reshape(self.ch, ta)
            hid[:, i:j] = h[:, ctx: ctx + j - i]
            i = j
        out, i = [], 0
        while i < T:
            ctx = min(cb, i)
            j = min(i + tb - ctx, T)
            buf = np.zeros((1, self.ch, tb), np.float32)
            buf[0, :, : j - i + ctx] = hid[:, i - ctx: j]
            ib, ob = self.cB.create_input_buffers(0), self.cB.create_output_buffers(0)
            ib[0].write(buf.reshape(-1))
            self.cB.run_by_index(0, ib, ob)
            wav = np.array(ob[0].read(tb * self.spf, np.float32))
            out.append(wav[ctx * self.spf: (j - i + ctx) * self.spf])
            i = j
        return np.concatenate(out)


def write_wav(path, wav, sample_rate):
    """16-bit PCM WAV with the standard library (no soundfile in the converter's environment)."""
    import wave
    pcm = (np.clip(np.asarray(wav, np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(sample_rate))
        f.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("text")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--language", default="english")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--sample", action="store_true",
                    help="the first code by top-k 50 / T 0.9 sampling (the model's own default), the residual codes "
                         "greedy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fp32", action="store_true", help="the float32 talker instead of the quantized one")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=512)
    a = ap.parse_args()
    tts = Qwen3TTSLiteRT(a.release, talker="fp32" if a.fp32 else "quantized", threads=a.threads)
    voice = a.voice or next(iter(tts.m.get("voices") or {}), None)
    codes, rec = tts.generate(a.text, a.language, voice, max_frames=a.max_frames, sample=a.sample, seed=a.seed)
    t0 = time.time()
    wav = tts.decode(codes)
    write_wav(a.out, wav, tts.m["codec"]["sample_rate"])
    dur = len(wav) / tts.m["codec"]["sample_rate"]
    print(f"{len(codes)} frames, {dur:.2f} s of audio; talker+predictor {rec['seconds']:.2f} s, codec "
          f"{time.time() - t0:.2f} s -> {a.out}")


if __name__ == "__main__":
    main()

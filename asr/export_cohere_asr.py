#!/usr/bin/env python3
"""A cohere_asr checkpoint (Cohere Transcribe 03-2026 and its finetunes) -> one .tflite that LiteRT-LM's Whisper
runtime runs.

    uv run python asr/export_cohere_asr.py <snapshot_dir> <work_dir> [--input-sec 30] [--decode-tokens 192]
        [--recipe int8|fp32] [--clip-npy CLIP] [--language en]

The same file form as asr/export_cohere_asr_v2.py (its docstring has the runtime contract): the Whisper type of
LiteRT-LM v0.19.0 with the stateless decoder, encode -> (cross-attention K/V [2L, H, T, Dh], key mask [1, 1, 1, T]),
decode (K/V, key mask, tokens [1, N] i32, causal mask [1, 1, N, N]) -> logits [1, N, V], and the metadata naming
the NeMo front end, the decoder prompt and the stop token.

transformers 5.14.1 (this environment) reads cohere_asr itself, the original NeMo-style config.json and tensor names
included, so the checkpoint is loaded with CohereAsrForConditionalGeneration and the graphs below use its modules'
weights. The arithmetic is written out here, not called through the modules, for one reason: the encoder masks the
padding of a short window with a finite key bias (-1e9) instead of the encoder's -inf on whole rows, which would
turn the padded rows into NaN. On the clip's own frames it is the same computation:

  encoder  ParakeetEncoder (FastConformer): 8x depthwise-striding subsampling (ReLU), per block a half-step
           feed-forward, relative-position self-attention (Transformer-XL: content bias u, position bias v, the
           relative shift), the convolution module (GLU, depthwise, BatchNorm, SiLU), a second half-step feed-forward
           and LayerNorm; then the decoder's projection to its width
  decoder  token embedding + the stored position table, LayerNorm, per layer pre-LN self-attention, cross-attention,
           ReLU feed-forward; final LayerNorm and an output projection with bias

The decoder prompt is CohereAsrProcessor.get_decoder_prompt_ids(language) of transformers 5.14.1:
'▁ <|startofcontext|> <|startoftranscript|> <|emo:undefined|> <|lang|> <|lang|> <|pnc|> <|noitn|> <|notimestamp|>
<|nodiarize|>'. The checks compare the graphs with the transformers model itself (its encoder and its logits on the
check clip, then greedy tokens of the PyTorch arithmetic, the float32 and the int8 .tflite).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_cohere_asr_v2 import (FRONT_END, LOG_ZERO_GUARD, MEL_FRAMES_PER_SECOND, NEG,  # noqa: E402
                                  causal_mask, clip_frames, features, greedy, load_clip)


def layer_norm(x, m):
    return F.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps)


class Encoder(nn.Module):
    """[1, M, F] log-mel -> (cross-attention K/V [2L, H, T, Dh], key mask [1, 1, 1, T])."""

    def __init__(self, model, n_frames):
        super().__init__()
        enc = model.model.encoder
        self.enc = enc
        ec = enc.config
        self.heads = ec.num_attention_heads
        self.hd = getattr(ec, "head_dim", None) or ec.hidden_size // self.heads
        self.scale = self.hd ** -0.5
        self.input_scale = enc.input_scale
        sub = enc.subsampling
        self.k, self.stride = sub.kernel_size, sub.stride
        self.convs = [m for m in sub.layers if isinstance(m, nn.Conv2d)]
        t = n_frames
        for c in self.convs:
            if c.stride != (1, 1):
                t = (t + 2 * c.padding[0] - c.kernel_size[0]) // c.stride[0] + 1
        self.t_enc = t
        with torch.no_grad():
            pos = enc.encode_positions(torch.zeros(1, t, ec.hidden_size))  # [1, 2T - 1, D]
        self.register_buffer("pos", pos, persistent=False)
        self.bn = []
        for blk in enc.layers:
            bn = blk.conv.norm
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            self.bn.append((scale.detach(), (bn.bias - bn.running_mean * scale).detach()))
        for i, (s, b) in enumerate(self.bn):
            self.register_buffer(f"bn_scale_{i}", s, persistent=False)
            self.register_buffer(f"bn_shift_{i}", b, persistent=False)
        dec = model.model.decoder
        self.proj = dec.proj
        self.cross = [layer.encoder_attn for layer in dec.layers]
        self.dec_heads = dec.config.num_attention_heads
        self.dec_hd = dec.config.head_dim
        self._mods = nn.ModuleList([enc, dec.proj] + self.cross)  # registers the weights for export

    @staticmethod
    def _rel_shift(s):
        b, h, q, p = s.shape
        s = F.pad(s, (1, 0)).view(b, h, -1, q)
        return s[:, :, 1:].view(b, h, q, p)

    def hidden(self, mel):
        """The encoder's last_hidden_state [1, T, D] and the key mask [1, 1, 1, T]."""
        x = mel.transpose(1, 2)  # [1, F, M]
        cur = clip_frames(x)  # [1]: the clip's frames (the runtime pads with zeros)
        h = x.unsqueeze(1)
        for layer in self.enc.subsampling.layers:
            h = layer(h)
            if isinstance(layer, nn.Conv2d):
                if layer.stride != (1, 1):
                    cur = torch.floor((cur + 2 * layer.padding[0] - layer.kernel_size[0]) / layer.stride[0]) + 1
                tmask = (torch.arange(h.shape[2], dtype=torch.float32)[None, :] < cur[:, None]).float()
                h = h * tmask[:, None, :, None]
        h = h.transpose(1, 2).reshape(1, h.shape[2], -1)
        h = self.enc.subsampling.linear(h) * self.input_scale
        t = h.shape[1]
        valid = (torch.arange(t, dtype=torch.float32)[None, :] < cur[:, None]).float()  # [1, T]
        key_bias = ((1.0 - valid) * NEG)[:, None, None, :]
        for i, blk in enumerate(self.enc.layers):
            r = h
            h = r + 0.5 * blk.feed_forward1(layer_norm(h, blk.norm_feed_forward1))
            a = blk.self_attn
            y = layer_norm(h, blk.norm_self_att)
            q = a.q_proj(y).view(1, t, self.heads, self.hd).transpose(1, 2)
            k = a.k_proj(y).view(1, t, self.heads, self.hd).transpose(1, 2)
            v = a.v_proj(y).view(1, t, self.heads, self.hd).transpose(1, 2)
            qu = q + a.bias_u.view(1, self.heads, 1, self.hd)
            qv = q + a.bias_v.view(1, self.heads, 1, self.hd)
            rk = a.relative_k_proj(self.pos).view(1, -1, self.heads, self.hd)
            bd = self._rel_shift(qv @ rk.permute(0, 2, 3, 1))[..., :t] * self.scale
            s = torch.matmul(qu, k.transpose(2, 3)) * self.scale + bd + key_bias
            o = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(1, t, -1)
            h = h + a.o_proj(o)
            c = blk.conv
            y = layer_norm(h, blk.norm_conv).transpose(1, 2)
            y = F.glu(c.pointwise_conv1(y), dim=1) * valid[:, None, :]
            y = c.depthwise_conv(y)
            y = c.activation(y * getattr(self, f"bn_scale_{i}")[None, :, None]
                             + getattr(self, f"bn_shift_{i}")[None, :, None])
            h = h + c.pointwise_conv2(y).transpose(1, 2)
            h = h + 0.5 * blk.feed_forward2(layer_norm(h, blk.norm_feed_forward2))
            h = layer_norm(h, blk.norm_out)
        return h, key_bias

    def forward(self, mel):
        h, key_bias = self.hidden(mel)
        t = h.shape[1]
        e = self.proj(h)
        kv = []
        for ca in self.cross:
            k = ca.k_proj(e).view(1, t, self.dec_heads, self.dec_hd).transpose(1, 2)[0]
            v = ca.v_proj(e).view(1, t, self.dec_heads, self.dec_hd).transpose(1, 2)[0]
            kv += [k, v]
        return torch.stack(kv, dim=0), key_bias


class Decoder(nn.Module):
    """(cross K/V, key mask, tokens [1, N] i32, causal mask [1, 1, N, N]) -> logits [1, N, V]."""

    def __init__(self, model, n_tokens):
        super().__init__()
        self.dec = model.model.decoder
        self.proj_out = model.proj_out
        c = self.dec.config
        self.heads, self.kv_heads, self.hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        if n_tokens > self.dec.pos_emb.num_embeddings:
            raise ValueError(f"{n_tokens} token slots > the position table's {self.dec.pos_emb.num_embeddings}")
        self.n_tokens = n_tokens
        self._mods = nn.ModuleList([self.dec, self.proj_out])

    def forward(self, cross_kv, key_bias, tokens, causal):
        n = tokens.shape[1]
        d = self.dec
        h = d.embed_tokens(tokens.long()) + d.pos_emb.weight[:n][None]
        h = layer_norm(h, d.embedding_layernorm)
        rep = self.heads // self.kv_heads
        for i, layer in enumerate(d.layers):
            sa = layer.self_attn
            y = layer_norm(h, layer.input_layernorm)
            q = sa.q_proj(y).view(1, n, self.heads, self.hd).transpose(1, 2)
            k = sa.k_proj(y).view(1, n, self.kv_heads, self.hd).transpose(1, 2)
            v = sa.v_proj(y).view(1, n, self.kv_heads, self.hd).transpose(1, 2)
            if rep > 1:
                k = k[:, :, None].expand(1, self.kv_heads, rep, n, self.hd).reshape(1, self.heads, n, self.hd)
                v = v[:, :, None].expand(1, self.kv_heads, rep, n, self.hd).reshape(1, self.heads, n, self.hd)
            s = torch.matmul(q, k.transpose(2, 3)) * (self.hd ** -0.5) + causal
            a = torch.matmul(torch.softmax(s, dim=-1), v).transpose(1, 2).reshape(1, n, -1)
            h = h + sa.o_proj(a)
            ca = layer.encoder_attn
            y = layer_norm(h, layer.post_attention_layernorm)
            q = ca.q_proj(y).view(1, n, self.heads, self.hd).transpose(1, 2)
            s = torch.matmul(q, cross_kv[2 * i][None].transpose(2, 3)) * (self.hd ** -0.5) + key_bias
            a = torch.matmul(torch.softmax(s, dim=-1), cross_kv[2 * i + 1][None]).transpose(1, 2).reshape(1, n, -1)
            h = h + ca.o_proj(a)
            h = h + layer.mlp(layer_norm(h, layer.final_layernorm))
        return self.proj_out(layer_norm(h, d.norm))


def prompt_ids(snapshot, language):
    """CohereAsrProcessor.get_decoder_prompt_ids(language) of transformers 5.14.1, from tokenizer.json. A language
    outside config.json's supported_languages (when the checkpoint lists them) is refused: the tokenizer can hold a
    language token the checkpoint was not trained to follow (the Arabic checkpoint lists en and ar, its tokenizer
    also has <|fr|>)."""
    supported = json.load(open(os.path.join(snapshot, "config.json"))).get("supported_languages")
    if supported and language not in supported:
        raise ValueError(f"--language {language!r} is not in config.json's supported_languages {supported}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(snapshot, "tokenizer.json"))
    names = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>", f"<|{language}|>",
             f"<|{language}|>", "<|pnc|>", "<|noitn|>", "<|notimestamp|>", "<|nodiarize|>"]
    ids = [tok.token_to_id(n) for n in names]
    if any(i is None for i in ids):
        raise ValueError(f"tokenizer.json lacks a prompt token: {dict(zip(names, ids))}")
    return names, ids


def front_end_config(snapshot, cfg):
    """The feature extractor's settings: preprocessor_config.json / processor_config.json, else the NeMo config's
    'preprocessor' block (window_size / window_stride in seconds)."""
    out = {}
    for name in ("preprocessor_config.json", "processor_config.json"):
        p = os.path.join(snapshot, name)
        if os.path.exists(p):
            d = json.load(open(p))
            d = d.get("feature_extractor", d)
            out.update({k: d[k] for k in FRONT_END if k in d})
    pre = cfg.get("preprocessor") or {}
    sr = pre.get("sample_rate", 16000)
    nemo = {"feature_size": pre.get("features"), "sampling_rate": pre.get("sample_rate"), "n_fft": pre.get("n_fft"),
            "win_length": round(pre["window_size"] * sr) if "window_size" in pre else None,
            "hop_length": round(pre["window_stride"] * sr) if "window_stride" in pre else None}
    for k, v in nemo.items():
        if v is not None:
            out.setdefault(k, v)
    if pre and pre.get("normalize") not in (None, "per_feature"):
        out["normalize"] = pre.get("normalize")
    if pre and pre.get("log") is False:
        out["log"] = False
    return out


def check_config(model, cfg, fe):
    why = []
    ec = model.model.encoder.config
    dc = model.model.decoder.config
    if getattr(ec, "num_mel_bins", None) != FRONT_END["feature_size"]:
        why.append(f"encoder num_mel_bins {getattr(ec, 'num_mel_bins', None)}, the runtime's front end here makes 128")
    if dc.hidden_act != "relu":
        why.append(f"decoder hidden_act {dc.hidden_act!r}, this export reads 'relu' through the module")
    if dc.num_key_value_heads != dc.num_attention_heads:
        why.append("decoder attention is grouped-query (the cross-attention K/V here are full-head)")
    for k, v in fe.items():
        if k in FRONT_END and abs(float(v) - FRONT_END[k]) > 1e-6:
            why.append(f"feature extractor {k}={v!r}, the front end here is {FRONT_END[k]}")
        if k in ("normalize", "log"):
            why.append(f"feature extractor {k}={v!r}, the front end here is per_feature log-mel")
    enc = (cfg.get("encoder") or {})
    if enc and enc.get("self_attention_model", "rel_pos") != "rel_pos":
        why.append(f"encoder self_attention_model {enc.get('self_attention_model')!r} (this export: rel_pos)")
    if enc and enc.get("xscaling"):
        why.append("encoder xscaling true (the transformers config reads scale_input False)")
    return why


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("snapshot")
    ap.add_argument("work_dir")
    ap.add_argument("--input-sec", type=float, default=30.0)
    ap.add_argument("--decode-tokens", type=int, default=192)
    ap.add_argument("--recipe", choices=("int8", "fp32"), default="int8")
    ap.add_argument("--language", default="en")
    ap.add_argument("--clip-npy")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.work_dir, exist_ok=True)
    rec = {"snapshot": a.snapshot, "input_sec": a.input_sec, "decode_tokens": a.decode_tokens, "recipe": a.recipe,
           "language": a.language, "checks": {}}
    t0 = time.time()

    def finish(code):
        rec["total_s"] = round(time.time() - t0, 1)
        json.dump(rec, open(os.path.join(a.work_dir, "export.json"), "w"), indent=1)
        return code

    from transformers import CohereAsrForConditionalGeneration
    cfg = json.load(open(os.path.join(a.snapshot, "config.json")))
    model, info = CohereAsrForConditionalGeneration.from_pretrained(a.snapshot, dtype=torch.float32,
                                                                    output_loading_info=True)
    model = model.eval()
    rec["loading_info"] = {k: sorted(v)[:20] for k, v in info.items() if v}
    fe = front_end_config(a.snapshot, cfg)
    why = check_config(model, cfg, fe)
    if info.get("missing_keys"):
        why.append(f"weights missing when transformers loaded the checkpoint: {sorted(info['missing_keys'])[:5]}")
    try:
        names, prompt = prompt_ids(a.snapshot, a.language)
    except ValueError as e:
        why.append(str(e))
    if why:
        rec["unsupported"] = why
        print("UNSUPPORTED: " + "; ".join(why), file=sys.stderr)
        return finish(2)
    dc = model.model.decoder.config
    # the id generate() stops on: generation_config.json's, else the model config's
    gp = os.path.join(a.snapshot, "generation_config.json")
    eos = json.load(open(gp)).get("eos_token_id") if os.path.exists(gp) else None
    eos = model.config.eos_token_id if eos is None else eos
    if isinstance(eos, list):
        if len(eos) != 1:
            rec["unsupported"] = [f"several end-of-text ids {eos}: the runtime's decode_stop_token_id is one id"]
            print("UNSUPPORTED: " + rec["unsupported"][0], file=sys.stderr)
            return finish(2)
        eos = eos[0]
    n_frames = round(a.input_sec * MEL_FRAMES_PER_SECOND)
    N = a.decode_tokens
    rec["front_end"] = fe
    rec["prompt"] = {"tokens": names, "ids": prompt}

    enc_m = Encoder(model, n_frames).eval()
    dec_m = Decoder(model, N).eval()
    T = enc_m.t_enc
    rec["shapes"] = {"mel": [1, FRONT_END["feature_size"], n_frames],
                     "cross_kv": [2 * dc.num_hidden_layers, dc.num_attention_heads, T, dc.head_dim],
                     "key_mask": [1, 1, 1, T], "tokens": [1, N], "causal_mask": [1, 1, N, N],
                     "logits": [1, N, dc.vocab_size]}
    ok = True
    if a.clip_npy:
        cid, x, sr, ref_text = load_clip(a.clip_npy)
        feats = features(x, n_frames)
        rec["check_clip"] = {"id": cid, "seconds": round(len(x) / sr, 3), "reference": ref_text}
    else:
        feats = torch.randn(1, FRONT_END["feature_size"], n_frames, generator=torch.Generator().manual_seed(0))
    cm = causal_mask(N)
    with torch.no_grad():
        # against the transformers model on the same features: the encoder (with the feature mask) and the logits
        valid = int(clip_frames(feats.transpose(1, 2)).item())  # as the graph counts: up to the last non-zero frame
        hf_feats = feats[:, :, :valid].transpose(1, 2)
        hf_mask = torch.ones(1, valid, dtype=torch.long)
        hf_enc = model.model.encoder(hf_feats, attention_mask=hf_mask).last_hidden_state
        h, kb = enc_m.hidden(feats)
        t_ref = hf_enc.shape[1]
        enc_d = float((h[0, :t_ref] - hf_enc[0]).abs().max())
        kv, kb = enc_m(feats)

        def step_torch(ids):
            with torch.no_grad():
                return dec_m(kv, kb, torch.from_numpy(ids), torch.from_numpy(cm)).numpy()
        tok_p = greedy(step_torch, prompt, N, eos)
        seq = torch.tensor([prompt + tok_p], dtype=torch.long)
        hf_logits = model(input_features=hf_feats, attention_mask=hf_mask, decoder_input_ids=seq).logits
        n = seq.shape[1]
        mine = Decoder(model, n).eval()(kv, kb, seq.int(), torch.from_numpy(causal_mask(n)))
        lg_d = float((mine[0] - hf_logits[0]).abs().max())
        arg_eq = bool((mine[0].argmax(-1) == hf_logits[0].argmax(-1)).all())
    rec["checks"].update({"transformers_encoder_maxabs": enc_d, "transformers_logits_maxabs": lg_d,
                          "transformers_argmax_equal": arg_eq, "torch_tokens": tok_p})
    print(f"vs transformers: encoder max |d| {enc_d:.2e}, logits max |d| {lg_d:.2e}, argmax "
          f"{'equal' if arg_eq else 'DIFFER'}; {len(tok_p)} tokens on the check clip", flush=True)
    ok = ok and arg_eq

    import litert_torch
    from litert_torch.generative.export_hf.core.export_lib import quantize_model
    conv = litert_torch.signature("encode", enc_m, (feats,))
    conv = conv.signature("decode", dec_m, (kv, kb, torch.zeros(1, N, dtype=torch.int32), torch.from_numpy(cm)))
    t1 = time.time()
    edge = conv.convert()
    fp32_path = os.path.join(a.work_dir, "asr_model_fp32.tflite")
    edge.export(fp32_path)
    rec["convert_s"] = round(time.time() - t1, 1)
    out_path = fp32_path
    if a.recipe == "int8":
        t2 = time.time()
        q = quantize_model(fp32_path, "dynamic_wi8_afp32")
        out_path = os.path.join(a.work_dir, "asr_model_int8.tflite")
        os.replace(q, out_path)
        rec["quantize_s"] = round(time.time() - t2, 1)
    rec["tflite"] = {"fp32": fp32_path, "out": out_path, "bytes": os.path.getsize(out_path)}
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)", flush=True)

    from ai_edge_litert.interpreter import Interpreter
    for tag, path in (("fp32", fp32_path), (a.recipe, out_path)):
        it = Interpreter(model_path=path, num_threads=a.threads)
        sigs = {k: {"in": {n: d["shape"].tolist() for n, d in it.get_signature_runner(k).get_input_details().items()},
                    "out": {n: d["shape"].tolist() for n, d in it.get_signature_runner(k).get_output_details().items()}}
                for k in it.get_signature_list()}
        rec.setdefault("signatures", {})[tag] = sigs
        er, dr = it.get_signature_runner("encode"), it.get_signature_runner("decode")
        e = er(args_0=feats.numpy())
        kv_t, kb_t = e["output_0"], e["output_1"]
        kv_d = float(np.abs(kv_t - kv.numpy()).max())
        kb_eq = bool(np.array_equal(kb_t, kb.numpy()))

        def step_tfl(ids, _dr=dr, _kv=kv_t, _kb=kb_t):
            return _dr(args_0=_kv, args_1=_kb, args_2=ids, args_3=cm)["output_0"]
        tok_t = greedy(step_tfl, prompt, N, eos)
        rec["checks"][f"{tag}_cross_kv_maxabs"] = kv_d
        rec["checks"][f"{tag}_key_mask_equal"] = kb_eq
        rec["checks"][f"{tag}_tokens"] = tok_t
        rec["checks"][f"{tag}_tokens_equal_torch"] = tok_t == tok_p
        print(f"{tag}: cross K/V max |d| {kv_d:.2e}, key mask {'equal' if kb_eq else 'DIFFERS'}, greedy tokens "
              f"{'equal' if tok_t == tok_p else 'DIFFER'} ({len(tok_t)} vs {len(tok_p)})", flush=True)
        if tag == "fp32":
            ok = ok and kb_eq and tok_t == tok_p and kv_d < 1e-2
        if set(sigs) != {"encode", "decode"}:
            ok = False
    if a.clip_npy and not tok_p:
        ok = False

    meta = {"asr_model_type": {"whisper": {}},
            "sample_rate_hz": FRONT_END["sampling_rate"],
            "input_milliseconds": round(a.input_sec * 1000),
            "log_mel_spectrogram_config": {"n_fft": FRONT_END["n_fft"], "n_mels": FRONT_END["feature_size"],
                                           "n_frames": n_frames, "hop_length": FRONT_END["hop_length"],
                                           "preemphasis": FRONT_END["preemphasis"], "mel_floor": LOG_ZERO_GUARD,
                                           "slaney_mel": True, "power_spectrum": True,
                                           "norm_type": "NORM_TYPE_NONE"},
            "decode_start_token_ids": prompt,
            "decode_stop_token_id": eos,
            "vocab_size": dc.vocab_size}
    json.dump(meta, open(os.path.join(a.work_dir, "speech2text_metadata.json"), "w"), indent=1)
    rec["speech2text_metadata"] = meta
    rec["ok"] = bool(ok)
    print(f"export {'OK' if ok else 'CHECK FAILED'} in {round(time.time() - t0, 1)} s", flush=True)
    return finish(0 if ok else 1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 — exit 3 = the export raised
        import traceback
        traceback.print_exc()
        sys.exit(3)

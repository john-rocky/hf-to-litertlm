#!/usr/bin/env python3
"""Render Irodori-TTS v5 Small (RF) or v5 Small MF (MeanFlow) with NumPy and LiteRT.

A model folder with dit_meanflow.tflite runs the MeanFlow path (4 steps, one DiT call
per step, no Voice caption). A folder with dit_velocity.tflite runs the RF path (40
steps with classifier-free guidance).
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import time
import unicodedata

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import soundfile as sf
from ai_edge_litert.interpreter import Interpreter
from tokenizers import Tokenizer

SAMPLE_RATE = 48000
HOP = 1920
TEXT_LEN = 256
CAPTION_LEN = 128
REF_FRAMES = 750
SPEAKER_WIDTH = 189
PREFIX_WIDTH = 375
BUCKETS = (250, 750, 1500)
CONDITIONS = ("text", "speaker", "voice", "style")
GUIDANCE = dict(scale_text=3.0, scale_speaker=5.0, scale_voice=3.0, scale_style=5.0,
                scale_tag=5.0, min_t=0.5, max_t=1.0, min_t_voice=0.7,
                min_t_style=0.7, min_t_tag=0.7)
TAIL = dict(trim_tail=True, tail_window_size=20,
            tail_std_threshold=0.05, tail_mean_threshold=0.1)


# Transcript normalization follows the checkpoint's upstream request path.
SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": " ",
    r"\[n\]": "",
    "[n]": "",
    "　": " ",
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

REGEX_REPLACE_MAP = {
    re.compile(r"[▼♀♂《》≪≫①②③④⑤⑥]"): "",
    # Keep word boundaries and punctuation in English instead of joining words.
    re.compile(r"[\u02d7\u2010-\u2012\u2043\u2212]"): "-",
    re.compile(r"[\u2015\u2e3a\u2e3b]"): "—",
    re.compile(r"[\u23af\u23e4\u2500\u2501]"): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

# A complete [description] or <tag>, as written in the text.
ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")

def strip_annotation_tags(text: str) -> str:
    """Remove annotation syntax/descriptions, retaining the enclosed spoken text."""
    return ANNOTATION_TAG_PATTERN.sub("", text)


def tag_dropout_text(text: str) -> str | None:
    """Return the training tag-drop variant only when spoken text remains."""
    stripped = strip_annotation_tags(text)
    return stripped if stripped != text and stripped.strip() else None


def strip_outer_brackets(text: str) -> str:
    pairs = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}

    while True:
        if len(text) < 2:
            break

        start_char = text[0]
        end_char = text[-1]

        if start_char in pairs and pairs[start_char] == end_char:
            depth = 0
            is_enclosing_all = True

            for i, char in enumerate(text):
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

                if depth == 0 and i < len(text) - 1:
                    is_enclosing_all = False
                    break

            if is_enclosing_all and depth == 0:
                text = text[1:-1]
                continue

        break

    return text


def normalize_text(text: str, *, preserve_tags: bool = False) -> str:
    """Normalize reading text, optionally preserving complete annotation tags verbatim.

    Protect tags before whole-text normalization so bracket stripping keeps its
    original scope instead of stripping brackets around each text fragment.
    Tag names and descriptions are not interpreted or restricted here.
    """
    tags: list[str] = []
    if preserve_tags:
        marker = "\ue000"
        while marker in text:
            marker = chr(ord(marker) + 1)

        def protect(match: re.Match) -> str:
            tags.append(match.group())
            return f"{marker}{len(tags) - 1}{marker}"

        text = ANNOTATION_TAG_PATTERN.sub(protect, text)

    for old, new in SIMPLE_REPLACE_MAP.items():
        text = text.replace(old, new)

    for pattern, replacement in REGEX_REPLACE_MAP.items():
        text = pattern.sub(replacement, text)

    text = strip_outer_brackets(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("...", "…")
    text = text.replace("..", "…")

    for index, tag in enumerate(tags):
        text = text.replace(f"{marker}{index}{marker}", tag)

    return text


class RequestTokenizer:
    def __init__(self, model_dir):
        path = Path(model_dir) / "tokenizer"
        self.backend = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.backend.no_truncation()
        self.backend.no_padding()
        config = json.loads((path / "tokenizer_config.json").read_text())
        self.pad_id = config["pad_token_id"]
        self.bos_id = config["bos_token_id"] if config["add_bos"] else None
        for symbol, expected in config["special_token_ids"].items():
            if self.backend.token_to_id(symbol) != expected:
                raise ValueError(f"Tokenizer has an unexpected ID for {symbol}")

    def encode(self, text, label, limit, valid=True):
        ids = self.backend.encode(text, add_special_tokens=False).ids
        if self.bos_id is not None:
            ids.insert(0, self.bos_id)
        if not 1 <= len(ids) <= limit:
            raise ValueError(f"{label}: {len(ids)} tokens outside [1,{limit}]; truncation is disabled")
        return np.array([ids], dtype=np.int32), np.full((1, len(ids)), valid, dtype=bool)

    def request(self, text, voice_caption=None, style_caption=None, *, padded=True):
        text = normalize_text(text, preserve_tags=True).strip()
        if not text:
            raise ValueError("text became empty after normalization")
        stripped = tag_dropout_text(text)
        untagged = (np.empty((1, 0), dtype=np.int32), np.empty((1, 0), dtype=bool))
        if stripped is not None:
            untagged = self.encode(stripped, "untagged text", TEXT_LEN)
        voice_caption, style_caption = voice_caption or "", style_caption or ""
        rows = {
            "text": self.encode(text, "text", TEXT_LEN),
            "untagged": untagged,
            "voice": self.encode("Voice: " + voice_caption, "voice", CAPTION_LEN,
                                 bool(voice_caption.strip())),
            "style": self.encode("Style: " + style_caption, "style", CAPTION_LEN,
                                 bool(style_caption.strip())),
        }
        result = {}
        for name, (ids, mask) in rows.items():
            width = TEXT_LEN if name in ("text", "untagged") else CAPTION_LEN
            result[name + "_ids"] = pad(ids, width, self.pad_id) if padded else ids
            result[name + "_mask"] = pad(mask, width) if padded else mask
        return result


class Graph:
    def __init__(self, model_path, signature=None):
        interpreter = Interpreter(model_path=str(model_path), num_threads=8)
        self.runner = interpreter.get_signature_runner(signature)

    def __call__(self, **inputs):
        outputs = self.runner(
            **{key: np.ascontiguousarray(value) for key, value in inputs.items()}
        )
        return next(iter(outputs.values())) if len(outputs) == 1 else outputs


# These NumPy routines reproduce the reference implementation's fixed-width conditioning and sampler.
def pad(array, width, value=0, axis=1):
    if array.shape[axis] > width:
        raise ValueError(f"Cannot pad shape {array.shape} on axis {axis} to width {width}")
    padding = [(0, 0)] * array.ndim
    padding[axis] = (0, width - array.shape[axis])
    return np.pad(array, padding, constant_values=value)


def duration_layout(ids, mask, tables):
    """Produce fixed-width bracket units and scope sources from a right-padded B=1 row."""
    n = int(mask.sum())
    if n == 0 or not (mask[0, :n].all() and not mask[0, n:].any()):
        raise ValueError("Expected a nonempty right-padded transcript")
    ids = ids[0, :n]
    codes = tables["bracket_codes"][np.clip(ids, 0, len(tables["bracket_codes"]) - 1)]
    pos = np.arange(n, dtype=np.int32)
    brackets = codes != 0
    opens = (codes & 1) != 0
    close_first = (codes & 2) != 0
    inside_after = (codes & 4) != 0
    self_closed = (codes & 8) != 0
    last_bracket = np.maximum.accumulate(np.where(brackets, pos, -1))
    state_after = inside_after[np.maximum(last_bracket, 0)] & (last_bracket >= 0)
    inside_before = np.r_[False, state_after[:-1]]
    first_at_or_after = np.minimum.accumulate(np.where(brackets, pos, n)[::-1])[::-1]
    next_bracket = np.r_[first_at_or_after[1:], n]
    next_closes = close_first[np.minimum(next_bracket, n - 1)] & (next_bracket < n)
    closed_at_open = opens & np.where(inside_after, next_closes, self_closed)
    last_open = np.maximum.accumulate(np.where(opens, pos, -1))
    member = (inside_before | opens) & closed_at_open[np.maximum(last_open, 0)] & (last_open >= 0)
    units = np.where(member, np.cumsum(member & opens) - 1, -1).astype(np.int32)
    silent = member.copy()
    scope = np.full((n, len(tables["scope_open_ids"])), -1, dtype=np.int32)
    for col, (opening, closing) in enumerate(zip(
        tables["scope_open_ids"], tables["scope_close_ids"], strict=True
    )):
        stack = []
        for i, token in enumerate(ids):
            if token == opening:
                stack.append(i)
                silent[i] = True
            elif token == closing:
                if stack:
                    stack.pop()
                silent[i] = True
            elif stack:
                scope[i, col] = stack[-1]
    return dict(silent=pad(silent, TEXT_LEN, True, axis=0),
                unit=pad(units, TEXT_LEN, -1, axis=0),
                scope_source=pad(scope, TEXT_LEN, -1, axis=0))


def branch_conditions(cond, branch, untagged):
    if branch == "full":
        return cond
    if branch == "tag":
        return {**cond, "text": untagged[0], "text_mask": untagged[1]}
    return {**cond, branch: np.zeros_like(cond[branch]),
            branch + "_mask": np.zeros_like(cond[branch + "_mask"])}


def linear_schedule(steps):
    # Match torch.linspace's fp32 increment and its end-relative calculation in the second half.
    i = np.arange(steps + 1, dtype=np.float64)
    increment = np.float32(1 / steps).item()
    u = np.where(i < (steps + 1) // 2,
                 i * increment, 1 - (steps - i) * increment).astype(np.float32)
    return (np.float32(1) - u) * np.float32(0.999)


def guided_euler(graph, cond, untagged, initial_noise, schedule, guidance, frames, width):
    """Use branch order and per-step coefficients from the upstream independent sampler."""
    x = pad(initial_noise, width)
    latent_mask = (np.arange(width) < frames)[None]
    minima = dict(text=guidance["min_t"], speaker=guidance["min_t"],
                  voice=guidance["min_t_voice"], style=guidance["min_t_style"])
    scales = {
        name: guidance["scale_" + name]
        for name in CONDITIONS if cond[name + "_mask"].any() and guidance["scale_" + name] > 0
    }
    branches = {name: branch_conditions(cond, name, untagged) for name in (*scales, "tag")}
    tag_start = max(guidance["min_t_tag"], guidance["min_t"])
    saved = {}
    for i, (t, t_next) in enumerate(zip(schedule[:-1], schedule[1:], strict=True)):
        common = dict(x_t=x, t=np.array([t], dtype=np.float32), latent_mask=latent_mask)
        full = graph(**cond, **common)
        v = full.copy()
        for name, scale in scales.items():
            if minima[name] <= float(t) <= guidance["max_t"]:
                v += np.float32(scale) * (full - graph(**branches[name], **common))
        if untagged[1].any():
            text_scale = scales.get("text", 0.0) if minima["text"] <= float(t) <= guidance["max_t"] else 0.0
            tag_scale = guidance["scale_tag"] if tag_start <= float(t) <= guidance["max_t"] else 0.0
            coeff = np.float32(tag_scale - text_scale)
            if coeff:
                v += coeff * (full - graph(**branches["tag"], **common))
        if i in (0, 20):
            saved[f"x_step{i}"] = x[:, :frames].copy()
        x = x + v * (t_next - t)
    return x[:, :frames], saved


def meanflow_schedule(steps):
    """torch.linspace(1, 0, steps + 1) in fp32: each half is counted from its own end."""
    i = np.arange(steps + 1, dtype=np.float64)
    step = (np.float32(-1) / np.float32(steps)).item()
    return np.where(i < (steps + 1) // 2, 1 + i * step, -(steps - i) * step).astype(np.float32)


def meanflow_euler(graph, cond, initial_noise, schedule, frames, width):
    """Each call returns the average velocity over [t_next, t]; no guidance branches."""
    x = pad(initial_noise, width)
    latent_mask = (np.arange(width) < frames)[None]
    for t, t_next in zip(schedule[:-1], schedule[1:], strict=True):
        v = graph(**cond, x_t=x, latent_mask=latent_mask, t=np.array([t], dtype=np.float32),
                  delta_t=np.array([t - t_next], dtype=np.float32))
        x = x + v * (t_next - t)
    return x[:, :frames]


def kept_samples(latents, target_samples, request):
    if not request["trim_tail"]:
        return target_samples
    size = request["tail_window_size"]
    padded = pad(latents[0], latents.shape[1] + size, axis=0)
    for i in range(latents.shape[1]):
        window = padded[i:i + size]
        if window.std() < request["tail_std_threshold"] and abs(window.mean()) < request["tail_mean_threshold"]:
            return target_samples if i == 0 else min(target_samples, i * HOP)
    return target_samples


def fp32_fma(a, b, c):
    """Round once, as the PyTorch reference's fused fp32 multiply-add does."""
    return (np.asarray(a, dtype=np.float64) * b + c).astype(np.float32)


def fp32_horner(x, coefficients):
    acc = np.float32(coefficients[0])
    for coefficient in coefficients[1:]:
        acc = fp32_fma(acc, x, np.float32(coefficient))
    return acc


def cpu_normal_log(x):
    """Cephes/avx_mathfun log, used to reproduce the PyTorch fp32 CPU normal sampler."""
    bits = x.view(np.uint32)
    exponent = (bits >> 23).astype(np.float32) - np.float32(126)
    mantissa = ((bits & 0x7fffff) | 0x3f000000).view(np.float32)
    small = mantissa < np.float32(0.707106781186547524)
    exponent -= small
    x = (mantissa - np.float32(1)) + np.where(small, mantissa, np.float32(0))
    square = x * x
    residual = fp32_horner(x, (7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1,
                               -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1,
                               2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1))
    residual = fp32_fma(residual * x, square, exponent * np.float32(-2.12194440e-4))
    residual -= square * np.float32(0.5)
    return (x + residual) + exponent * np.float32(0.693359375)


def cpu_normal_sincos(theta):
    """Cephes/avx_mathfun sine and cosine for angles in [0, 2π]."""
    quadrant = ((theta * np.float32(1.27323954473516)).astype(np.int32) + 1) & ~1
    q = quadrant.astype(np.float32)
    x = theta
    for coefficient in (-0.78515625, -2.4187564849853515625e-4, -3.77489497744594108e-8):
        x = x + q * np.float32(coefficient)
    square = x * x
    cos = fp32_horner(square, (2.443315711809948e-5, -1.388731625493765e-3,
                               4.166664568298827e-2))
    cos = fp32_fma(cos * square, square, -square * np.float32(0.5)) + np.float32(1)
    sin = fp32_horner(square, (-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1))
    sin = fp32_fma(sin * square, x, x)
    use_sin = (quadrant & 2) == 0
    sin_value = np.where(use_sin, sin, cos)
    cos_value = np.where(use_sin, cos, sin)
    return (np.where(quadrant & 4, -sin_value, sin_value),
            np.where((quadrant - 2) & 4, cos_value, -cos_value))


def initial_noise(seed, frames):
    """MT19937, low 24 bits, then the CPU sampler's blocked Box–Muller transform."""
    if not -(2**63) <= seed <= 2**64 - 1:
        raise ValueError("seed must be in [-2**63, 2**64-1]")
    rng = np.random.RandomState(seed & 0xffffffff)
    integers = rng.randint(0, 2**32, size=(frames * 2, 16), dtype=np.uint32)
    uniform = (integers & 0xffffff).astype(np.float32) * np.float32(2**-24)
    radius = np.sqrt(np.float32(-2) * cpu_normal_log(np.float32(1) - uniform[:, :8]))
    sine, cosine = cpu_normal_sincos(np.float32(2 * math.pi) * uniform[:, 8:])
    samples = np.concatenate((radius * cosine, radius * sine), axis=1) + np.float32(0)
    return samples.reshape(1, frames, 32)


def resample(wave, rate):
    if rate == SAMPLE_RATE:
        return wave
    # Hann-windowed sinc with the upstream resampler's rolloff and six zero crossings.
    step = rate / SAMPLE_RATE
    cutoff = 0.99 * min(1, 1 / step)
    half_width = math.ceil(6 / cutoff)
    offsets = np.arange(-half_width, half_width + 1)
    samples = np.empty((len(wave) * SAMPLE_RATE + rate - 1) // rate, dtype=np.float32)
    for start in range(0, len(samples), 4096):
        stop = min(len(samples), start + 4096)
        positions = np.arange(start, stop) * step
        indices = positions.astype(np.int64)[:, None] + offsets
        x = (positions[:, None] - indices) * cutoff
        kernel = (cutoff * np.sinc(x) * np.cos(np.pi * x / 12) ** 2) * (np.abs(x) <= 6)
        valid = (indices >= 0) & (indices < len(wave))
        samples[start:stop] = np.sum(wave[np.clip(indices, 0, len(wave) - 1)]
                                     * valid * kernel.astype(np.float32), axis=1)
    return samples


# BS.1770 K-weighting shelf and high pass at 48 kHz (RBJ coefficients).
def k_weighting():
    gain, q, freq = 4.0, 1 / math.sqrt(2), 1500
    a = 10 ** (gain / 40)
    omega = 2 * math.pi * freq / SAMPLE_RATE
    c, s = math.cos(omega), math.sin(omega) / (2 * q)
    u, v, w = a + 1, a - 1, 2 * math.sqrt(a) * s
    yield ((a * (u + v * c + w), -2 * a * (v + u * c), a * (u + v * c - w)),
           (u - v * c + w, 2 * (v - u * c), u - v * c - w))
    omega = 2 * math.pi * 38 / SAMPLE_RATE
    c, s = math.cos(omega), math.sin(omega)
    alpha = s / (2 * 0.5)
    yield (((1 + c) / 2, -(1 + c), (1 + c) / 2), (1 + alpha, -2 * c, 1 - alpha))


def biquad(wave, b, a):
    # Match the upstream CPU filter's normalized fp32 coefficients and recurrence.
    b0, b1, b2 = (np.array(b) / a[0]).astype(np.float32)
    a1, a2 = (np.array(a[1:]) / a[0]).astype(np.float32)
    inputs = np.pad(wave, (2, 0))
    numerator = inputs[:-2] * b2 + inputs[1:-1] * b1 + inputs[2:] * b0
    output = np.empty_like(wave)
    previous = older = np.float32(0)
    for i, value in enumerate(numerator):
        current = value - (older * a2 + previous * a1)
        output[i] = current
        older, previous = previous, current
    return output


def normalize_reference(wave):
    filtered = np.pad(wave, (0, max(0, SAMPLE_RATE // 2 - len(wave))))
    for b, a in k_weighting():
        filtered = biquad(filtered, b, a)
    window, hop = SAMPLE_RATE * 4 // 10, SAMPLE_RATE // 10
    excess = (-(len(filtered) - window)) % hop
    filtered = np.pad(filtered, (0, excess))
    windows = np.lib.stride_tricks.sliding_window_view(filtered, window)[::hop]
    power = np.sum(windows * windows, axis=1, dtype=np.float32) * np.float32(1 / window)
    with np.errstate(divide="ignore"):
        db = -0.691 + 10 * np.log10(power.astype(np.float64))
    absolute = db > -70
    loudness = -70.0
    if absolute.any():
        threshold = -0.691 + 10 * math.log10(float(power[absolute].mean())) - 10
        gated = (db > threshold) & absolute
        if gated.any():
            loudness = max(-70, -0.691 + 10 * math.log10(float(power[gated].mean())))
    gain = np.exp(np.float32(-16 - np.float32(loudness)) * np.float32(math.log(10) / 20))
    wave = wave * gain
    peak = np.max(np.abs(wave))
    if peak > 1:
        wave = wave * (np.float32(1) / peak)
    return wave


def reference_inputs(path):
    with sf.SoundFile(path) as audio:
        if audio.frames == 0:
            raise ValueError(f"Reference file is empty: {path}")
        rate = audio.samplerate
        mono = audio.read(30 * rate, dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(mono).all():
        raise ValueError(f"Reference contains nonfinite audio: {path}")
    wave = normalize_reference(resample(mono, rate))
    frames = math.ceil(len(wave) / HOP)
    wave = np.pad(wave, (0, frames * HOP - len(wave)), mode="reflect")
    return {"waveform": pad(wave[None, None], REF_FRAMES * HOP, axis=2),
            "valid_frames": np.array([frames], dtype=np.int32)}


def decode(graph, latents):
    """Decode fixed 250-frame windows and retain the central, context-valid samples."""
    # The checkpoint's decoder depends on <9 left and <8 right codec frames.
    width, halo = 250, 10
    length = latents.shape[1]
    step = width if length <= width else width - 2 * halo
    output = []
    for start in range(0, length, step):
        end = min(start + step, length)
        left, right = max(0, start - halo), min(length, end + halo)
        audio = graph(latents=pad(latents[:, left:right], width),
                      valid_frames=np.array([right - left], dtype=np.int32))
        output.append(audio[0, 0, (start - left) * HOP:(end - left) * HOP])
    return np.concatenate(output)


class Runner:
    def __init__(self, model_dir, meanflow=None):
        self.model_dir = Path(model_dir)
        if meanflow is None:
            meanflow = (self.model_dir / "dit_meanflow.tflite").is_file()
        self.meanflow = meanflow
        self.dit_name = "dit_meanflow" if meanflow else "dit_velocity"
        if not (self.model_dir / f"{self.dit_name}.tflite").is_file():
            raise ValueError(f"{self.model_dir} has no {self.dit_name}.tflite")
        self.tokenizer = RequestTokenizer(self.model_dir)

    def graph(self, name, signature=None):
        return Graph(self.model_dir / f"{name}.tflite", signature)

    def speaker(self, paths):
        pieces = []
        total = 0
        encoder = self.graph("dacvae_encoder")
        for path in paths:
            args = reference_inputs(path)
            length = min(int(args["valid_frames"][0]), REF_FRAMES - total)
            pieces.append(encoder(**args)[:, :length])
            total += length
            if total == REF_FRAMES:
                break
        del encoder
        return self.graph("speaker_encoder")(
            latents=pad(np.concatenate(pieces, axis=1), REF_FRAMES),
            mask=(np.arange(REF_FRAMES) < total)[None],
        )

    def synthesize(self, text, *, voice_caption=None, style_caption=None, ref_wavs=(),
                   seconds=None, num_steps=None, seed=0):
        if self.meanflow and voice_caption and voice_caption.strip():
            raise ValueError(
                "The MeanFlow model was distilled without Voice captions and does not accept one. "
                "Remove the Voice caption and choose the voice with reference audio (--ref-wav), "
                "or give no voice condition. A Style caption and text tags still work."
            )
        if num_steps is None:
            num_steps = 4 if self.meanflow else 40
        if voice_caption and voice_caption.strip() and ref_wavs:
            raise ValueError("A speaker reference and voice caption are mutually exclusive")
        if num_steps <= 0:
            raise ValueError("num_steps must be positive")
        if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
            raise ValueError("seconds must be finite and positive")
        timings, mark = {}, time.perf_counter()

        def lap(stage):
            nonlocal mark
            now = time.perf_counter()
            timings[stage], mark = now - mark, now

        tokens = self.tokenizer.request(text, voice_caption, style_caption)
        text_graph = self.graph("text_encoder")
        text_mask = tokens["text_mask"]
        states = text_graph(ids=tokens["text_ids"], mask=text_mask)
        untag_mask = tokens["untagged_mask"]
        # The tag-drop branch exists only under RF guidance.
        untagged = (text_graph(ids=tokens["untagged_ids"], mask=untag_mask)
                    if untag_mask.any() and not self.meanflow else np.zeros_like(states), untag_mask)
        del text_graph
        captions = self.graph("caption_encoder")(
            **{key: val for key, val in tokens.items() if key.startswith(("voice_", "style_"))}
        )
        speaker = self.speaker(ref_wavs) if ref_wavs else {
            "states": np.zeros((1, SPEAKER_WIDTH, 768), dtype=np.float32),
            "mask": np.zeros((1, SPEAKER_WIDTH), dtype=bool),
        }
        cond = dict(
            text=states, text_mask=text_mask,
            speaker=speaker["states"], speaker_mask=speaker["mask"],
            voice_mask=tokens["voice_mask"], style_mask=tokens["style_mask"], **captions,
            prefix=np.zeros((1, PREFIX_WIDTH, 768), dtype=np.float32),
            prefix_mask=np.zeros((1, PREFIX_WIDTH), dtype=bool),
            prefix_positions=np.zeros((1, PREFIX_WIDTH), dtype=np.int32),
            target_start=np.zeros(1, dtype=np.int32),
        )
        lap("conditioning")
        predicted = None
        if seconds is None:
            with np.load(self.model_dir / "duration_layout.npz") as layout:
                inputs = duration_layout(tokens["text_ids"], text_mask, layout)
            log_frames = self.graph("duration_predictor")(
                text=states, text_mask=text_mask, speaker_summary=cond["speaker"][:, 0],
                has_speaker=cond["speaker_mask"].any(axis=1),
                voice=cond["voice"], voice_mask=cond["voice_mask"],
                style=cond["style"], style_mask=cond["style_mask"], **inputs,
            )
            predicted = float(np.expm1(log_frames[0]))
            frames = min(1500, max(13, round(predicted)))
            samples = frames * HOP
        else:
            samples = int(min(60.0, max(0.5, seconds)) * SAMPLE_RATE)
            frames = math.ceil(samples / HOP)
        width = next(b for b in BUCKETS if b >= frames)
        lap("duration")
        dit = self.graph(self.dit_name, f"frames_{width}")
        lap("dit_load")
        noise = initial_noise(seed, frames)
        if self.meanflow:
            latents = meanflow_euler(dit, cond, noise, meanflow_schedule(num_steps), frames, width)
        else:
            latents, _ = guided_euler(dit, cond, untagged, noise, linear_schedule(num_steps),
                                      GUIDANCE, frames, width)
        del dit
        lap("dit")
        kept = kept_samples(latents, samples, TAIL)
        audio = decode(self.graph("dacvae_decoder_250"), latents)[:kept]
        lap("decode")
        return dict(tokens=tokens, frames=frames, predicted_frames=predicted, dit_bucket=width,
                    latents=latents, audio=audio, seed=seed, meanflow=self.meanflow,
                    num_steps=num_steps, timings=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--voice-caption")
    parser.add_argument("--style-caption")
    parser.add_argument("--ref-wav", type=Path, action="extend", nargs="+", default=[])
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--num-steps", type=int, help="Default: 4 for MeanFlow, 40 for RF.")
    parser.add_argument("--meanflow", action=argparse.BooleanOptionalAction,
                        help="Default: on when the model folder has dit_meanflow.tflite.")
    parser.add_argument("--seed", type=int, help="CPU sampler seed. A fresh seed is used by default.")
    parser.add_argument("--out", type=Path, default=Path("out.wav"))
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    try:
        result = Runner(args.model_dir, args.meanflow).synthesize(
            args.text, voice_caption=args.voice_caption, style_caption=args.style_caption,
            ref_wavs=args.ref_wav, seconds=args.seconds, num_steps=args.num_steps, seed=seed,
        )
        sf.write(args.out, result["audio"], SAMPLE_RATE, subtype="FLOAT")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{args.out} | {len(result['audio'])} samples at {SAMPLE_RATE} Hz | "
          f"{result['frames']} frames | DiT {result['dit_bucket']} | "
          f"{'MeanFlow' if result['meanflow'] else 'RF'} {result['num_steps']} steps | seed {seed}")


if __name__ == "__main__":
    main()


# The transcript normalization is adapted from Irodori-TTS (MIT).
#
# MIT License
#
# Copyright (c) 2026 Aratako
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# The normal sampler's log and sincos routines are altered NumPy adaptations
# of avx_mathfun.h. That implementation was based on sse_mathfun.h by Julien Pommier.
#
# Copyright (C) 2012 Giovanni Garberoglio
# Interdisciplinary Laboratory for Computational Science (LISC)
# Fondazione Bruno Kessler and University of Trento
# via Sommarive, 18
# I-38123 Trento (Italy)
#
# This software is provided 'as-is', without any express or implied
# warranty.  In no event will the authors be held liable for any damages
# arising from the use of this software.
#
# Permission is granted to anyone to use this software for any purpose,
# including commercial applications, and to alter it and redistribute it
# freely, subject to the following restrictions:
#
# 1. The origin of this software must not be misrepresented; you must not
#    claim that you wrote the original software. If you use this software
#    in a product, an acknowledgment in the product documentation would be
#    appreciated but is not required.
# 2. Altered source versions must be plainly marked as such, and must not be
#    misrepresented as being the original software.
# 3. This notice may not be removed or altered from any source distribution.
#
# (this is the zlib license)

"""Streaming CPU inference with NumPy and ai-edge-litert. Only --text needs Misaki."""

import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np


def schedule(config):
    if "streaming" in config:
        s = config["streaming"]
        return [(s[k + "_commit"], s[k + "_halo"]) for k in ("first_chunk", "steady")]
    return [(config["chunk_size_default"], config["lookahead_halo_phonemes"])] * 2


def encode(ipa, vocab, config):
    ids = [vocab[c] for c in ipa if c in vocab]
    if not ids:
        raise ValueError("no phonemes in vocabulary")
    pred = config.get("predictor_config", config)
    return [pred["bos_id"], *ids, pred["eos_id"]] if "bos_id" in pred else ids


def chunks(ids, config):
    first, steady = schedule(config)
    pos = 0
    while pos < len(ids):
        count, halo = steady if pos else first
        commit = min(count, len(ids) - pos)
        yield np.array([ids[pos:pos + commit + halo]], np.int64), np.array([commit], np.int64)
        pos += commit


def read_voice(path, dim, entry=None):
    data = path.read_bytes()
    if len(data) != dim * 4 or (entry is not None and len(data) != entry["size"]):
        raise ValueError(f"{path.name}: expected {dim} float32 values ({dim * 4} bytes)")
    if entry is not None and hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"{path.name}: voice SHA-256 mismatch")
    vector = np.frombuffer(data, "<f4")
    if not np.isfinite(vector).all():
        raise ValueError(f"{path.name}: nonfinite voice")
    return vector


def load_voice(folder, config, name, local):
    dim = config.get("predictor_config", config)["voice_dim"]
    if local is not None:
        return read_voice(local, dim)

    from huggingface_hub import constants, hf_hub_download

    entries = json.loads((folder / "voices.json").read_text())
    entry = next((e for e in entries if e["name"] == name), None)
    if entry is None:
        raise ValueError(f"missing voice {name} in voices.json")
    if Path(constants.HF_HUB_CACHE).expanduser().resolve().is_relative_to(folder.resolve()):
        raise ValueError("set HF_HUB_CACHE outside the model folder or use --voice-file PATH")
    try:
        path = hf_hub_download(repo_id=entry["repo"], filename=entry["path"],
                               revision=entry["revision"], token=False)
    except OSError as exc:
        raise ValueError(f"voice {name} unavailable in the Hub cache. "
                         f"Connect and retry --voice {name} or supply --voice-file PATH") from exc
    return read_voice(Path(path), dim, entry)


def stream(folder, ids, voice, audit=None):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    options = {}
    if audit:
        options.update(experimental_preserve_all_tensors=True,
                       experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it = Interpreter(model_path=str(folder / "stream.tflite"), num_threads=1, **options)
    it.allocate_tensors()
    inputs = it.get_input_details()
    outputs = it.get_output_details()
    config = json.loads((folder / "config.json").read_text())
    vec = voice.reshape(inputs[1]["shape"])
    state = [np.zeros(i["shape"], i["dtype"]) for i in inputs[3:]]
    width = inputs[0]["shape"][1]
    for chunk, commit in chunks(ids, config):
        if width != chunk.shape[1]:
            width = chunk.shape[1]
            it.resize_tensor_input(inputs[0]["index"], chunk.shape, strict=True)
            it.allocate_tensors()
        for info, value in zip(inputs, [chunk, vec, commit, *state], strict=True):
            it.set_tensor(info["index"], value)
        it.invoke()
        if audit:
            audit(it)
        audio, *state = [it.get_tensor(o["index"]) for o in outputs]
        if not all(np.isfinite(x).all() for x in [audio, *state]):
            raise ValueError("nonfinite LiteRT output")
        yield audio.ravel()


def main():
    folder = Path(__file__).resolve().parent
    config = json.loads((folder / "config.json").read_text())
    vocab = json.loads((folder / "vocab.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text")
    group.add_argument("--phonemes")
    group.add_argument("--ids", type=int, nargs="+", help="complete sequence including any BOS/EOS")
    voices = parser.add_mutually_exclusive_group()
    voices.add_argument("--voice", choices=config["voices"], help="fetch a named voice (default: first)")
    voices.add_argument("--voice-file", type=Path, help="local raw little-endian float32 vector")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    name = args.voice or config["voices"][0]
    try:
        voice = load_voice(folder, config, name, args.voice_file)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
    if args.text is not None:
        from misaki import en
        british = args.voice_file is None and name.startswith("b")
        args.phonemes, _ = en.G2P(trf=False, british=british)(args.text)
    ids = args.ids or encode(args.phonemes, vocab, config)
    if set(ids) - set(vocab.values()) - {0}:
        parser.error("unknown phoneme id")
    with wave.open(args.out, "wb") as wav:
        wav.setparams((1, 2, config["sample_rate"], 0, "NONE", "NONE"))
        for audio in stream(folder, ids, voice):
            wav.writeframes(np.clip(audio * 32768, -32768, 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()

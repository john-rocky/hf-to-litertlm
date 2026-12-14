"""Record codec and style outputs using the pinned upstream Python functions on Linux CPU."""

import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from scipy.io import wavfile
import sequence_layers.mlx as sl

from magenta_rt import audio, musiccoca
from magenta_rt.mlx.export import _flatten_state, _unflatten_state
from magenta_rt.mlx.spectrostream.encode import encode_audio, load_audio

from codec_source import load_codec
from host import PROMPTS


def sequence(x):
    return sl.Sequence(x, mx.ones(x.shape[:2], dtype=mx.bool_))


def record(snapshot, fixtures, directory, variant="mrt3_base"):
    directory.mkdir(parents=True, exist_ok=True)
    codec, depth = load_codec(snapshot, variant)
    encoder = codec.waveform_to_embeddings_layer
    decoder = codec.embeddings_to_waveform_layer
    example = sequence(mx.zeros((1, 1920, 2)))
    state, tree = _flatten_state(encoder.get_initial_state(1, example.channel_spec, training=False))

    def encode(args):
        z, new = encoder.step(sequence(args[0]), _unflatten_state(args[1:], tree), training=False)
        return [codec.quantizer.embeddings_to_codes(z).values, *_flatten_state(new)[0]]

    for rec in json.loads((fixtures / "sources.json").read_text()):
        name = rec["name"]
        target = directory / name
        target.mkdir(exist_ok=True)
        codes = encode_audio(load_audio(fixtures / (name + ".wav")), encode, state)
        embedded = codec.quantizer.codes_to_embeddings(
            sequence(mx.array(codes[None, :, :depth], dtype=mx.int32))
        )
        dec_state = decoder.get_initial_state(1, embedded.channel_spec, training=False)
        samples = []
        for i in range(embedded.shape[1]):
            y, dec_state = decoder.step(embedded[:, i : i + 1], dec_state, training=False)
            mx.eval(y.values, *_flatten_state(dec_state)[0])
            samples.append(np.array(y.values[0]))
        np.save(target / "codes.npy", codes)
        np.save(target / "dequantized.npy", np.array(embedded.values))
        wavfile.write(target / "decoded.wav", 48000, np.concatenate(samples))
    style = musiccoca.MusicCoCa(snapshot / "resources/musiccoca")
    for i, prompt in enumerate([*PROMPTS, audio.Waveform.from_file(fixtures / "vibeace.wav")]):
        embedding = style.embed(prompt, use_mapper=(i == 3), seed=0)
        np.savez(directory / f"style-{i}.npz", embedding=embedding, tokens=style.tokenize(embedding))


if __name__ == "__main__":
    record(*map(Path, sys.argv[1:4]), *sys.argv[4:])

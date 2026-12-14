"""Malformed outputs must never improve a fixture score."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrt3_work import check


@pytest.fixture
def clip(tmp_path):
    # Different channels and two frames expose channel loss and token broadcasting.
    waveform = np.tile(np.array([[0.25, 0.5]], np.float32), (3840, 1))
    wavfile.write(tmp_path / "decoded.wav", 48000, waveform)
    tokens = np.zeros((2, 64), np.int32)
    embeddings = np.zeros((1, 2, 256), np.float32)
    np.save(tmp_path / "codes.npy", tokens)
    np.save(tmp_path / "dequantized.npy", embeddings)

    class Codec:
        def frames(self, samples, decode_codes=None):
            for i, frame in enumerate(np.split(waveform, 2)):
                yield tokens[i], embeddings[:, i], frame

    return tmp_path, Codec()


@pytest.mark.parametrize("index,shape", [(0, (1, 64)), (0, (1,)), (1, (256, 1)), (2, (1920, 1))])
def test_codec_rejects_broadcast_or_transposed_output(clip, index, shape):
    path, good = clip

    class Bad:
        def frames(self, *args):
            for outputs in good.frames(*args):
                outputs = list(outputs)
                outputs[index] = np.resize(outputs[index], shape)
                yield outputs

    with pytest.raises(ValueError, match="shape"):
        check.codec_check(path / "decoded.wav", path, Bad(), "float32")


def test_rejects_transposed_reference_embeddings(clip):
    path, codec = clip
    source = path / "dequantized.npy"
    np.save(source, np.load(source).transpose(1, 0, 2))
    with pytest.raises(ValueError, match="shape"):
        check.codec_check(path / "decoded.wav", path, codec, "float32")


def test_checks_default_decoder_independently(clip):
    path, good = clip

    class Bad:
        def frames(self, stereo, decode_codes=None):
            for codes, emb, audio in good.frames(stereo, decode_codes):
                yield codes, emb, audio * (0.5 if decode_codes is None else 1)

    row = check.codec_check(path / "decoded.wav", path, Bad(), "float32")
    assert row["snr_db"][0] >= 40
    assert row["roundtrip_snr_db"] == pytest.approx([6.0206, 6.0206])
    assert not row["pass"]


@pytest.mark.parametrize("mode", ["missing", "duplicated"])
def test_two_distinct_source_channels_survive(clip, mode):
    path, _ = clip
    _, ref = wavfile.read(path / "decoded.wav")
    actual = ref[:, :1]
    if mode == "duplicated":
        actual = np.repeat(actual, 2, axis=1)
    with pytest.raises(ValueError, match="shape|duplicat"):
        check.snr_channels(ref, actual)


@pytest.mark.parametrize("names", [[], ["libri1", "nutcracker", "vibeace", "vibeace"]])
def test_requires_all_named_fixtures_before_loading_graphs(tmp_path, names):
    (tmp_path / "sources.json").write_text(json.dumps([{"name": n} for n in names]))
    with pytest.raises(ValueError, match="fixture"):
        check.check(tmp_path, tmp_path, tmp_path, "float32", tmp_path / "report.json")


@pytest.mark.parametrize("field,shape", [("embedding", (1, 768)), ("tokens", (12, 1))])
def test_style_checks_both_shapes(field, shape):
    expected = dict(embedding=np.zeros(768), tokens=np.zeros(12))
    actual = expected.copy()
    actual[field] = actual[field].reshape(shape)
    with pytest.raises(ValueError, match="shape"):
        check.style_check(expected, actual["embedding"], actual["tokens"])


@pytest.mark.parametrize("shape", [(2, 1, 64), (2, 1), (1, 64)])
def test_reference_tokens_have_exact_frame_and_codebook_axes(clip, shape):
    path, codec = clip
    np.save(path / "codes.npy", np.zeros(shape, np.int32))
    with pytest.raises(ValueError, match="shape"):
        check.codec_check(path / "decoded.wav", path, codec, "float32")


def test_exact_silence_and_noise_over_silence_are_finite_json():
    silent = np.zeros((8, 2), np.float32)
    actual = silent.copy()
    actual[:, 1] = 0.125
    scores = check.snr_channels(silent, actual)
    assert scores[0] >= 40 and scores[1] < 40
    assert json.loads(json.dumps(scores, allow_nan=False)) == scores


def test_counts_a_different_rvq_selection(clip):
    path, good = clip

    class OneDifference:
        def frames(self, *args):
            for i, (codes, embedding, waveform) in enumerate(good.frames(*args)):
                codes = codes.copy()
                if i == 0:
                    codes[0] = 1
                yield codes, embedding, waveform

    row = check.codec_check(path / "decoded.wav", path, OneDifference(), "float32")
    assert row["mismatches"] == 1
    assert (row["matches"], row["entries"]) == (127, 128)
    assert row["token_agreement"] == 127 / 128 and not row["pass"]

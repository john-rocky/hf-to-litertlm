"""Compare host framing and prompt tensors directly to upstream preprocessing."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from magenta_rt import audio, musiccoca
from magenta_rt.mlx.spectrostream.encode import load_audio
import numpy as np

from host import (
    PROMPTS,
    MusicCoCa,
    audio_inputs,
    codec_audio,
    encoder_steps,
    normalize,
    spectrogram_steps,
    text_inputs,
)


def check_inputs(snapshot, fixtures):
    import mlx.core as mx
    import sequence_layers.mlx as sl
    from magenta_rt.mlx.spectrostream import stft_spectrostream_40ms_generic_48khz_stereo_config

    mx.set_default_device(mx.cpu)
    stft = stft_spectrostream_40ms_generic_48khz_stereo_config().stft.make()
    # Exercise squeeze/fix_length on the pinned loader's single-sample and
    # short resampling paths as well as normal four-second audio.
    from scipy.io import wavfile

    with TemporaryDirectory() as temp:
        wav = Path(temp) / "short.wav"
        for count in (1, 2, 641):
            for channels in (1, 2):
                samples = np.arange(count * channels, dtype=np.int16).reshape(count, channels)
                wavfile.write(wav, 16000, samples)
                np.testing.assert_array_equal(codec_audio(wav), load_audio(wav), strict=True)

        wavfile.write(wav, 16000, np.empty((0, 2), np.float32))
        try:
            list(audio_inputs(wav))
        except ValueError as exc:
            if "no samples" not in str(exc):
                raise
        else:
            raise AssertionError("Empty style WAV accepted")

    vectors = np.array([[3, 4], [0, 5], [0, 0]], np.float32)
    np.testing.assert_array_equal(normalize(vectors), musiccoca._l2_normalize(vectors), strict=True)
    resources = snapshot / "resources/musiccoca"
    source = musiccoca.MusicCoCa(resources)
    host = MusicCoCa(resources)
    for recording in json.loads((fixtures / "sources.json").read_text()):
        path = fixtures / (recording["name"] + ".wav")
        stereo = codec_audio(path)
        np.testing.assert_array_equal(stereo, load_audio(path), strict=True)
        state = None
        for frame, (spectrum, valid) in zip(encoder_steps(stereo), spectrogram_steps(stereo), strict=True):
            seq = sl.Sequence(mx.array(frame[None]), mx.ones((1, 1920), dtype=mx.bool_))
            if state is None:
                state = stft.get_initial_state(1, seq.channel_spec, training=False)
            expected, state = stft.step(seq, state, training=False)
            np.testing.assert_array_equal(spectrum, np.array(expected.values), strict=True)
            np.testing.assert_array_equal(valid, np.array(expected.mask, dtype=np.int32), strict=True)
        with patch.object(source, "_embed_batch_clips", return_value=np.ones((1, 768), np.float32)) as batch:
            source.embed(audio.Waveform.from_file(path))
            np.testing.assert_array_equal(np.stack(list(audio_inputs(path))), batch.call_args.args[0], strict=True)

    interpreter = source._text_encoder
    for prompt in (*PROMPTS, "", "Mixed CASE " * 128):
        ids, pads = text_inputs(host.processor, prompt)
        with patch.object(interpreter, "set_tensor", wraps=interpreter.set_tensor) as feed:
            source.embed(prompt)
            observed = {index: arr for (index, arr), kwargs in feed.call_args_list}
        for detail in interpreter.get_input_details():
            want = ids if detail["dtype"] == np.int32 else pads
            np.testing.assert_array_equal(want[None, :], observed[detail["index"]], strict=True)


if __name__ == "__main__":
    check_inputs(*map(Path, sys.argv[1:]))

"""CPU audio framing and MusicCoCa prompt preparation for Magenta RealTime 3."""

from pathlib import Path

import numpy as np

FRAME_SAMPLES = 1920
SAMPLE_RATE = 48000
CLIPS = ("libri1", "vibeace", "nutcracker", "humpback")
PROMPTS = (
    "Soft brushed jazz drums",
    "SOLO cello in a stone chapel",
    "syncopated bass, bright horns",
    "Ambient café — slow and spacious",
)


def codec_audio(path):
    """Read a WAV with the source's integer scaling and FFT-padded resampling."""
    from scipy import fft, signal
    from scipy.io import wavfile

    rate, samples = wavfile.read(path)
    dtype = samples.dtype
    samples = samples.astype(np.float32)
    if np.issubdtype(dtype, np.integer):
        samples /= np.iinfo(dtype).max
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples must be finite")
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)
    if samples.shape[1] != 2:
        raise ValueError("SpectroStream requires mono or stereo audio")
    if rate != SAMPLE_RATE:
        count = samples.shape[0]
        padded = fft.next_fast_len(count, real=True)
        samples = np.pad(samples, ((0, padded - count), (0, 0)))
        # load_audio squeezes before resampling. For a single stereo sample
        # the last axis is therefore the two channels.
        channels = samples.T.squeeze()
        size = int(np.ceil(channels.shape[-1] * (float(SAMPLE_RATE) / rate)))
        channels = signal.resample(channels, size, axis=-1)
        samples = channels[..., : int(np.ceil(count * SAMPLE_RATE / rate))].T
        if samples.ndim == 1:
            samples = samples[:, None]
    return samples[: len(samples) // FRAME_SAMPLES * FRAME_SAMPLES].astype(np.float32)


def encoder_steps(stereo):
    stereo = np.asarray(stereo, dtype=np.float32)
    if stereo.ndim != 2 or stereo.shape[1] != 2:
        raise ValueError("Raw audio must be stereo with shape [samples, 2]")
    if not np.isfinite(stereo).all():
        raise ValueError("Audio samples must be finite")
    whole = len(stereo) // FRAME_SAMPLES * FRAME_SAMPLES
    for frame in stereo[:whole].reshape(-1, FRAME_SAMPLES, 2):
        yield frame
    yield np.zeros((FRAME_SAMPLES, 2), np.float32)


def spectrogram_steps(stereo):
    """Source reverse-causal STFT with a 480-sample overlap and four hops per step."""
    from scipy.fft import rfft

    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(960, dtype=np.float32) / np.float32(960))
    previous = np.zeros((480, 2), dtype=np.float32)
    for i, frame in enumerate(encoder_steps(stereo)):
        block = np.concatenate([previous, frame])
        windows = np.stack([block[start : start + 960] for start in range(0, 1920, 480)])
        spectrum = rfft(windows * window[:, None], axis=1)
        # Keep DC, drop Nyquist, interleave real and imaginary parts per channel.
        features = np.ascontiguousarray(spectrum[:, :-1]).view(np.float32)
        valid = np.ones((1, 4), dtype=np.int32)
        valid[0, 0] = int(i > 0)
        yield features[None], valid
        previous = frame[-480:]


def text_inputs(processor, prompt):
    ids = np.zeros(128, dtype=np.int32)
    labels = processor.encode(prompt.lower(), out_type=int)[:127]
    ids[0] = 1
    ids[1 : len(labels) + 1] = labels
    paddings = np.ones(128, dtype=np.float32)
    paddings[: len(labels) + 1] = 0
    return ids, paddings


def audio_inputs(path):
    import resampy
    import soundfile as sf

    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if not len(mono):
        raise ValueError("Style WAV contains no samples")
    if rate != 16000:
        mono = resampy.resample(mono, rate, 16000)
    for start in range(0, len(mono), 160000):
        clip = mono[start : start + 160000]
        yield np.pad(clip, (0, 160000 - len(clip)))


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norms = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norms, out=vector.copy(), where=norms > 0)


class MusicCoCa:
    def __init__(self, resources, threads=1):
        import sentencepiece
        from ai_edge_litert.interpreter import Interpreter

        self.models = {}
        self.resources = Path(resources)
        self.processor = sentencepiece.SentencePieceProcessor(model_file=str(self.resources / "spm.model"))
        self.interpreter = Interpreter
        self.threads = threads

    def invoke(self, name, *values):
        if name not in self.models:
            model = self.interpreter(
                model_path=str(self.resources / (name + ".tflite")), num_threads=self.threads
            )
            model.allocate_tensors()
            self.models[name] = model
        model = self.models[name]
        for tensor, value in zip(model.get_input_details(), values, strict=True):
            model.set_tensor(tensor["index"], value.reshape(tensor["shape"]))
        model.invoke()
        return model.get_tensor(model.get_output_details()[0]["index"])

    def text(self, prompt, use_mapper=False, seed=0):
        ids, pads = text_inputs(self.processor, prompt)
        embedding = self.invoke("text_encoder", ids, pads).ravel()
        if use_mapper:
            noise = np.random.RandomState(seed).randn(*embedding.shape).astype(np.float32)
            embedding = self.invoke("mapper", embedding, noise).ravel()
        return normalize(embedding)

    def audio(self, path):
        embeddings = []
        for clip in audio_inputs(path):
            features = self.invoke("audio_preprocessor", clip)
            embeddings.append(self.invoke("music_encoder", features).ravel())
        return normalize(np.mean(embeddings, axis=0))

    def tokens(self, embedding):
        return self.invoke("pretrained_vector_quantizer", normalize(embedding)).ravel()[:12].astype(np.int32)


class Runner:
    def __init__(self, path, threads=4):
        from ai_edge_litert.interpreter import Interpreter

        self.model = Interpreter(model_path=str(path), num_threads=threads)
        self.model.allocate_tensors()
        self.inputs = self.model.get_input_details()
        self.outputs = self.model.get_output_details()

    def __call__(self, *inputs):
        for spec, value in zip(self.inputs, inputs, strict=True):
            self.model.set_tensor(spec["index"], value.reshape(spec["shape"]))
        self.model.invoke()
        return [self.model.get_tensor(t["index"]) for t in self.outputs]


def initial(directory, name):
    with np.load(directory / (name + "-initial.npz")) as archive:
        arrays = [archive[f"state_{i}"] for i in range(len(archive.files))]
        return [a.astype(np.int32) if a.dtype == np.bool_ else a for a in arrays]


class SpectroStream:
    def __init__(self, graphs, threads=4):
        self.graphs = Path(graphs)
        self.encoder = Runner(self.graphs / "encoder.tflite", threads)
        self.quantizer = Runner(self.graphs / "quantizer.tflite", threads)
        self.decoder = Runner(self.graphs / "decoder.tflite", threads)

    def frames(self, stereo, decode_codes=None):
        """Yield encoder codes, predicted embeddings and decoded stereo samples.

        Supplying independent decoder codes isolates reconstruction from encoder
        errors. Otherwise both embeddings and audio are derived from this encoder.
        This whole-clip API resets state, discards a partial frame and flushes
        the final encoder step on every call. Streaming state is exposed only
        through the step graphs.
        """
        if len(stereo) < FRAME_SAMPLES:
            raise ValueError("SpectroStream requires at least one complete audio frame")
        if decode_codes is not None:
            decode_codes = np.asarray(decode_codes)
            if decode_codes.shape != (len(stereo) // FRAME_SAMPLES, 12):
                raise ValueError("Decoder codes must supply 12 entries per audio frame")
            if not np.issubdtype(decode_codes.dtype, np.integer) or np.any(
                (decode_codes < 0) | (decode_codes >= 1024)
            ):
                raise ValueError("Decoder codes must be integers in [0, 1024)")
            decode_codes = decode_codes.astype(np.int32, copy=False)
        enc_state = initial(self.graphs, "encoder")
        dec_state = initial(self.graphs, "decoder")
        for step, (spectrum, valid) in enumerate(spectrogram_steps(stereo)):
            features, *enc_state = self.encoder(spectrum, valid, *enc_state)
            if step == 0:
                continue
            supplied = np.zeros(12, np.int32) if decode_codes is None else decode_codes[step - 1]
            codes, embedding = self.quantizer(features, supplied)
            predicted = embedding
            if not np.array_equal(codes[:12], supplied):
                _, predicted = self.quantizer(features, codes[:12])
            waveform, *dec_state = self.decoder(predicted if decode_codes is None else embedding, *dec_state)
            yield codes, predicted, waveform[0]

"""Fixed-window LiteRT diarization. Only NumPy, SciPy and ai-edge-litert are required."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import fft
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.io import wavfile
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax


def audio(path):
    rate, x = wavfile.read(path)
    if rate != 16000 or x.ndim != 1 or not len(x):
        raise ValueError("expected nonempty mono 16 kHz WAV")
    if x.dtype == np.uint8:
        return (x.astype("f") - 128) / 128
    if x.dtype.kind == "i":
        return x.astype("f") / float(2 ** (x.dtype.itemsize * 8 - 1))
    return x.astype("f")


def chunks(x, cfg):
    n, step = cfg["samples"], cfg["hop"]
    last = max(0, (len(x) - n + step - 1) // step)
    padded = np.pad(x, (0, last * step + n - len(x)))
    return np.lib.stride_tricks.sliding_window_view(padded, n)[::step]


def fbank(wave, window, mel):
    frames = np.lib.stride_tricks.sliding_window_view(wave * 32768.0, 400)[::160]
    x = frames - frames.mean(1, keepdims=True)
    x = x - 0.97 * np.pad(x, ((0, 0), (1, 0)), mode="edge")[:, :-1]
    power = np.abs(fft.rfft(x * window, 512)) ** 2
    features = np.log(np.maximum(power @ mel.T, np.finfo("f").eps))
    return features - features.mean(0)


def masks(active, cfg):
    clean = active * (active.sum(-1, keepdims=True) < 2)
    if cfg["exclude_overlap"]:
        active = np.where(clean.sum(1, keepdims=True) > cfg["min_frames"], clean, active)
    # StatsPool uses nearest, despite the docstring saying linear.
    n = cfg["pool_frames"]
    indices = (np.arange(n, dtype="f") * np.float32(active.shape[1] / n)).astype(int)
    return active[:, indices].transpose(0, 2, 1).astype("f")


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def project(x, p):
    lda, tr = p["lda"], p["tr"]
    within = np.linalg.inv(tr.T @ tr)
    between = np.linalg.inv((tr.T / p["psi"]) @ tr)
    phi, basis = eigh(between, within)
    y = np.sqrt(lda.shape[0]) * normalize(x - p["mean1"])
    z = np.sqrt(lda.shape[1]) * normalize(y @ lda - p["mean2"])
    return (z - p["mu"]) @ basis[:, ::-1][:, :128], phi[::-1][:128]


def vbx(labels, x, phi, Fa, Fb):
    """VBx without transitions, as in pyannote.audio 4.0.4 (Apache-2.0)."""
    k = labels.max() + 1
    q = softmax(7.0 * np.eye(k)[labels], axis=1)
    prior = np.full(k, 1.0 / k)
    base = -0.5 * ((x * x).sum(1, keepdims=True) + len(phi) * np.log(2 * np.pi))
    rho = x * np.sqrt(phi)
    previous = -np.inf
    for _ in range(20):
        variance = 1 / (1 + Fa / Fb * q.sum(0)[:, None] * phi)
        mean = Fa / Fb * variance * (q.T @ rho)
        moment = variance + mean**2
        scores = Fa * (rho @ mean.T - 0.5 * (moment @ phi) + base) + np.log(prior + 1e-8)
        marginal = logsumexp(scores, axis=1)
        q = np.exp(scores - marginal[:, None])
        prior = q.sum(0) / q.sum()
        bound = marginal.sum() + 0.5 * Fb * (np.log(variance) - moment + 1).sum()
        if bound - previous < 1e-4:
            break
        previous = bound
    return q, prior


def cluster(active, embeddings, plda, params):
    solo = active * (active.sum(-1, keepdims=True) == 1)
    train = embeddings[solo.sum(1) >= 0.2 * active.shape[1]]
    if len(train) < 2:
        labels = np.zeros(embeddings.shape[:2], dtype=int)
    else:
        tree = linkage(normalize(train), method="centroid")
        seed = fcluster(tree, params["threshold"], criterion="distance") - 1
        q, priors = vbx(seed, *project(train, plda), params["Fa"], params["Fb"])
        w = q[:, priors > 1e-7]
        centers = (w.T @ train) / w.sum(0)[:, None]
        scores = 2 - cdist(embeddings.reshape(-1, train.shape[1]), centers, "cosine")
        scores = scores.reshape(*embeddings.shape[:2], -1)
        scores[active.sum(1) == 0] = scores.min() - 1
        labels = np.full(embeddings.shape[:2], -2)
        for row, cost in zip(labels, scores):
            i, j = linear_sum_assignment(cost, maximize=True)
            row[i] = j
    labels[active.sum(1) == 0] = -2
    return labels


def decode(raw, cfg):
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite segmentation")
    if cfg["powerset"]:
        return np.array(cfg["mapping"], "f")[raw.argmax(-1)]
    threshold = cfg["threshold"]
    result = raw > threshold
    for frame in np.unique(np.where(raw == threshold)[1]):
        if frame:
            tied = raw[:, frame] == threshold
            result[:, frame][tied] = result[:, frame - 1][tied]
    return result.astype("f")


def aggregate(active, cfg, labels=None, scores=None):
    n, frames, _ = active.shape
    step, hop = cfg["frame_step"], cfg["step"]
    size = round((cfg["duration"] + (n - 1) * hop) / step) + 1
    count, votes = np.zeros((2, size), "f")
    channels = labels.max() + 1 if labels is not None else 0
    sums = np.zeros((size, channels), "f")
    for i, block in enumerate(active):
        start = round(i * hop / step)
        region = slice(start, start + frames)
        count[region] += block.sum(1)
        votes[region] += 1
        if labels is not None:
            for k in set(labels[i]) - {-2}:
                sums[region, k] += scores[i][:, labels[i] == k].max(1)
    count = np.rint(count / np.maximum(votes, 1)).astype(int)
    return count, np.pad(sums, ((0, 0), (0, max(0, count.max() - channels))))


def regions(binary, cfg, names=None, offset=0.0, limit=np.inf):
    rows = []
    for i, channel in enumerate(binary.T):
        edges = np.flatnonzero(np.diff(channel.astype(int), prepend=0, append=0))
        end = -np.inf
        for a, b in edges.reshape(-1, 2):
            start, stop = (
                offset + cfg["frame_duration"] / 2 + np.minimum([a, b], len(channel) - 1) * cfg["frame_step"]
            )
            stop = min(stop, limit)
            if stop <= start:
                continue
            if start - end < cfg["min_duration_off"]:
                start = rows.pop()[0]
            rows.append((float(start), float(stop), names[i] if names else f"SPEAKER_{i:02}"))
            end = stop
    return sorted(rows)


def finish(raw, emb, cfg, tables, seconds):
    active = decode(raw, cfg)
    if emb is None:
        count, _ = aggregate(active, cfg)
        vad = regions(np.stack([count > 0, count > 1], 1), cfg, ["speech", "overlap"], limit=seconds)
        local = []
        for i, block in enumerate(active):
            names = [f"chunk{i:05}_local{k}" for k in range(block.shape[1])]
            local.extend(regions(block, cfg, names, i * cfg["step"], seconds))
        return vad, sorted(local)
    if not np.isfinite(emb).all():
        raise ValueError("nonfinite embeddings")
    if not active.any():
        return [], []
    labels = cluster(active, emb, tables, cfg["params"]["clustering"])
    count, sums = aggregate(active, cfg, labels, active if cfg["powerset"] else raw)
    rank = np.argsort(-sums, axis=1)
    outputs = []
    for c in (count, np.minimum(count, 1)):
        binary = np.zeros_like(sums)
        np.put_along_axis(binary, rank, np.arange(rank.shape[1]) < c[:, None], axis=1)
        outputs.append(regions(binary, cfg))
    return tuple(outputs)


def rttm(name, turns):
    return "".join(f"SPEAKER {name} 1 {a:.6f} {b - a:.6f} <NA> <NA> {s} <NA> <NA>\n" for a, b, s in turns)


class Graph:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.it = Interpreter(model_path=str(path), num_threads=1)
        self.it.allocate_tensors()
        self.inputs = self.it.get_input_details()
        self.out = self.it.get_output_details()[0]["index"]

    def __call__(self, *values):
        self.it.reset_all_variables()
        for spec, x in zip(self.inputs, values, strict=True):
            self.it.set_tensor(spec["index"], x.reshape(spec["shape"]).astype("f", copy=False))
        self.it.invoke()
        return self.it.get_tensor(self.out)[0]


def infer(root, wave):
    cfg = json.loads((root / "parameters.json").read_text())
    windows = chunks(wave, cfg)
    seg = Graph(root / "segmentation.tflite")
    raw = np.stack([seg(w) for w in windows])
    emb = tables = None
    if cfg["pipeline"]:
        graph = Graph(root / "embedding.tflite")
        tables = np.load(root / "tables.npz", allow_pickle=False)
        window, mel = tables["window"], tables["mel"]
        result = []
        for w, weights in zip(windows, masks(decode(raw, cfg), cfg)):
            features = fbank(w, window, mel)
            result.append(graph(features, weights))
        emb = np.array(result)
    return finish(raw, emb, cfg, tables, len(wave) / 16000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wav", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    primary, secondary = infer(root, audio(args.wav))
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.wav.stem.replace(" ", "_")
    suffix = "exclusive" if (root / "tables.npz").exists() else "local"
    (args.out / f"{name}.rttm").write_text(rttm(name, primary))
    (args.out / f"{name}.{suffix}.rttm").write_text(rttm(name, secondary))

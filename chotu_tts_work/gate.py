"""Independent streaming rollouts and an instrumented LiteRT float range pass."""

import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from ai_edge_litert import schema_py_generated as schema
from misaki import en

from metrics import energy, snr
from stream import chunks, encode, read_voice, stream


def reference(session, calls, voice):
    inputs = session.get_inputs()
    state = {x.name: np.zeros([d if isinstance(d, int) else 1 for d in x.shape],
                              np.int64 if x.type == "tensor(int64)" else np.float32)
             for x in inputs[3:]}
    for window, commit in calls:
        audio, *values = session.run(None, dict(phoneme_chunk=window, commit_len=commit,
                                                voice_vec=voice, **state))
        if not all(np.isfinite(v).all() for v in [audio, *values]):
            raise ValueError("nonfinite ONNX output")
        state = dict(zip(state, values, strict=True))
        yield audio.ravel()


class Audit:
    def __init__(self, path):
        data = path.read_bytes()
        model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(data, 0))
        self.constants = self.peak = 0.
        self.runtime = {}
        for i, t in enumerate(model.subgraphs[0].tensors):
            if t.type == schema.TensorType.FLOAT32:
                if t.buffer:
                    value = model.buffers[t.buffer].data.view(np.float32)
                    self.constants = max(self.constants, self.magnitude(value, t.name))
                else:
                    self.runtime[i] = t.name

    @staticmethod
    def magnitude(value, name):
        if not value.size:
            return 0.
        peak = float(np.max(np.abs(value)))
        if not np.isfinite(peak):
            raise ValueError(f"nonfinite LiteRT tensor {name}")
        return peak

    def __call__(self, it):
        for index, name in self.runtime.items():
            self.peak = max(self.peak, self.magnitude(it.get_tensor(index), name))


def run(model, folder, evidence, source, voices):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    audit = Audit(folder / "stream.tflite")
    vocab = json.loads((folder / "vocab.json").read_text())
    config = json.loads((folder / "config.json").read_text())
    texts = json.loads(Path(__file__).with_name("sentences.json").read_text())
    dim = config.get("predictor_config", config)["voice_dim"]
    vectors = {v: read_voice(source / "voices" / f"{v}.bin", dim).reshape(1, -1) for v in voices}
    g2p = {}
    rows = []
    for i, text in enumerate(texts):
        voice = voices[i % len(voices)]
        british = voice.startswith("b")
        if british not in g2p:
            g2p[british] = en.G2P(trf=False, british=british)
        ipa, _ = g2p[british](text)
        ids = encode(ipa, vocab, config)
        vec = vectors[voice]
        calls = list(chunks(ids, config))
        ref = list(reference(session, calls, vec))
        got = list(stream(folder, ids, vec))
        audit.peak = 0.
        list(stream(folder, ids, vec, audit))
        row = dict(text=text, voice=voice, ipa=ipa, ids=ids, finite=True,
                   reference_lengths=[len(a) for a in ref], litert_lengths=[len(a) for a in got],
                   constant_peak=audit.constants, runtime_peak=audit.peak, runtime_tensors=len(audit.runtime))
        ref, got = np.concatenate(ref), np.concatenate(got)
        np.save(evidence / f"reference_{i}.npy", ref)
        np.save(evidence / f"litert_{i}.npy", got)
        if ref.shape == got.shape:
            row.update(energy(ref, got))
            row["snr_db"] = snr([row])
        rows.append(row)
        print(voice, len(ids), row["reference_lengths"], row.get("snr_db"), flush=True)

    for name, choose in (("short", min), ("long", max)):
        i = choose(range(len(rows)), key=lambda j: len(rows[j]["ids"]))
        row = rows[i]
        voice = vectors[row["voice"]]
        calls = list(chunks(row["ids"], config))
        np.savez(folder / "check" / f"{name}.input.npz", ids=np.array(row["ids"], np.int64), voice=voice,
                 widths=np.array([a.size for a, _ in calls], np.int64),
                 commits=np.array([b.item() for _, b in calls], np.int64),
                 lengths=np.array(row["reference_lengths"], np.int64))
        np.save(folder / "check" / f"{name}.reference.npy", np.load(evidence / f"reference_{i}.npy"))
    (evidence / "rows.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    try:
        run(*map(Path, sys.argv[1:5]), sys.argv[5:])
    except ValueError as exc:
        (Path(sys.argv[3]) / "failure.txt").write_text(str(exc))
        sys.exit(str(exc))

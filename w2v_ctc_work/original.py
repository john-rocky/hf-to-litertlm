"""Run unmodified Transformers on unpadded windows in the frozen reference environment."""
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
import transformers

from . import run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "asr"))
from qwen3_asr_clips import fleurs_clips


def recordings(spec):
    if spec["count"] <= 30:
        yield from fleurs_clips(spec["path"], spec["sha256"])
        return
    # The shared reader caps a language at 30. Extend its stable sort for a single language.
    with open(spec["path"], "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("FLEURS test parquet sha256 differs")
    data = pq.read_table(spec["path"], columns=["id", "audio", "raw_transcription"], use_threads=False)
    ids = data.column("id").to_pylist()
    for i in sorted(range(len(ids)), key=ids.__getitem__)[:spec["count"]]:
        row = data.slice(i, 1).to_pylist()[0]
        audio = row["audio"]
        x, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        yield f"{ids[i]}/{Path(audio['path']).name}", x, rate, row["raw_transcription"]


def prepare(tmp, p):
    plan = json.loads((tmp / "clips.json").read_text())
    clips, audio = [], []

    def add(name, label, x, text, kind="speech"):
        i = len(clips)
        np.save(tmp / f"{i}.npy", x)
        clips.append(dict(id=name, language=label, samples=len(x), transcript=text, kind=kind,
                          audio_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
        audio.append(x)

    for lang, spec in plan.items():
        seen = set()
        for name, x, rate, text in recordings(spec):
            if rate != p["sample_rate"] or x.ndim != 1 or name in seen or not np.isfinite(x).all():
                raise ValueError(f"invalid or duplicate recording {lang}/{name}")
            seen.add(name)
            add(lang + "/" + name, lang, x, text, "external" if spec["external_only"] else "speech")
            if len(seen) == spec["count"]:
                break
        if len(seen) != spec["count"]:
            raise ValueError(f"missing {lang} recordings")
    start = 0
    for j in range(3):
        end = start + 2
        while sum(map(len, audio[start:end])) <= p["window"]:
            end += 1
            if end > len(audio):
                raise ValueError("not enough recordings for concatenation")
        add(f"join{j}", "joined", np.concatenate(audio[start:end]),
            " ".join(r["transcript"] for r in clips[start:end]), "join")
        clips[-1]["parts"] = [r["id"] for r in clips[start:end]]
        start = end
    add("silence", "silence", np.zeros(3 * p["sample_rate"], np.float32), "", "silence")
    (tmp / "expected.json").write_text(json.dumps([r["id"] for r in clips]))
    return clips, audio


@torch.inference_mode()
def main(tmp):
    torch.set_num_threads(4)
    plan = json.loads((tmp / "plan.json").read_text())
    p = plan["params"]
    src = tmp / "source"
    vocab = json.loads((src / "vocab.json").read_text())
    clips, audio = prepare(tmp, p)
    # Pass only the validated native model fields. Do not auto-resolve any
    # classes, file references or executable code from the checkpoint.
    config = transformers.Wav2Vec2Config(**plan["config"])
    model, info = transformers.Wav2Vec2ForCTC.from_pretrained(
        src, config=config, local_files_only=True, use_safetensors=True,
        dtype=torch.float32, output_loading_info=True)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        bad = set(info.get(key) or []) - {"wav2vec2.masked_spec_embed"}
        if bad:
            raise ValueError(f"{key}: {bad}")
    model.eval()
    processor = transformers.Wav2Vec2FeatureExtractor.from_pretrained(src, local_files_only=True)
    phone = {}
    external = 0
    for i, (r, audio_clip) in enumerate(zip(clips, audio, strict=True)):
        started = time.monotonic()
        ids, spans = run.normalize(r["transcript"], vocab, p)
        columns = sorted(set(ids) | {p["blank_id"]})
        frames, scores = [], []
        for j, (x, keep) in enumerate(run.windows(audio_clip, p)):
            prepared = processor(x, sampling_rate=p["sample_rate"], return_tensors="pt")
            logits = model(**prepared).logits[0]
            if len(logits) != run.frame_count(len(x), p) or not torch.isfinite(logits).all():
                raise ValueError(f"invalid reference output {r['id']}")
            if i < 5 and j == 0:
                name = f"clip{i}"
                inputs = run.inputs(x, p)
                phone[name] = dict(id=r["id"], frames=len(logits),
                                   waveform_sha256=hashlib.sha256(inputs["audio"].tobytes()).hexdigest(),
                                   logits_sha256=hashlib.sha256(logits.numpy().tobytes()).hexdigest())
                np.savez(tmp / "check" / f"{name}.input.npz", **inputs)
                np.save(tmp / "check" / f"{name}.reference.npy", logits.numpy())
            frames.append(logits[keep].argmax(1).numpy())
            scores.append(logits[keep].log_softmax(-1)[:, columns])
        logp = torch.cat(scores).contiguous()
        published = np.array([], np.int32)
        if r["language"] == "en_us" and external < 10 and ids:
            target = torch.tensor([[columns.index(v) for v in ids]], dtype=torch.int32)
            path, _ = torchaudio.functional.forced_align(logp[None], target, blank=columns.index(p["blank_id"]))
            published = np.asarray(columns)[path[0].numpy()]
            external += 1
        np.savez(tmp / f"{i}.npz", frames=np.concatenate(frames), logp=logp.numpy(), published=published)
        r.update(reference_s=round(time.monotonic() - started, 4), windows=len(frames))
        print("reference", i, r["id"], r["reference_s"], flush=True)
    data = dict(transformers=transformers.__version__, torch=torch.__version__, torchaudio=torchaudio.__version__,
                dtype="float32", backend="cpu", clips=clips, phone=phone)
    (tmp / "original.json").write_text(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

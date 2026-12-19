"""CPU oracle. Never call Model.from_pretrained (it requests weights_only=False)."""

import json
import math
import os
from pathlib import Path
import pickle
import sys

os.environ.update(PYANNOTE_METRICS_ENABLED="0", HF_HUB_OFFLINE="1")
import numpy as np
import torch
from torchaudio.compliance import kaldi
from pyannote.audio import Inference
from pyannote.audio.core.plda import PLDA
from pyannote.audio.core.task import Specifications, Problem, Resolution
from pyannote.audio.models.embedding.wespeaker import WeSpeakerResNet34
from pyannote.audio.models.segmentation.PyanNet import PyanNet
from pyannote.audio.pipelines import SpeakerDiarization
from pyannote.audio.telemetry.metrics import is_metrics_enabled
from pyannote.audio.utils.powerset import Powerset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diarization_work import run
from diarization_work.checkpoint import checked_model


def load(path, embedding=False):
    return checked_model(
        path, WeSpeakerResNet34 if embedding else PyanNet, [Specifications, Problem, Resolution]
    )


def save_weights(root, name, model):
    arrays = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    if name == "segmentation":
        arrays["sincnet.conv1d.0.weight"] = model.sincnet.conv1d[0].filterbank.filters().detach().numpy()
    np.savez(root / (name + ".npz"), **arrays)


def make(root, plan):
    model = load(root / plan["files"][0])
    spec = model.specifications
    if spec.resolution != Resolution.FRAME or not (
        spec.powerset or spec.problem in (Problem.MULTI_LABEL_CLASSIFICATION, Problem.BINARY_CLASSIFICATION)
    ):
        raise ValueError("expected frame-level powerset or multilabel PyanNet")
    n = round(spec.duration * 16000)
    params = plan["params"]
    options = plan["options"]
    step = spec.duration * options.get("segmentation_step", 0.1)
    cfg = dict(
        samples=n,
        duration=spec.duration,
        step=step,
        hop=round(step * 16000),
        frame_step=model.receptive_field.step,
        frame_duration=model.receptive_field.duration,
        frames=model.num_frames(n),
        classes=spec.classes,
        powerset=spec.powerset,
        stride=model.sincnet.stride,
        lstm=model.hparams.lstm,
        linear=model.hparams.linear["num_layers"],
        pipeline=plan["pipeline"],
        params=params,
        options=options,
        threshold=params.get("segmentation", {}).get("threshold", 0.5),
        min_duration_off=params.get("segmentation", {}).get("min_duration_off", 0.0),
    )
    if cfg["hop"] < 1 or cfg["hop"] > n or cfg["frames"] < 1:
        raise ValueError("invalid chunk or step")
    if spec.powerset:
        cfg["mapping"] = Powerset(len(spec.classes), spec.powerset_max_classes).mapping.tolist()
    save_weights(root, "segmentation", model)
    if not plan["pipeline"]:
        oracle = Inference(model, step=step, skip_aggregation=True, batch_size=32)
    else:
        speaker = load(root / plan["files"][1], embedding=True)
        for k, v in dict(
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            window_type="hamming",
            dither=0,
            use_energy=False,
        ).items():
            if speaker.hparams[k] != v:
                raise ValueError(f"unsupported WeSpeaker fbank {k}")
        save_weights(root, "embedding", speaker)
        tables = {}
        for file in plan["files"][2:]:
            with np.load(root / file, allow_pickle=False) as data:
                for k, v in data.items():
                    if v.dtype.kind != "f" or not np.isfinite(v).all():
                        raise ValueError("invalid PLDA table " + k)
                    tables[k] = v
        plda = PLDA.from_pretrained(root / "plda")
        if plda(np.ones((1, 256))).shape != (1, 128):
            raise ValueError("PLDA dimensions")
        oracle = SpeakerDiarization(segmentation=model, embedding=speaker, plda=plda, **options)
        oracle.instantiate(params)
        minimum = oracle._embedding.min_num_samples
        cfg.update(
            min_frames=math.ceil(cfg["frames"] * minimum / n),
            min_samples=minimum,
            exclude_overlap=oracle.embedding_exclude_overlap,
            pool_frames=speaker.num_frames(n),
            fbank_frames=1 + (n - 400) // 160,
        )
        mel = torch.nn.functional.pad(
            kaldi.get_mel_banks(80, 512, 16000, 20.0, 0.0, 100.0, -500.0, 1.0)[0], (0, 1)
        ).numpy()
        window = torch.hamming_window(400, periodic=False).numpy()
        np.savez(root / "tables.npz", window=window, mel=mel, **tables)
        probe = torch.randn(1, 1, n)
        actual = run.fbank(probe.numpy().ravel(), window, mel)
        expected = speaker.compute_fbank(probe).numpy()[0]
        np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0.0001)
        print("torchaudio fbank max error", float(abs(actual - expected).max()), flush=True)
    (root / "parameters.json").write_text(json.dumps(cfg, indent=2, sort_keys=True))
    return model, oracle, cfg


def capture(root, model, oracle, cfg, name):
    waveform = run.audio(root / (name + ".wav"))
    data = dict(uri=name, waveform=torch.from_numpy(waveform[None]), sample_rate=16000)
    scores, weights, vectors = [], [], []
    hooks = [model.register_forward_hook(lambda m, args, result: scores.append(result.cpu().numpy()))]
    if cfg["pipeline"]:

        def observe(m, args, kwargs, result):
            weights.append(kwargs["weights"].cpu().numpy())
            vectors.append(result.cpu().numpy())

        hooks.append(oracle._embedding.model_.register_forward_hook(observe, with_kwargs=True))
    print("original starting", name, flush=True)
    result = oracle(data)
    for hook in hooks:
        hook.remove()
    raw = np.concatenate(scores)
    np.save(root / (name + ".npy"), raw)
    if cfg["pipeline"]:

        def turns(annotation):
            return [(s.start, s.end, label) for s, _, label in annotation.itertracks(yield_label=True)]

        outputs = [turns(result.speaker_diarization), turns(result.exclusive_speaker_diarization)]
        if weights:
            active = np.concatenate(weights).reshape(len(raw), -1, raw.shape[1])
            masks = torch.nn.functional.interpolate(
                torch.tensor(active), size=cfg["pool_frames"], mode="nearest"
            )
            np.savez(
                root / (name + ".npz"),
                weights=masks.numpy(),
                vectors=np.concatenate(vectors).reshape(len(raw), -1, 256),
            )
    else:
        outputs = run.finish(raw, None, cfg, None, len(waveform) / 16000)
    (root / (name + ".json")).write_text(json.dumps(outputs))
    print("original", name, raw.shape, len(outputs[0]), flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = json.loads((root / "plan.json").read_text())
    torch.set_num_threads(7)
    torch.backends.nnpack.set_flags(False)
    torch.manual_seed(0)
    print("PYANNOTE_METRICS_ENABLED=0 is_metrics_enabled() =", is_metrics_enabled(), flush=True)
    if is_metrics_enabled():
        raise RuntimeError("telemetry enabled")
    try:
        model, pipeline, cfg = make(root, plan)
    except pickle.UnpicklingError as exc:
        detail = str(exc).partition("WeightsUnpickler error: ")[2].split(" Please use")[0]
        print("refused checkpoint:", detail or "invalid or unsupported weights-only pickle", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        print("refused checkpoint:", str(exc), file=sys.stderr)
        sys.exit(2)
    with torch.inference_mode():
        for name in sys.argv[2:]:
            capture(root, model, pipeline, cfg, name)

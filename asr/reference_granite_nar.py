"""Optional CPU oracle. This runs IBM's hash-checked Python in a separate environment, outside conversion."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from smoke import dummy_clips, edits, words

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from asr_route import NAR_MODEL, NAR_PIN, NAR_SOURCE

FILES = {
    **NAR_SOURCE,
    "__init__.py": "bb0b146ef994d40b86ea97790d4ddf2cf00e05f3205c2c93d8e810f2923ace04",
    "configuration_granite_speech_nar.py": "bfeeef9fe0ebae2133fc96b04a2fe5e60b8dd2cc82d834dcda71272cb84a4d55",
    "feature_extraction_granite_speech_nar.py": "627b0cf465ffcaf7d4042fd9287dfa0914c68dd170e46d28b90240592b14e761",
    "modeling_granite_speech_nar.py": "97c054b833004e137decadb8d9f81df521b311bac45f726b8ea81b0190a04f04",
    "processing_granite_speech_nar.py": "47280a8d34eff709b98c6baa016873cb5a84ff1ec08d853a7de082e489e7c408",
    "generation_config.json": "af7cd9bbb214dea4f6a37756c2c133d002f6325ed4f497efc991f02b4d486dad",
    "tokenizer_config.json": "c7e48adce9bdf6cfe3524759067b5dfa2428de9ccba2fd257502bf0246161c2f",
    "special_tokens_map.json": "c08676c49fd7969a3130f72be6d4bf34da66aa484a6e21dffe359893a1bd5f2e",
}


@torch.inference_mode()
def capture(source, out, parquet, count):
    from ibm_nar import GraniteSpeechNarFeatureExtractor, GraniteSpeechNarForASR, GraniteSpeechNarProcessor

    torch.set_num_threads(4)
    model = GraniteSpeechNarForASR.from_pretrained(
        source, dtype=torch.float32, attn_implementation="eager", local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    processor = GraniteSpeechNarProcessor(GraniteSpeechNarFeatureExtractor(), tok)
    trace = {}

    def capture_layers(module, args):
        # Layer 8 here includes self-conditioning, unlike the block's raw output.
        for index, layer in zip((4, 8, 12, 16), args[0].chunk(4, dim=-1)):
            trace[f"layer{index}"] = layer

    model.projector.register_forward_pre_hook(capture_layers)
    model.projector.register_forward_hook(lambda m, a, y: trace.update(projected=y))
    model.encoder.out_bpe.register_forward_pre_hook(lambda m, a: trace.update(pooled=a[0]))
    model.language_model.model.norm.register_forward_hook(lambda m, a, y: trace.update(editor=y))
    rows = []
    for cid, samples, sr, text in dummy_clips(None, count, parquet):
        assert sr == 16000
        start = time.perf_counter()
        inputs = processor([torch.tensor(samples)])
        result = model.transcribe(**inputs, output_encoder_logits=True)
        transcript = processor.batch_decode(result.preds)[0]
        elapsed = time.perf_counter() - start
        draft = result.encoder_preds[0]
        rows.append(dict(id=cid, audio_s=len(samples) / sr, ref_s=elapsed, text=text, reference=transcript,
                         ctc=processor.batch_decode([draft])[0], edits=edits(words(text), words(transcript)),
                         words=len(words(text)), n=len(draft), frames=inputs["input_features"].size(1),
                         editor=trace["editor"].size(1)))
        np.savez(out / (cid + ".npz"), features=inputs["input_features"], **trace,
                 encoder_logits=result.encoder_logits, logits=result.logits[0], draft=draft, preds=result.preds[0])
        print(cid, transcript, flush=True)
    (out / "clips.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--clips", type=int, default=73)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    snap = args.snapshot or Path(snapshot_download(NAR_MODEL, revision=NAR_PIN, token=False, allow_patterns=list(FILES)))
    with tempfile.TemporaryDirectory() as temp:
        package = Path(temp) / "ibm_nar"
        package.mkdir()
        for name, sha in FILES.items():
            path = package / name
            if name.endswith(".safetensors"):
                path.symlink_to((snap / name).resolve())
            else:
                shutil.copyfile(snap / name, path)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                    raise ValueError(f"unexpected source file {name}")
        sys.path.insert(0, temp)
        capture(package, args.out, args.parquet, args.clips)

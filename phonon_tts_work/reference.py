"""Render the published Transformers pipeline with the pinned, local Mimi processor."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file
from transformers import (
    AutoTokenizer,
    GradiumPhononTTSForConditionalGeneration,
    PocketTTSAudioTokenizerModel,
    PocketTTSFeatureExtractor,
    PocketTTSProcessor,
)


def load_reference(source, mimi):
    model = GradiumPhononTTSForConditionalGeneration.from_pretrained(source, dtype=torch.float32).eval()
    codec = PocketTTSAudioTokenizerModel.from_pretrained(mimi, dtype=torch.float32).eval()
    cfg = json.loads((source / "processor_config.json").read_text())
    cfg.pop("audio_tokenizer")
    cfg.pop("processor_class")
    processor = PocketTTSProcessor(
        tokenizer=AutoTokenizer.from_pretrained(source),
        feature_extractor=PocketTTSFeatureExtractor(**cfg.pop("feature_extractor")),
        chat_template=(source / "chat_template.jinja").read_text(),
        audio_tokenizer=codec,
        **cfg,
    )
    voice = load_file(source / "default-voice.safetensors")["speaker_wavs"][0].T.float()
    return model, processor, voice


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "mimi", "texts", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, processor, voice = load_reference(args.source, args.mimi)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, text in enumerate(json.loads(args.texts.read_text())):
        torch.manual_seed(args.seed)
        start = perf_counter()
        conversation = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
        inputs = processor.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            processor_kwargs={"audio_prompt_latents": [voice]},
        )
        outputs = model.generate(**inputs)
        wav = processor.decode(outputs.audio_latents, outputs.audio_latents_mask)[0].numpy()
        elapsed = perf_counter() - start
        sf.write(args.output / f"ref_{i}.wav", wav, 24000, subtype="FLOAT")
        np.save(args.output / f"latents_{i}.npy", outputs.audio_latents[0].numpy())
        rows.append(dict(text=text, seconds=elapsed, samples=len(wav), ids=inputs.input_ids[0].tolist()))
        print(i, len(wav), elapsed, flush=True)
    # Same independent draw per step as generate(). Includes headroom for quantized EOS changes.
    rng = torch.Generator().manual_seed(args.seed)
    noise = torch.stack([torch.randn(1, 32, generator=rng) for _ in range(512)])
    np.save(args.output / "noise.npy", noise.numpy())
    (args.output / "reference.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

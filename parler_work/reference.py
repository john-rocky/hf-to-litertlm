"""Capture the source generate() outputs and the actual tokens passed to DAC."""
from pathlib import Path
import sys

import numpy as np
import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer

from contract import CODEBOOKS, DESCRIPTION_LENGTH, MAX_LENGTH, pairs


@torch.inference_mode()
def capture(snapshot, description_dir, out, model_name, max_length=MAX_LENGTH):
    model = ParlerTTSForConditionalGeneration.from_pretrained(snapshot, low_cpu_mem_usage=True).eval()
    description = AutoTokenizer.from_pretrained(description_dir)
    prompt = AutoTokenizer.from_pretrained(snapshot)
    out.mkdir(exist_ok=True, parents=True)
    captured = {}
    decode = model.audio_encoder.decode

    def record_decode(audio_codes, **kwargs):
        captured["codes"] = audio_codes.detach().reshape(CODEBOOKS, -1).cpu().numpy()
        return decode(audio_codes=audio_codes, **kwargs)

    apply_delay = model.decoder.apply_delay_pattern_mask

    def record_delay(ids, mask):
        delayed = apply_delay(ids, mask)
        captured["delayed"] = delayed
        return delayed

    model.decoder.apply_delay_pattern_mask = record_delay
    model.audio_encoder.decode = record_decode
    for i, (text, voice) in enumerate(pairs(model_name)):
        desc = description(voice, padding="max_length", max_length=DESCRIPTION_LENGTH, return_tensors="pt")
        speech = prompt(text, return_tensors="pt")
        hidden = model.text_encoder(**desc).last_hidden_state
        captured.clear()
        generated = model.generate(**desc, prompt_input_ids=speech.input_ids,
                                   prompt_attention_mask=speech.attention_mask, do_sample=False,
                                   max_length=max_length, return_dict_in_generate=True, output_scores=True)
        scores = torch.stack(generated.scores).cpu()
        top = scores.topk(2, dim=-1)
        # Generation strips columns containing a special token before calling DAC.
        # Retain the original time indices for comparisons to the source logits.
        delayed = captured["delayed"]
        config = model.generation_config
        _, pattern = model.decoder.build_delay_pattern_mask(
            delayed[:, :1], config.bos_token_id, config.pad_token_id, delayed.shape[-1])
        keep = (pattern != config.bos_token_id) & (pattern != config.pad_token_id)
        aligned = delayed[keep].reshape(CODEBOOKS, -1)
        frames = torch.where((aligned < model.audio_encoder.config.codebook_size).all(dim=0))[0]
        codes = captured.get("codes", np.empty((CODEBOOKS, 0), np.int64))
        np.testing.assert_array_equal(codes, aligned[:, frames].numpy())
        np.savez(out / f"pair-{i}.npz", description=desc.input_ids.numpy(), mask=desc.attention_mask.numpy(),
                 prompt=speech.input_ids.numpy(), encoder=hidden.numpy(), codes=codes, frame_indices=frames.numpy(),
                 waveform=generated.sequences.flatten().cpu().numpy(), winners=top.indices[:, :, 0].numpy(),
                 runners=top.indices[:, :, 1].numpy(), margins=(top.values[:, :, 0]-top.values[:, :, 1]).numpy())
        print(f"reference {i}: {codes.shape}", flush=True)


if __name__ == "__main__":
    capture(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4],
            int(sys.argv[5]) if len(sys.argv) > 5 else MAX_LENGTH)

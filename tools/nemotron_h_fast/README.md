# Faster files of the large Nemotron 3 and 3.5 models for the GPU of a Mac

`nemotron_h_fast.py` takes a finished `.litertlm` file of a Nemotron 3 or 3.5 model with a mixture of experts and writes a second one: the same weights, another graph (the list of calculation steps). On the GPU of an Apple M5 Max, Nemotron 3.5 Lightning 30B-A3B then wrote its replies 1.29 times as fast ([how it was timed](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B#the-mac-file)).

**For two models you do not need the script.** Their faster file is on Hugging Face:

- [NVIDIA-Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B): `nemotron35_lightning_30b_a3b_mixed_int4_ekv4096_mac_gpu.litertlm`
- [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B): `nemotron_labs_cascade3_30b_a3b_mixed_int4_ekv4096_gpu_v0210.litertlm`

## Run it

With [uv](https://docs.astral.sh/uv/), on a Mac with Apple silicon or on 64-bit Linux, and with room on the disk for a second file:

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/nemotron_h_fast
uv run nemotron_h_fast.py OLD.litertlm --look          # what the file is, its steps before and after; writes nothing
uv run nemotron_h_fast.py OLD.litertlm NEW.litertlm
```

`OLD.litertlm` stays as it is. The script knows one graph, the one of the files in the table below. It reads the sizes of the layers from the file, builds that graph once more and compares every tensor; a file that differs is refused, and nothing is written. The new file is first called `NEW.litertlm.part`. It gets its name when the script has read it again and found every byte of the weights unchanged.

The new file needs LiteRT-LM 0.21.0 or newer. An older one may not refuse it: 0.19.1 opened a two-layer cut of Cascade-3's faster file without an error and computed wrong word probabilities.

## The files it was tried on

| Model (litert-community) | Steps for each new token, before and after | Tried |
|---|---|---|
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B | 2,781 → 1,351 | the whole file; it is byte for byte the Mac file of the model's page. On an M5 Max that file wrote 108.0 tokens per second, the old one 83.9 |
| Nemotron-Labs-Cascade-3-30B-A3B | 2,781 → 1,351 | the whole file; it is the newer file of the model's page except for one note, the minimum version of LiteRT-LM (0.21.0). On an M5 Max the page's file wrote 108.2 tokens per second, the old one 84.2; on an M4 Max 95.4 and 74.0 |
| Nemotron-3-Nano-30B-A3B (four files) | 2,781 → 1,351 | the graph only, no file was written |
| NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-LiteRT-LM (two files) | 4,746 → 2,429 | the graph only, no file was written |
| Nemotron-3-Super-120B-A12B | 4,749 → 2,392 | the graph only, no file was written |

The script was run on Linux, not on a Mac. No new file of the last three models has been run: before you keep one, time it against the old file and ask it a few questions.

## What it changes

- A Mamba-2 layer carries two memories from token to token: the last three inputs of its convolution, and the state of its recurrence. The old graph writes both anew for every token. The new one updates them where they lie, with the operators `odml.short_conv_step` and `gated_delta_update`.
- An attention layer writes its cache where it lies (`odml.cache_update`) and reads it with one operator (`odml.sdpa_transposed`). With `--decode-attention products` two matrix products read it instead; that form has not been timed.
- The matrix in front of the recurrence is read in three parts, so that no step has to cut its result, and a norm is one operator (`odml.rms_norm`).

## What it is not for

- **A CPU, or a GPU that is not a Mac's:** take the old file there. In a short test on an x86 CPU a whole answer took longer with Cascade-3's faster file than with the old one, and no whole model was tried on another GPU.
- **Other Nemotron models:** the Nano models with 4B and 9B and the embedding models have another graph, and the script refuses them.

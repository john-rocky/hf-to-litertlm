# A faster `.tflite` file from a finished one

`faster.py` takes a finished `.tflite` file, such as a speech, embedding or image model for [LiteRT](https://github.com/google-ai-edge/LiteRT), and writes a second one that runs faster or takes less space on the disk. It starts from the file alone: no original model, no training code and no new export. It runs on Linux and on Macs with Apple silicon, with [uv](https://docs.astral.sh/uv/) or [Python 3.12 to 3.14](#without-uv). For a language model in a `.litertlm` file, use [tools/fast](../fast/README.md); for a text embedding model in one, use [`bundle`](#which-command-for-which-problem).

Many models take inputs of one length only. A short text is then filled up with padding and takes about as long as the longest one. These commands get the tool and a file to try, make a shorter form of it and put both forms into one file:

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/faster_tflite
uvx --from huggingface-hub==2.8.0 hf download litert-community/Matcha-TTS matcha_textenc_fp16.tflite --local-dir .
uv run faster.py cut matcha_textenc_fp16.tflite text_64.tflite 256=64
uv run faster.py join text.tflite 256=matcha_textenc_fp16.tflite 64=text_64.tflite
uv run faster.py time text.tflite
```

The file to try, 15 MB, is the part of the text-to-speech model Matcha-TTS that reads the text, up to 256 symbols. `cut` makes a form for 64 and compares the answers of both. `join` stores equal weights only once, so the new file takes 15.1 MB instead of 29.6. `time` times both forms and writes the times to a `.json` file. The tool never overwrites a file.

With a file of your own, start with `uv run faster.py look model.tflite`. It suggests `cut` commands. In a suggestion such as `256=128`, change 128 to the length that you need: symbols or tokens for text, samples or frames for sound. If `cut` refuses that length, try another one near it, such as a multiple of 8.

Your app then picks the form by its name, which LiteRT calls the signature. The inputs are those of the full form, cut to 64 entries. Here they are `x` and `mask`, made as [below](#inputs-of-your-own):

```python
from ai_edge_litert.interpreter import Interpreter

run = Interpreter(model_path="text.tflite").get_signature_runner("64")
answers = run(args_0=x[:, :64], args_1=mask[:, :, :64])
```

## How much faster

Medians on a Mac with an M4 Max (two threads on the CPU):

| Model | Commands | Runs on | Before | After |
|---|---|---|---|---|
| [Matcha-TTS](https://huggingface.co/litert-community/Matcha-TTS), from the symbols to the sound, six sentences of 1 to 5 seconds | `mean`, `norm`, `lift`, `cut`, `join` | GPU, 16-bit floats | 148 to 150 ms with one part on the CPU, 86 to 88 ms with that part in 32-bit floats | 39 to 79 ms |
| Its first part, which reads the text | `cut 256=64` | CPU | 5.5 ms | 2.0 ms |
| [sopro-v2-turbo](https://huggingface.co/litert-community/sopro-v2-turbo), text to speech: one step of `sopro_ar_merged_r6_int8`, with room for about 5 seconds of speech instead of 30 | `cut 1024=384 --signature step` | CPU | 5.5 ms | 2.7 ms |

One part of Matcha-TTS gives wrong answers in 16-bit floats on the GPU, so "before" runs it in another way. `mean` and `norm` repair it: in nine test calls, its error against the CPU was below 1 %. Before and after, the speech recognizer Whisper small.en gets all 52 words of the six sentences right. That part of Matcha-TTS also averages over the padding, so its shorter forms answer differently from the full one. We also ran the original PyTorch model on the five sentences that used a shorter form: padded to that length, its answer was closer to the one with almost no padding than when it was padded to the full length.

Time the forms on your device, because not every one gains: on the GPU of this Mac, the short form of the first part is hardly faster than the full one.

## Which command for which problem

`look model.tflite` prints which of these commands may help.

**Short inputs take as long as long ones.** `cut OLD NEW 256=64` makes the shorter form, `join NEW NAME=FILE ...` puts several forms into one file, and `pick FILE 60` prints the name of the shortest form that holds 60 entries. If a model is published as one file for each length, `join` alone helps: the four `_fp16` files of [hs-embed-1](https://huggingface.co/litert-community/hs-embed-1) (64, 128, 256 and 512 tokens) take 899 MB, and the joined file takes 228 MB. On the CPU of the Mac above, its form for 64 tokens takes 2.8 ms and the one for 512 takes 17.8 ms.

**A text embedding model in a `.litertlm` file.** `bundle OLD NEW --lengths 16,32 --model-type text_encoder` adds the shorter forms inside the file and leaves the other parts as they are. LiteRT-LM 0.21.0 then uses the shortest form that fits, without a change in the app.

**Wrong answers on a GPU, right ones on a CPU.** `check FILE FILE --backend gpu16` compares a file on your GPU with itself on the CPU. GPUs often compute in 16-bit floats, which end at 65,504. `look model.tflite --inputs cases/` runs your inputs on the CPU and names the steps with larger numbers. Two commands mend the usual ones: `mean` for averages that are written as a large sum, and `norm` for normalizations that square large numbers. If a model needs both, run `mean` first. On Apple GPUs, some matrix products with 37 to 40 output columns come out wrong, in 32-bit floats too ([LiteRT issue 9661](https://github.com/google-ai-edge/LiteRT/issues/9661)). `look` and `cut` name them, and `split` computes them in two halves.

**A smaller file, or a faster one on a CPU.** `half` stores 32-bit weights in 16 bits, and `int8` in 8 bits. `int8` changes only the dense layers unless you name others with `--ops FULLY_CONNECTED,CONV_2D`. The answers can change, so compare them.

**Matrix products that miss a fast path.** `fc` turns a product with fixed weights into a dense layer, which a CPU can also run in 16 bits. `lift` adds a fourth dimension to products that have three. Try it if `look` or `check` shows that your GPU leaves steps to the CPU.

## Before you use the new file

- `cut` compares the two forms on random inputs, once with the shorter form full and once with a quarter of it empty. The empty rest is filled with zeros, except in masks, and the answers for it do not count. If the random inputs show no length up to which both agree, the new file gets `.unchecked` into its name. Then run `cut` again with [inputs of your own](#inputs-of-your-own).
- `cut` refuses many files and says why, for example when trained weights lie along the length. Of the 156 files from our own model pages that we tried, 64 got a shorter form that passed.
- A model that averages over the padding, as in Matcha-TTS above, answers differently in a shorter form. Then compare both forms with the original model.
- Some models look past the end of the input, for example with convolutions, so a short form can be right only until it is nearly full. `cut` then looks for the limit. For a form of 128 of the last part of Matcha-TTS it prints `USE IT UP TO 121 REAL ENTRIES`. Give the form that number as its name in `join`, so that `pick` uses it as the limit.
- `check OLD NEW` compares two files with the same shapes: the new one on a CPU, or with `--backend gpu16` on your GPU, against the old one on the CPU. It runs where the tool runs, so for a phone, test the new file in the app itself. Always try the whole app: a small difference can turn a close decision or grow in the next part.
- A file with more forms takes longer to open: the three joined files of Matcha-TTS took 2.2 seconds together on the GPU, the published ones 1.1 and 0.3 in the two "before" runs, each measured once.

## Inputs of your own

If an input has the old length on two axes, `cut` stops and tells you to use `--axis`. Name the axes of every input that holds the length, counted from 0: `--axis args_0:1 args_1:2`.

`norm` and the limits in `look` need real inputs, and `cut` is surer with them. Save each as an NPZ file, with the input names that `look` prints. For `cut`, fill each input up to the old length as your app does, and add `valid`, the number of real entries, to compare only up to there. An output that grows in proportion to the input, such as the sound samples of a vocoder, is compared up to the same moment.

```python
import numpy as np

x = np.zeros((1, 256, 192), np.float32)
x[0, :41] = np.random.default_rng(0).normal(0, 0.2, (41, 192))  # your 41 symbols here
mask = np.zeros((1, 1, 256), np.float32)
mask[0, 0, :41] = 1
np.savez("case.npz", args_0=x, args_1=mask, valid=41)
```

Then add `--inputs case.npz` to the command, or a folder of such files. For a file with several signatures, choose one with `--signature` in `cut` or as `FILE:NAME` in `check` and `time`.

## All commands

| | |
|---|---|
| `look FILE` | inputs, operators, weights, and what may help. With `--inputs`: which steps go over the limit of 16-bit floats |
| `cut OLD NEW 256=64` | a shorter form |
| `join NEW NAME=FILE ...` | several forms in one file; equal weights are stored once |
| `pick FILE LENGTH` | the name of the shortest form that fits, if the forms are named after their lengths |
| `bundle OLD NEW --lengths 16,32` | shorter forms inside a `.litertlm` file; `--model-type` names the part to change |
| `mean OLD NEW` | averages without the large sum |
| `norm OLD NEW --inputs DIR` | normalizations scaled so that your inputs stay inside 16-bit floats |
| `split OLD NEW` | matrix products in two halves, for Apple GPUs |
| `half OLD NEW`, `int8 OLD NEW` | smaller weights |
| `fc OLD NEW`, `lift OLD NEW` | matrix products in another form |
| `check OLD NEW` | compares the answers. At 60 dB, the limit, the error as a whole is a thousandth of the answer. In 16-bit floats (`--backend cpu16` or `gpu16`) the limit is 30 dB, about 3 %. `--min-db` sets another one |
| `time FILE ...` | times all forms in turn; `--backend cpu`, `cpu16`, `gpu16` or `gpu32`; `--output` names the `.json` file |

| Exit code | |
|---|---|
| 0 | done |
| 1 | the answers differ by more than the limit, or random inputs did not decide it. `cut` puts `.failed` or `.unchecked` into the name of the new file |
| 2 | a file or an argument can not be used, or this command can not change the model. No model is written |
| 130 | stopped with Ctrl-C |

## Without uv

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python faster.py look matcha_textenc_fp16.tflite
```

Python 3.13 and 3.14 work too. To run the tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest tests`.

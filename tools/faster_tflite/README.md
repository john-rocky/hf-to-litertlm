# A faster `.tflite` file from a finished one

`faster.py` takes a finished `.tflite` file, such as a speech, embedding or image model for [LiteRT](https://github.com/google-ai-edge/LiteRT), and looks for a second one that runs faster, takes less space on the disk, or gives right answers where the first one does not. It starts from the file alone: no original model, no training code and no new export. It runs on Linux and on Macs with Apple silicon, with [uv](https://docs.astral.sh/uv/) or [Python 3.12 to 3.14](#without-uv). For a language model in a `.litertlm` file, use [tools/fast](../fast/README.md); for a text embedding model in one, use [`bundle`](#which-command-for-which-problem).

These commands get the tool and a file to try, and let `auto` look for a faster one:

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/faster_tflite
uvx --from huggingface-hub==2.8.0 hf download litert-community/Matcha-TTS matcha_textenc_fp16.tflite --local-dir .
uv run faster.py auto matcha_textenc_fp16.tflite --out trial
```

The file to try, 15 MB, is the part of the text-to-speech model Matcha-TTS that reads the text. It takes inputs of one length only, 256 symbols, so a short text is filled up with padding and takes as long as the longest one. `auto` makes shorter forms of it, for up to 128, 64, 32 and 16 symbols, compares their answers with the full one and times them. On our Mac, `trial/matcha_textenc_fp16.new.tflite` was there after 20 to 30 seconds, with the full form and all four shorter ones. On a busy computer, `auto` can leave one out, because it keeps a form only if that saves at least 15 % of the time of the next longer one. Equal weights are stored only once, so it takes about 16 MB.

Your app then picks a form by its name, which LiteRT calls the signature. The table at the end of `auto` lists them. The inputs are those of the full form, cut to the shape of the chosen one, here the length in its name. In the code they are `x` and `mask`, made as [below](#inputs-of-your-own):

```python
from ai_edge_litert.interpreter import Interpreter

model = Interpreter(model_path="trial/matcha_textenc_fp16.new.tflite")
n = min(int(name) for name in model.get_signature_list() if int(name) >= 41)  # 41 symbols in this text
answers = model.get_signature_runner(str(n))(args_0=x[:, :n], args_1=mask[:, :, :n])
```

## Your own model

```sh
uv run faster.py auto model.tflite --out my-trial
```

With your own inputs and the right backend, it finds more:

- `--backend gpu16` says where the file will run: `cpu` (the default), `cpu16`, `gpu32` or `gpu16`. The number is the size of the floats that the device computes with; for a phone's GPU, start with `gpu16`. For `cpu16`, the new file also needs a mark, and `auto` prints the command that sets it. On a computer without an ARM CPU, `auto` checks the answers for `cpu16` in a simulation, and the times are those of that computer. `auto` runs the file on the machine it is started on, which needs a GPU for `gpu32` and `gpu16`.
- `--inputs cases/` names [inputs of your own](#inputs-of-your-own), a file or a folder. Those whose names begin with `held` are kept back: the repairs do not see them, but every change is checked on them too, a shorter form on those that fit into it. Without inputs, `auto` uses random numbers, skips the repairs that need to see real ones, and can not decide every case.
- `--out` names the folder for the new file. The tool never overwrites a file.

If the answers on that backend differ from those of the original on the CPU, `auto` first tries to repair them, and stops if it can not. Then it tries one change after the other and keeps those that save time or space while the answers still agree. Last come the shorter forms, each usually half as long as the one before. If the file has several signatures already, a shorter form is called `NAME-256-64`. After 30 minutes (`--minutes`), `auto` finishes the step it is in, checks what it has found and writes it.

The last line says what the new file, `my-trial/model.new.tflite`, gained. If nothing helped, there is no new file, and you keep the old one. `my-trial/report.md` lists every change with its times and closeness, and the commands that build the same file again. `int8` is only shown there, never used, because it changes the answers.

## How much faster

Medians on a Mac with an M4 Max and LiteRT 2.5.0 (two threads on the CPU unless the row says four):

| Model | Commands | Runs on | Before | After |
|---|---|---|---|---|
| [Matcha-TTS](https://huggingface.co/litert-community/Matcha-TTS), from the symbols to the sound, six sentences of 1 to 5 seconds | `mean`, `norm`, `lift`, `cut`, `join` | GPU, 16-bit floats | 148 to 150 ms with one part on the CPU, 86 to 88 ms with that part in 32-bit floats | 39 to 79 ms |
| Matcha-TTS, the same six sentences | the same five, then `cpu16` | CPU, four threads | 328 to 339 ms | 87 to 255 ms |
| Its first part, which reads the text | `cut 256=64` | CPU | 5.5 ms | 2.0 ms |
| [sopro-v2-turbo](https://huggingface.co/litert-community/sopro-v2-turbo), text to speech: one step of `sopro_ar_merged_r6_int8`, with room for about 5 seconds of speech instead of 30 | `cut 1024=384 --signature step` | CPU | 5.5 ms | 2.7 ms |
| Another of its files, `sopro_acoustic_velocity_r6_wfp16` | `cut 2048=1408` | GPU, 16-bit floats | 24.4 ms | 13.6 ms |

One part of Matcha-TTS gives wrong answers in 16-bit floats on the GPU, so "before" runs it in another way. `mean` and `norm` repair it: in nine test calls, its error against the CPU was below 1 %. Before and after, the speech recognizer Whisper small.en gets all 52 words of the six sentences right. That part of Matcha-TTS also averages over the padding, so its shorter forms answer differently from the full one. We also ran the original PyTorch model on the five sentences that used a shorter form: padded to that length, its answer was closer to the one with almost no padding than when it was padded to the full length.

Time the forms on your device, because not every one gains: on the GPU of this Mac, the short form of the first part is hardly faster than the full one.

### Right answers in 16-bit floats

The answers of the same Mac's GPU before and after `fit16`, compared with those of the original on the CPU, on inputs that the repair had not seen. At 60 dB, the error as a whole is a thousandth of the answer, at 40 dB a hundredth, and at 0 dB it is as large as the answer. The tool's limit for 16-bit floats is 30 dB, about 3 %. For the two LFM2.5 files, the CPU ran a copy with 32-bit weights, because with their 8-bit weights it also rounds the numbers in between to 8 bits:

| Model | Before | After |
|---|---|---|
| [CLIPSeg](https://huggingface.co/litert-community/CLIPSeg-rd64-LiteRT), decoder | 2.5 to 12.1 dB | 54.8 to 60.7 dB |
| [EMA-Lightning](https://huggingface.co/litert-community/EMA-Lightning-LiteRT), text part, second output | −49.8 to 3.8 dB | 56.6 to 57.9 dB |
| [GLiNER2.5-Small](https://huggingface.co/litert-community/GLiNER2.5-Small-LiteRT), file for 128 tokens | answers infinite or NaN | 54.6 to 108.4 dB |
| [LFM2.5-Embedding-350M](https://huggingface.co/litert-community/LFM2.5-Embedding-350M), four lengths | answers infinite or NaN | 36.6 to 42.5 dB |
| [LFM2.5-Encoder-230M](https://huggingface.co/litert-community/LFM2.5-Encoder-230M), `encode` in four lengths | 0.0 dB | 30.2 to 36.6 dB |

## Which command for which problem

`auto` tries those that fit your backend, except `bundle` and `pick`. Each command looks for a few known patterns and says so if a file has none. By hand, start with `look model.tflite`, which prints which of them may help.

**Short inputs take as long as long ones.** `cut OLD NEW 256=128,64` writes one file with the old form and shorter ones for 128 and 64 entries, and `pick FILE 60` prints the name of the shortest form that holds 60 entries:

```sh
uv run faster.py cut matcha_textenc_fp16.tflite text.tflite 256=128,64
uv run faster.py time text.tflite
```

An entry is a symbol or token for text, a sample or frame for sound. If `cut` refuses a length, try another one near it, such as a multiple of 8. Each form is named after the length up to which it is right, here `256`, `128` and `64`. With one new length, as in `256=64`, the new file holds only the shorter form; `join NEW 256=OLD 64=SHORT` puts both into one. `256=64 32=16` shortens two lengths at once, and `--forms forms.json` takes other combinations, such as `{"short": {"256": 64, "32": 16}}`. If a model is published as one file for each length, `join` alone helps: the four `_fp16` files of [hs-embed-1](https://huggingface.co/litert-community/hs-embed-1) (64, 128, 256 and 512 tokens) take 899 MB, and the joined file takes 228 MB. On the CPU of the Mac above, its form for 64 tokens takes 2.8 ms and the one for 512 takes 17.8 ms.

**A text embedding model in a `.litertlm` file.** `bundle OLD NEW --lengths 16,32 --model-type text_encoder` adds the shorter forms inside the file and leaves the other parts as they are. LiteRT-LM 0.21.0 then uses the shortest form that fits, without a change in the app.

**Wrong answers on a GPU, right ones on a CPU.** GPUs often compute in 16-bit floats, which end at 65,504. `check FILE FILE --backend gpu16` compares a file on your GPU with itself on the CPU, and `look model.tflite --inputs cases/` names the steps with larger numbers. `fit16 OLD NEW --inputs cases/` then scales the numbers down before those steps and up again behind them, by powers of two, so that the answers in 32-bit floats stay the same (to within 0.1 % if it has to replace the huge numbers of a mask). Keep some of your inputs back and name them with `--check-inputs`: they show whether the repair also holds on inputs it has not seen. `fit16` keeps the scale of the inputs and outputs of the file. If a number there is already too large, [repair the files together](#several-files-that-feed-each-other). Three commands mend one kind of place each: `mean` for averages that are written as a large sum, `norm` for normalizations that square large numbers (run `mean` first), and `split` for matrix products with 37 to 40 output columns, some of which Apple GPUs get wrong in 32-bit floats too ([LiteRT issue 9661](https://github.com/google-ai-edge/LiteRT/issues/9661)).

**Attention and normalization in many small steps on a GPU.** `fuse` replaces the steps of a transformer that the GPU can compute as one. It prints how many places it found. It leaves out attention over more than 2,048 entries, where 16-bit floats on a GPU can lose accuracy; `--max-keys` sets another limit. Inside a `.litertlm` file, the new steps need LiteRT-LM 0.19.0 or newer on a GPU: older versions can give wrong answers without an error. The gain depends on the model, so time both files: with `--parts layernorm`, a part of sopro-v2-turbo went from 24.2 to 23.1 ms on the GPU of the Mac above. `--parts layernorm,attention` chooses what to replace; the default is `qkv,attention`.

**Upsampling on a CPU.** Speech decoders and image models often grow their output with `TRANSPOSE_CONV`, which is slow on a CPU. `deconv` writes the same arithmetic as `CONV_2D` and steps that only move numbers.

**16-bit floats on a phone's CPU.** `cpu16 OLD NEW --inputs cases/` marks the file, so that LiteRT computes in 16-bit floats on ARM CPUs that can. The app stays as it is, but it must not use a weight cache (see "Several forms take too much memory"). Some things go wrong there without a warning, above all two: numbers below 0.00006 become zero, and a reciprocal square root comes out 1.5 times too large when its input is 16,384 or more. So the command measures your inputs, scales small numbers up, sends you to `fit16` for the large ones, and writes no file if an answer still differs by more than about 3 %. It refuses a file with weights of 8 bits or less, such as one made by `int8`: with both, LiteRT 2.5.0 can give wrong answers on an ARM CPU, and they can change from run to run. Without `--inputs` it only sets the mark and tries random numbers; if they do not decide it, the new file gets `.unchecked` into its name. On a computer without such a CPU it simulates the rounding, so check the file on the phone too, and time it: not every model gains.

**A smaller file, or a faster one on a CPU.** `half` stores 32-bit weights in 16 bits, and `int8` in 8 bits. `int8` changes only the dense layers unless you name others with `--ops FULLY_CONNECTED,CONV_2D`. The answers can change, so compare them. `int8 OLD NEW --inputs cases/ --min-db 40` does that itself: it changes only so many layers that the answers to your inputs stay at 40 dB or more.

**Matrix products that miss a fast path.** `fc` turns a product with fixed weights into a dense layer, which a CPU can also run in 16 bits. `lift` adds a fourth dimension to products that have three. Try it if `look` or `check` shows that your GPU leaves steps to the CPU.

**Several forms take too much memory.** LiteRT normally keeps one copy of the weights for each form. `time FILE --share` compares that with one copy for all: the memory, the time to open the file and the time of a call. On the GPU of the Mac above, the four forms of the last part of Matcha-TTS took 512 instead of 672 MB and opened in 0.36 instead of 0.71 seconds, and their calls became 1 to 4 % slower. The five forms of a part of sopro-v2-turbo took 737 instead of 1,165 MB, but their calls became 20 to 31 % slower. In your app, one copy is an option of LiteRT: `GpuOptions(constant_tensor_sharing=True)` in Python, `CompiledModel.GpuOptions(constantTensorSharing = true)` in Kotlin. On the CPU, a weight cache file does the same (`xnnpack_weight_cache_path` in `CpuOptions`), but not in 16-bit floats: LiteRT 2.5.0 ends the whole app if an ARM CPU opens a file marked by `cpu16` with such a cache.

## Before you use the new file

- `cut` compares the two forms on random inputs, once with the shorter form full and once with a quarter of it empty. The empty rest is filled with zeros, except in masks, and the answers for it do not count. If the random inputs show no length up to which both agree, the new file gets `.unchecked` into its name. Then run `cut` again with [inputs of your own](#inputs-of-your-own).
- `cut` refuses many files and says why, for example when trained weights lie along the length. Of the 156 files from our own model pages that we tried at half their length, 64 got a shorter form that passed.
- A model that averages over the padding, as one part of Matcha-TTS does (see above), answers differently in a shorter form. `auto` then leaves that form out and prints the command that makes it. Compare both forms with the original model.
- Some models look past the end of the input, for example with convolutions, so a short form can be right only until it is nearly full. `cut` looks for that limit by repeating the entries of your longest input that agrees, or with random inputs if you give none. For a form of 128 of the last part of Matcha-TTS it prints `USE IT UP TO 121 REAL ENTRIES`. Give the form that number as its name in `join`, so that `pick` uses it as the limit; its inputs still hold 128. `auto`, and `cut` with several lengths, give the name by themselves.
- `check OLD NEW` compares two files with the same shapes: the new one on a CPU, or with `--backend gpu16` on your GPU, against the old one on the CPU. It runs where the tool runs, so for a phone, test the new file in the app itself. Always try the whole app: a small difference can turn a close decision or grow in the next part.
- A file with more forms takes longer to open: the three joined files of Matcha-TTS took 2.2 seconds together on the GPU, the old ones 1.1 and 0.3 in the two "before" runs, each measured once.

## Inputs of your own

`fit16`, `norm` and the limits in `look` need real inputs, and `auto`, `cut` and `cpu16` are surer with them. Save each as an NPZ file, with the input names that `look` prints. For shorter forms, fill each input up to the old length as your app does, and add `valid`, the number of real entries, to compare only up to there. An output that grows in proportion to the input, such as the sound samples of a vocoder, is compared up to the same moment. With two lengths at once, `valid` counts the first one in the command.

```python
import numpy as np

x = np.zeros((1, 256, 192), np.float32)
x[0, :41] = np.random.default_rng(0).normal(0, 0.2, (41, 192))  # your 41 symbols here
mask = np.zeros((1, 1, 256), np.float32)
mask[0, 0, :41] = 1
np.savez("case.npz", args_0=x, args_1=mask, valid=41)
```

Then add `--inputs case.npz` to the command, or a folder of such files. For a file with several signatures, put the signature before the input name, as in `64/x`, or choose one with `--signature` in `cut` and as `FILE:NAME` in `check` and `time`.

If an input has the old length on two axes, `cut` stops and tells you to use `--axis`. Name the axes of every input that holds the length, counted from 0: `--axis args_0:1 args_1:2`.

## Several files that feed each other

`fit16` keeps the scale of a file's inputs and outputs. The limit for a number that one file hands to the next is 16,376, a quarter of 65,504, so that numbers four times as large as yours still fit. If yours is already larger, repair the files of the model in one call:

```sh
uv run faster.py fit16 A.tflite B.tflite --links links.json --inputs-dir cases/ --out-dir fitted/
```

`links.json` says which output goes into which input: `[["A.tflite", "y", "B.tflite", "x"]]` hands `y` of `A` to `x` of `B`. `cases/A/` and `cases/B/` hold inputs of each file, one NPZ per call, with the same names in both. Use the new files only together, because the numbers that they hand over are scaled. A whole number that one file hands to the next, such as a token, has to stay the same, unless you allow the output `ids` to change with `--allow-linked-difference A.tflite/ids`. A file that needs no change is not written again. If an input or output of the whole model is too large, add `--print-scales`: then `fit16` may scale those too, and prints the factors that your app has to apply. This also works for one file, without `--links`.

## When 16 bits still give wrong answers

`check OLD NEW --tap --inputs cases/` runs both files on the CPU, the new one in 16-bit floats, and prints the first steps whose numbers are infinite, or far from those of the old file. `fit16` and `cpu16` can not mend everything: where many small rounding errors add up, use `gpu32` or `cpu`.

## All commands

| | |
|---|---|
| `auto FILE --out DIR` | tries the commands below, checks and times each change, and writes the best file. `--backend`, `--inputs`, `--minutes`; `--check-inputs` for inputs that the repairs must not see; `--shortest 32` ends the shorter forms there |
| `look FILE` | inputs, operators, weights, and what may help. With `--inputs`: which steps go over the limit of 16-bit floats. With `--operators`: every step |
| `cut OLD NEW 256=128,64` | shorter forms in one file with the old one |
| `join NEW NAME=FILE ...` | several forms in one file; equal weights are stored once |
| `pick FILE LENGTH` | the name of the shortest form that fits, if the forms are named after their lengths. If not, add the lengths in the order of the file: `--lengths 256,64` |
| `bundle OLD NEW --lengths 16,32` | shorter forms inside a `.litertlm` file; `--model-type` names the part to change |
| `fit16 OLD NEW --inputs DIR` | numbers scaled across the whole graph so that your inputs stay inside 16-bit floats |
| `mean OLD NEW` | averages without the large sum |
| `norm OLD NEW --inputs DIR` | normalizations scaled so that your inputs stay inside 16-bit floats |
| `split OLD NEW` | matrix products in two halves, for Apple GPUs |
| `fuse OLD NEW` | steps of a transformer as one, for a GPU. `--parts` from `qkv`, `qkv-vnorm`, `attention`, `attention-flash`, `layernorm`, `glu`; `--merge-lora` folds LoRA weights into their layers |
| `deconv OLD NEW` | `TRANSPOSE_CONV` as `CONV_2D`, for a CPU. It leaves a place alone that would need more than 1.5 times the arithmetic, unless you add `--all` |
| `layout OLD NEW` | no `TRANSPOSE` back and forth between 1-D convolutions, for a CPU |
| `cpu16 OLD NEW --inputs DIR` | a file that ARM CPUs compute in 16-bit floats |
| `half OLD NEW`, `int8 OLD NEW` | smaller weights |
| `fc OLD NEW`, `lift OLD NEW` | matrix products in another form |
| `check OLD NEW` | compares the answers. At 60 dB, the limit, the error as a whole is a thousandth of the answer. In 16-bit floats (`--backend cpu16` or `gpu16`, or a file with the mark of `cpu16` on an ARM CPU) the limit is 30 dB, about 3 %. `--min-db` sets another one |
| `time FILE ...` | times all forms in turn; `--backend cpu`, `cpu16`, `gpu16` or `gpu32`; `--threads 4` for the CPU; `--share` also compares one copy of the weights with one for each form; `--output` names the `.json` file |

| Exit code | |
|---|---|
| 0 | done |
| 1 | the answers differ by more than the limit, or random inputs did not decide it. Only `cut` and `cpu16` still write a model then, and put `.unchecked` into its name, or `.failed` if `cut` saw the difference on your inputs |
| 2 | a file or an argument can not be used, or this command can not change the model so that its answers hold. No model is written |
| 130 | stopped with Ctrl-C |

## Without uv

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python faster.py look matcha_textenc_fp16.tflite
```

Python 3.13 and 3.14 work too. To run the tests: `.venv/bin/pip install pytest && .venv/bin/python -m pytest tests`.

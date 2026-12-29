---
name: faster-tflite
description: Make a finished .tflite model faster or smaller, or repair its wrong answers on a GPU, with tools/faster_tflite and inputs of the app, without converting the model again, and bring the new file into the app that uses it. Use when a .tflite model in an app is slow, when a short input takes as long as a long one, when the answers are wrong, infinite or NaN on the GPU or in fp16 but right on the CPU, or when the file is too large. For a language model in a .litertlm file, use tools/fast instead.
---

# A faster .tflite file in an app

The work is done when all three hold:

1. **The answers agree.** On real inputs that no repair has seen, the new file on the backend of the app answers like the old one on a CPU: `auto` had such inputs (step 2) and wrote the file with exit code 0, or `check` exited with 0 on them. The limit of both is 60 dB on `cpu` and `gpu32` (the error as a whole is a thousandth of the answer) and 30 dB on `gpu16` (about 3 %).
2. **The app uses it.** If the file has several forms, the app picks one by the length of the input, and it has run on the device. A form is the model for one input length; LiteRT calls it a signature.
3. **It is better there.** Both files were timed on the device. The new one stays only if it is faster or smaller, or right where the old one was wrong.

The model is not converted again, but reliable results need inputs of the app (step 2). The [README of the tool](../../tools/faster_tflite/README.md) explains every command. Run the commands from the root of this repository, on Linux or a Mac with Apple silicon, with [uv](https://docs.astral.sh/uv/). They use a public file, the part of the text-to-speech model Matcha-TTS that reads the text. Put your model and your folder in its place.

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm
uvx --from huggingface-hub==2.8.0 hf download litert-community/Matcha-TTS matcha_textenc_fp16.tflite --local-dir ~/tflite-work
```

**1. Find three facts in the code of the app**, before you run the tool on its model:

- **Where the model runs.** On a CPU, `--backend` is `cpu`. On a GPU it is `gpu16`, or `gpu32` if the app sets 32-bit floats (`Precision.FP32` in Kotlin, `enforce_f32=True` in Python). Note a weight cache too (`xnnPackWeightCachePath` in Kotlin, `xnnpack_weight_cache_path` in Python): it rules out `cpu16`.
- **How the inputs are made:** the preprocessing, what fills up a short input, and which axis holds the length.
- **How long typical inputs are.** Shorter forms help where much of the input is padding.

**2. Save real inputs.** Run the app's own preprocessing and save the inputs of each call as an NPZ file, filled up as in the app ([format](../../tools/faster_tflite/README.md#inputs-of-your-own)). Without recorded data, typical texts, sounds or images of your own count as real once they have gone through that preprocessing. The `look` command of step 3, without `--inputs`, prints the names, types and shapes of the inputs. The random numbers in this example only make the commands run:

```sh
mkdir -p ~/tflite-work/cases
uv run --no-project --python 3.12 --with numpy==2.5.5 python - ~/tflite-work/cases <<'EOF'
import sys, numpy as np
for name in "a-41", "b-57", "c-200", "held-15", "held-31", "held-62", "held-125", "held-250":
    n = int(name.split("-")[1])
    x, mask = np.zeros((1, 256, 192), np.float32), np.zeros((1, 1, 256), np.float32)
    x[0, :n] = np.random.default_rng(n).normal(0, 0.2, (n, 192))  # the app's numbers for n symbols
    mask[0, 0, :n] = 1
    np.savez(f"{sys.argv[1]}/{name}.npz", args_0=x, args_1=mask, valid=n)
EOF
```

- Files whose names begin with `held` are kept back: the repairs of `auto`, `fit16` and `norm` do not see them, but every change is checked on them. `cpu16` uses every input that it gets: give it only the others, then run `check --backend cpu16` on the held ones.
- `valid` is the number of real entries: all that the app's mask marks as real, special tokens and blanks included. Without it, the tool takes the padding for input.
- Cover every signature that the app calls, and the lengths it meets. `auto` usually makes each form half as long as the one before, so a model for 256 can get 128, 64, 32 and 16: add held inputs just under these lengths, such as 125, 62 and 31. Some models look past the end of the input, so a form can be wrong when it is nearly full. `auto` then offers it only up to the length that is right. Where your inputs leave the end of a form empty, it repeats the longest one to test the end.

**3. Run `look`, then `auto`.** With inputs, `look` also names the steps whose numbers are too large for 16-bit floats. `auto` runs the model on your computer, so `gpu16` and `gpu32` need a GPU there. Give every run a new `--out` folder.

```sh
uv run tools/faster_tflite/faster.py look ~/tflite-work/matcha_textenc_fp16.tflite --inputs ~/tflite-work/cases
uv run tools/faster_tflite/faster.py auto ~/tflite-work/matcha_textenc_fp16.tflite --backend cpu --inputs ~/tflite-work/cases --out ~/tflite-work/trial
```

| Exit code | The last line begins | Next |
|---|---|---|
| 0 | `Wrote` | Step 5 |
| 0 | `The original is already the best` | There is no new file. Keep the old one, or try step 4. The times are those of your computer, so a phone can gain where it does not |
| 0 | `Time ran out` | It names the steps left, and the file if it saved one. Run again with more than 30 `--minutes` |
| 1 | `Could not confirm the answers` or `The original CPU answers were non-finite` | Non-finite: the old file gives infinite or NaN answers on the CPU too, so try other inputs. Otherwise `auto` can not repair the answers on this backend, or your computer has no GPU: step 4. If the line goes on with `The original agrees on gpu32`, the app can also use that; with `on cpu`, only the GPU is wrong or missing |
| 1 | `The last comparison failed` or `The last check failed` | No file was written. Keep the old one |

Exit code 2 comes with a message that names the file or argument to mend, or says why the command can not change this model. 130 means that the run was interrupted. After `Wrote`, read `report.md` in the `--out` folder. The table with `original ms` and `new ms` lists the forms by name, each with the time of one call. `(random)` behind a name means that none of your inputs fits that form: add one and run `auto` again before the app uses it.

**4. If that is not enough, go by the symptom.** The sections in quotes are parts of [Which command for which problem](../../tools/faster_tflite/README.md#which-command-for-which-problem).

| Symptom | Section of the README |
|---|---|
| No form of the length you need, or one file for each length | "Short inputs take as long as long ones" |
| Wrong, infinite or NaN answers on a GPU | "Wrong answers on a GPU, right ones on a CPU", then [When 16 bits still give wrong answers](../../tools/faster_tflite/README.md#when-16-bits-still-give-wrong-answers). For a model of several files: [Several files that feed each other](../../tools/faster_tflite/README.md#several-files-that-feed-each-other) |
| Too slow on the CPU of a phone | "16-bit floats on a phone's CPU" |
| The file is too large | "A smaller file, or a faster one on a CPU" |

`cut`, `join`, `fit16` and `check --tap` run without a GPU. Compare every file that you make by hand with the old one, by `check OLD NEW` with `--backend` and held `--inputs`. If the new file has several forms, name the full one, as in `NEW:256`. `cut` compares the shorter form itself; give it `--inputs` that fit the new length.

**5. Change the app.** Without shorter forms, only the file changes. With them, pick the shortest form that holds the input, cut the padding from the inputs to its shape, and expect shorter outputs where they grow with the length. For an input longer than the largest form, do what the app did before. `report.md` has the names: the full form can have a new one too, here `256`. In a file that had several signatures, those keep their names, and a shorter form is called `NAME-OLD-LIMIT`, for example `encode-256-64`. In Python:

```python
model = Interpreter(model_path=path)  # from ai_edge_litert.interpreter
form = min((name for name in model.get_signature_list() if int(name) >= real), key=int)  # real: symbols in use
runner = model.get_signature_runner(form)
n = runner.get_input_details()["args_0"]["shape"][1]  # 128 for a form called 121
answers = runner(args_0=x[:, :n], args_1=mask[:, :, :n])
answers = {name: a[..., :real] for name, a in answers.items()}  # shorter than before: keep the real entries
```

With `CompiledModel` in Python, `get_signature_index(name)` gives the number that `create_input_buffers`, `create_output_buffers` and `run_by_index` take. In Kotlin, with `CompiledModel` of LiteRT 2.5.0, the form is a string argument:

```kotlin
fun fit(n: Int, vararg forms: Int) = forms.first { it >= n }.toString()
val teForm = fit(symbols, 64, 256)  // symbols in use; instead of 64 and 256, the forms of your report.md, the shortest first
val teIn = textenc.createInputBuffers(teForm); val teOut = textenc.createOutputBuffers(teForm)
teIn[0].writeFloat(emb)    // [1, L, 192], filled up to L, the length of the form, no longer to 256
teIn[1].writeFloat(tmask)  // [1, 1, L], the same
textenc.run(teIn, teOut, teForm)  // then read teOut and close both: (teIn + teOut).forEach { it.close() }
```

In an input or output such as `[1, 80, L]`, the rows are `L` apart, no longer 256. The [Matcha-TTS page](https://huggingface.co/litert-community/Matcha-TTS#how-to-use) has the Kotlin code for three models that pick their forms this way.

**6. Check it on the device.** `auto` and `check` ran on your computer.

- Run the app on inputs of different lengths, at least one for each form, and compare with the old file. Where that one is wrong on the GPU, compare with the old file on the CPU. Compare what the app makes of the answers too, because a small difference can turn a close decision.
- Time both files, from writing the inputs to reading the outputs: a first call for each form that does not count, then the two files in turn, about 20 calls each, and the middle value. Compare the time to open them and the memory too, because more forms can cost both. If the memory is too much, see "Several forms take too much memory" under [Which command for which problem](../../tools/faster_tflite/README.md#which-command-for-which-problem).
- Keep the old file until all three conditions at the top hold. If you can not reach the device, tell your user which of them are open.

## What gives wrong answers or a crash

- **`cpu16` with a weight cache or with 8-bit weights.** On an ARM CPU, LiteRT 2.5.0 ends the whole app if it opens a file marked by `cpu16` with such a cache: take the cache out of the app first. With 8-bit weights, such as those of `int8`, the answers can be wrong and change from run to run: use `int8` or `cpu16`, not both.
- **`fuse` inside a `.litertlm` file.** On a GPU, LiteRT-LM older than 0.19.0 can give wrong answers without an error.
- **A form whose name is smaller than its shape.** The form `121` can have inputs for 128: pick it for up to 121 real entries, but fill its inputs up to 128. `look` on the new file prints the shapes.
- **A model that averages over the padding.** Its shorter forms answer differently, so `auto` stops at the first one and puts the `cut` command that makes it at the top of `report.md`. For a shorter one, change the new length and the file name in it, and leave out the inputs that no longer fit. `cut` compares with the old file, so it ends with exit code 1 and puts `.failed` into the name. The form can still be right: compare both forms with the original model. That comparison then stands in for condition 1 at the top.
- **Random inputs.** Without `--inputs`, `auto` takes them, skips the repairs that need real ones and can not decide every case. Never ship a file with `.unchecked` or `.failed` in its name, unless that comparison with the original model has shown it right.

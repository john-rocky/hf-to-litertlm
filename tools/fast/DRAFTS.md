# A draft model in the file, for faster replies

`draft` puts a small second model into a `.litertlm` file. The small model guesses the next few tokens (pieces of words), and the language model checks all of them in one step. Where the guesses are right, one step gives several tokens. This is called speculative decoding. LiteRT-LM 0.21.0 and later do it on a GPU.

With Qwen3.5-4B on an Apple M5 Max, replies to 14 tasks in English came 1.3 times as fast as from the same file without a draft model. Not every reply gains. Stories came a little slower, and short answers in seven other languages lost between 2 and 22 percent. For those, keep the file without a draft model.

| What the model writes | No draft model, tokens a second | Always drafts (times as fast) | `adaptive` (times as fast) |
|---|---|---|---|
| Calls of a tool | 152 | 1.75 | 1.57 |
| Facts pulled out of a text | 152 | 1.60 | 1.60 |
| Mathematics | 153 | 1.51 | 1.51 |
| Code | 153 | 1.34 | 1.34 |
| A change to some code | 153 | 1.30 | 1.30 |
| An answer out of a given text | 153 | 1.25 | 1.25 |
| A story or a letter | 153 | 0.97 | 0.97 |
| Short answers in English | 153 | 1.06 | 1.06 |
| Short answers in Spanish | 153 | 0.98 | 0.98 |
| Short answers in French, German, Japanese, Chinese and Korean | 152 to 153 | 0.83 to 0.87 | 0.79 to 0.87 |
| Short answers in Arabic | 153 | 0.78 | 0.78 |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, December 29, 2026. Two runs over 14 tasks and 24 short questions, up to 256 tokens a reply, timed from the first token on, the most likely token at each step, no thinking. The makers suggest temperature 0.7, top-p 0.8, top-k 20 and a presence penalty of 1.5. With the first three alone, the tasks came 1.2 times as fast, and stories and the short answers 0.8 times.

The language model decides every token. In this example the counts held: of 1,000 short calculations, each asked in two wordings, the same 1,993 of 2,000 replies were right without drafts and with them, and of 300 word problems 277 and 282 (same Mac and version, December 30, 2026). The words can differ, because the numbers of a step for several tokens differ a little from those of a step for one.

## The commands

Run them in the folder `tools/fast` of the [README](README.md):

```sh
uvx --from huggingface-hub==2.8.0 hf download litert-community/Qwen3.5-4B Qwen3.5-4B_mixed_int4.litertlm --local-dir .
uv run fast.py file Qwen3.5-4B_mixed_int4.litertlm qwen-fast.litertlm --form activations.fp16 --gpu
uv run fast.py draft qwen-fast.litertlm Qwen/Qwen3.5-4B drafts.litertlm --gpu
uvx litert-lm@0.21.0 run drafts.litertlm --backend gpu --speculative-decoding adaptive --prompt "Write a Python function that parses one line of a CSV file."
```

The downloaded file asks the GPU to compute in 32-bit numbers, and `--form activations.fp16` changes that to 16-bit ones, which are faster on many GPUs. `look` and `draft` say when a file asks for 32 bits. Only a GPU shows what 16 bits do to the answers. With `--gpu`, the new file answers the test questions on yours, and both files score the same text there. Without it, the new name ends with `.unchecked.litertlm`.

`file` and `draft` check their work with a long calculation: together they took 1 hour 54 minutes and 17 GB of memory with 8 threads of an old, busy Linux server, without the GPU's part. `draft` downloads the draft layer and some rows of the token table, about 240 MB, and not the whole model. Only where a server cannot send parts of a file does it take the whole files that hold them.

With `adaptive`, LiteRT-LM is meant to draft only while it measures that this is faster. In our test it still drafted as often as with `on` in 36 of 38 replies, also where that was slower. With `on` it always drafts. Without the option it never does, and then the file with a draft model wrote 0.91 times as fast as the one without. In Python:

```python
import litert_lm

engine = litert_lm.Engine(
    "drafts.litertlm",
    backend=litert_lm.Backend.GPU(),
    speculative_decoding_config=litert_lm.SpeculativeDecodingConfig(
        mode=litert_lm.SpeculativeDecodingMode.ADAPTIVE
    ),
)
```

The model's page also has a newer file without a draft model, `Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm`. It wrote 165 tokens a second in the same test. Beside it, the file with a draft model was 1.2 times as fast in the 14 tasks and 0.8 times in the short answers. `draft` takes that file too, without `file` before it. We have not timed the result yet.

## Which draft models it takes

A draft model works with one language model, or with close relatives of it. `draft` takes these kinds, by their name on Hugging Face or from a folder:

- **The look-ahead layer of Qwen 3.5.** Its makers trained it with the model and left it in the original weights, as in the commands above. A model that somebody trained further from Qwen 3.5 can use the layer of its parent.
- **DFlash, DFlash 2 and DSpark models.** Look on Hugging Face for one that names your language model.

The layer of the example above is in [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0). With it, one step gave 2.3 tokens. A draft model can cost right answers. So count yours before others get the file:

```sh
uv run fast.py ask drafts.litertlm without.replies
uv run fast.py ask drafts.litertlm with.replies --drafts
uv run fast.py compare without.replies with.replies
```

[SMALLER.md](SMALLER.md#before-the-new-file-replaces-another) says what `compare` answers.

## When you share the file

Name both models and both licences beside the file: the terms of the draft model hold for the file as well. `draft` prints the licence that the draft model's page names, and writes it into the file's notes. If the page names none, ask its makers first.

## If something goes wrong

- **`draft` refuses the old file:** it takes files that this tool wrote, and some that others wrote. Run `file` first, and give `draft` the new file. If the refusal names a variable context, as with the MiniCPM5-2B file of the README, let `model` write the file from the original weights.
- **The new name ends with `.unchecked.litertlm`, or the last line says that no GPU has opened the file:** on the machine with the GPU, run the `test` command with `--gpu` that the tool printed. If it printed none, repeat your command with `--gpu` and a new output name.
- **A file whose name ends with `.litertlm.part`** is what an interrupted `file` or `draft` left, if no other run is writing it. Delete it, or choose another output name.
- **Replies got slower:** keep the file without a draft model, or try fewer drafts, for example `--drafts 2`. Stories and short answers in other languages than English gained nothing in our test.

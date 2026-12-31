# A draft model in the file, for faster replies

`draft` puts a small second model into a `.litertlm` file. The small model guesses the next few tokens (pieces of words), and the language model checks all of them in one step. Where the guesses are right, one step gives several tokens. This is called speculative decoding. LiteRT-LM 0.21.0 and later do it on a GPU.

With Qwen3.5-4B on an Apple M5 Max, replies to 14 tasks in English came 1.2 times as fast as from the fastest file of the model's page. Not every reply gains. Stories came 9 percent slower, and short answers in seven other languages lost between 9 and 27 percent. For those, keep the file without a draft model.

| What the model writes | The page's file, tokens a second | Always drafts (times as fast) | `adaptive` (times as fast) |
|---|---|---|---|
| Calls of a tool | 165 | 1.68 | 1.49 |
| Facts pulled out of a text | 165 | 1.47 | 1.47 |
| Mathematics | 165 | 1.45 | 1.45 |
| A change to some code | 165 | 1.29 | 1.29 |
| An answer out of a given text | 165 | 1.21 | 1.21 |
| Code | 165 | 1.17 | 1.17 |
| A story or a letter | 165 | 0.91 | 0.91 |
| Short answers in English | 165 | 1.01 | 1.01 |
| Short answers in Spanish | 165 | 0.91 | 0.91 |
| Short answers in French, German, Japanese, Chinese and Korean | 165 | 0.78 to 0.84 | 0.75 to 0.84 |
| Short answers in Arabic | 165 | 0.73 | 0.74 |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, December 30, 2026. Two runs over 14 tasks and 24 short questions, up to 256 tokens a reply, timed from the first token on, the most likely token at each step, no thinking. The makers suggest temperature 0.7, top-p 0.8, top-k 20 and a presence penalty of 1.5. With the first three alone, the tasks came 1.1 times as fast, and stories and the short answers 0.8 times.

## The commands

Run them in the folder `tools/fast` of the [README](README.md):

```sh
uvx --from huggingface-hub==2.8.0 hf download litert-community/Qwen3.5-4B Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm --local-dir .
uv run fast.py draft Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm Qwen/Qwen3.5-4B drafts.litertlm --gpu
uvx litert-lm@0.21.0 run drafts.litertlm --backend gpu --speculative-decoding adaptive --prompt "Write a Python function that parses one line of a CSV file."
```

This file has the GPU compute in 16-bit numbers. Some others ask for 32-bit ones, which are slower on many GPUs. `look` and `draft` say so, and `fast.py file OLD NEW --form activations.fp16` writes a file that asks for 16. Only a GPU shows what 16 bits do to the answers. With `--gpu`, `draft` lets the new file answer the test questions on yours, once with drafts and once without. Without it, the name of a file that only a GPU can run ends with `.unchecked.litertlm`.

`draft` checks its work with a long calculation: it took 50 minutes and 16 GB of memory with 8 threads of an old, busy Linux server, without the GPU's part. `draft` downloads the draft layer and some rows of the token table, about 240 MB, and not the whole model. Only where a server cannot send parts of a file does it take the whole files that hold them.

With `adaptive`, LiteRT-LM is meant to draft only while it measures that this is faster. In our test it still drafted as often as with `on` in 34 of 38 replies, also where that was slower. With `on` it always drafts. Without the option it never does, and then the file with a draft model wrote 0.90 times as fast as the one without. In Python:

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

## Right answers

The language model decides every token. With Qwen3.5-4B the counts held. Of 1,000 short calculations, 997 were right in one wording and 995 in another, the same with drafts, without them and with the page's file. Of the 1,319 word problems of [GSM8K](https://github.com/openai/grade-school-math), 1,217 were right with drafts and 1,216 without (NVIDIA RTX 5080 Laptop; a reply that was cut at 2,048 tokens counts as wrong). Of the first 300, the new file without drafts had 280 right and the page's file 282 (NVIDIA A100, as for the calculations; LiteRT-LM 0.21.0, December 31, 2026).

With drafts, a reply can have other words, because the numbers of a step for several tokens differ a little from those of a step for one.

## Which draft models it takes

A draft model works with one language model, or with close relatives of it. `draft` takes these kinds, by their name on Hugging Face or from a folder:

- **The look-ahead layer of Qwen 3.5.** Its makers trained it with the model and left it in the original weights, as in the commands above. A model that somebody trained further from Qwen 3.5 can use the layer of its parent.
- **DFlash, DFlash 2 and DSpark models.** Look on Hugging Face for one that names your language model.

Dory 2.0 runs some of its layers more than once for each token. Take a DFlash 2 model that was trained for the same number of passes. `draft` stops when the numbers do not fit, and warns when the draft model does not say how many passes it was made for. A search on Hugging Face on December 31, 2026 found no such model for Dory 2.0.

The layer of the example above is in [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0). With it, one step gave 2.7 tokens in the tasks and 1.8 in the short answers. A draft model can cost right answers. So count yours before others get the file:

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
- **Replies got slower:** keep the file without a draft model, or write a new one with fewer drafts: `draft OLD DRAFTER NEW --drafts 2`. Stories and short answers in other languages than English gained nothing in our test.

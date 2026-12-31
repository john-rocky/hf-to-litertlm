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

## Drafts from the chat itself

With the word `copy` in place of a draft model, the file guesses the next words from what already stands in the chat, and the model checks them. That suits an app that corrects texts, changes code or quotes from a page. It does not suit free talk:

```sh
uv run fast.py draft OLD.litertlm copy NEW.litertlm
```

| What the model writes | MiniCPM5-2B, always drafts (times as fast) | `adaptive` | Granite 4.2 8B, always drafts (times as fast) | `adaptive` |
|---|---|---|---|---|
| Corrections and changed code, 960 to 1,171 tokens long | 1.91 | 1.91 | 2.61 | 2.61 |
| Short corrections | 2.05 | 2.05 | 2.71 | 2.71 |
| Short changes to code | 1.82 | 1.82 | 2.47 | 2.47 |
| Quotations | 2.20 | 2.20 | 2.93 | 2.93 |
| JSON from a short text | 0.75 | 0.78 | 1.11 | 0.95 |
| Small sums | 0.83 | 0.83 | 1.01 | 0.98 |
| Translations and summaries | 0.69 | 0.76 | 0.91 | 0.93 |
| Free talk | 0.69 | 0.82 | 0.83 | 0.96 |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, December 30, 2026: both models in 4 bits, two runs over 27 questions in English, beside the file without drafts. Thinking was off, and the model took the likeliest token each time. Only the writing of the reply is timed. Two to eight of the 27 replies had other words than the ones without drafts. The memory stayed about the same (2.47 and 2.51 GB for MiniCPM5-2B).

By default the file guesses three tokens a step; `--drafts` changes that. It does not take models with a sliding window or files written with `--kv-cache int8`. In Python, choose the mode as shown above. Compare with `OFF` on your own prompts.

## When you share the file

Name both models and both licences beside the file: the terms of the draft model hold for the file as well. `draft` prints the licence that the draft model's page names, and writes it into the file's notes. If the page names none, ask its makers first.

## If something goes wrong

- **`draft` refuses the old file:** it takes files that this tool wrote, and some that others wrote. Run `file` first, and give `draft` the new file.
- **`cache     The draft graph fixes the context at 4,096 tokens.`:** many downloaded files take any length that you ask for, up to a limit. With drafts, prompt and reply share at most the fixed length that this message names.
- **The new name ends with `.unchecked.litertlm`, or the last line says that no GPU has opened the file:** on the machine with the GPU, run the `test` command with `--gpu` that the tool printed. If it printed none, repeat your command with `--gpu` and a new output name.
- **A file whose name ends with `.litertlm.part`** is what an interrupted `file` or `draft` left, if no other run is writing it. Delete it, or choose another output name.
- **Replies got slower:** keep the file without a draft model, or write a new one with fewer drafts: `draft OLD DRAFTER NEW --drafts 2`. Stories and short answers in other languages than English gained nothing in our test.

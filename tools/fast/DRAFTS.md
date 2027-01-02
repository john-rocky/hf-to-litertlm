# A draft model in the file, for faster replies

`draft` puts a small second model into a `.litertlm` file. The small model guesses the next few tokens (pieces of words), and the language model checks all of them in one step. Where the guesses are right, one step gives several tokens. This is called speculative decoding. LiteRT-LM 0.21.0 and later do it on a GPU.

If you start from the original model, `model` writes [a second file with drafts](README.md#from-the-original-model) by itself where it can. For a finished file, run this in the folder `tools/fast` of the [README](README.md), with your own file as `OLD.litertlm`:

```sh
uv run fast.py draft OLD.litertlm auto NEW.litertlm --gpu
uvx litert-lm@0.21.0 run NEW.litertlm --backend gpu --speculative-decoding adaptive --prompt "Write a Python function that parses one line of a CSV file."
```

`auto` looks on Hugging Face for [a draft model that fits](#find-a-draft-model). For Qwen 3.5, name the original model instead of `auto`. `--gpu` lets the new file answer the test questions on your GPU, with drafts and without. `OLD.litertlm` stays as it is. The checks take long: for Qwen3.5-4B, 50 minutes and 16 GB of memory with 8 threads of an old, busy Linux server, without the GPU's part.

## When it helps, and when not

Tool calls, facts out of a text, mathematics and code came faster in our tests. Stories gained little or got slower, and so did short answers. In seven languages other than English, short answers lost between 9 and 27 percent. For those, keep the file without a draft model.

| What the model writes | Qwen3.5-4B, always drafts | Qwen3.5-4B, `adaptive` | LFM2.5-2.6B, always drafts | LFM2.5-1.2B-Instruct, always drafts |
|---|---|---|---|---|
| All 14 tasks | 1.22 | 1.21 | 1.33 | 1.54 |
| Calls of a tool | 1.68 | 1.49 | 1.37 | 1.87 |
| Facts pulled out of a text | 1.47 | 1.47 | 1.65 | 2.05 |
| Mathematics | 1.45 | 1.45 | 1.30 | 1.86 |
| A change to some code | 1.29 | 1.29 | 1.28 | 1.73 |
| An answer out of a given text | 1.21 | 1.21 | 1.48 | 1.36 |
| Code | 1.17 | 1.17 | 1.34 | 1.49 |
| A story or a letter | 0.91 | 0.91 | 1.03 | 1.12 |
| Short answers in English | 1.01 | 1.01 | | |
| Short answers in Spanish | 0.91 | 0.91 | | |
| Short answers in French, German, Japanese, Chinese and Korean | 0.78 to 0.84 | 0.75 to 0.84 | | |
| Short answers in Arabic | 0.73 | 0.74 | | |

The numbers say how many times as fast the reply came as from the file without a draft model: 165 tokens a second with Qwen3.5-4B (the fastest file of the model's page), 271 with LFM2.5-2.6B in 4 bits, 369 with LFM2.5-1.2B-Instruct in 8 bits. The LFM2.5 files guess 6 tokens a step. An empty field was not measured.

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, December 30 and 31, 2026. Two runs over 14 tasks in English, and with Qwen3.5-4B 24 short questions, up to 256 tokens a reply, timed from the first token on, the most likely token at each step, no thinking. The makers of Qwen3.5-4B suggest temperature 0.7, top-p 0.8, top-k 20 and a presence penalty of 1.5. With the first three alone, its tasks came 1.1 times as fast, and stories and the short answers 0.8 times.

## How the files of the table were made

Qwen3.5-4B carries its own draft layer, in the original weights:

```sh
uvx --from huggingface-hub==2.8.0 hf download litert-community/Qwen3.5-4B Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm --local-dir .
uv run fast.py draft Qwen3.5-4B_mixed_int4_fp16_gpu_composite_v0200.litertlm Qwen/Qwen3.5-4B drafts.litertlm --gpu
```

For the LFM2.5 models, the makers publish DSpark draft models. This writes the file of LFM2.5-1.2B-Instruct:

```sh
uv run fast.py model LiquidAI/LFM2.5-1.2B-Instruct plain.litertlm --bits 8 --no-draft-file
uv run fast.py draft plain.litertlm LiquidAI/LFM2.5-1.2B-Instruct-DSpark lfm.litertlm --drafts 6 --gpu
```

The 4-bit file of LFM2.5-2.6B has [one scale for a whole row](SMALLER.md#one-scale-for-a-whole-row) and takes `LiquidAI/LFM2.5-2.6B-DSpark` in the same way.

## Turn the drafts on

With `on`, LiteRT-LM always drafts. With `adaptive`, it is meant to draft only while it measures that this is faster. In our test with Qwen3.5-4B it still drafted as often as with `on` in 34 of 38 replies, also where that was slower. Without the option it never drafts. A file with a draft model can then be slower than the one without: the three files of the table wrote 0.90 to 0.92 times as fast and that of Ornith-1.5-9B 0.89 times, but that of Spark-X2.6 4B 1.05 to 1.07 times. In Python:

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

## Does it cost right answers?

The language model decides every token. With drafts, a reply can still have other words, because the numbers of a step for several tokens differ a little from those of a step for one.

With Qwen3.5-4B the counts held. Of 1,000 short calculations, 997 were right in one wording and 995 in another, the same with drafts, without them and with the page's file. Of the 1,319 word problems of [GSM8K](https://github.com/openai/grade-school-math), 1,217 were right with drafts and 1,216 without (NVIDIA RTX 5080 Laptop; a reply that was cut at 2,048 tokens counts as wrong). Of the first 300, the new file without drafts had 280 right and the page's file 282 (NVIDIA A100, as for the calculations; LiteRT-LM 0.21.0, December 31, 2026).

We have not counted right answers with the two LFM2.5 files of the table. Two other files, both in 4 bits, with the same draft models and 6 tokens a step, answered the first 100 of these word problems. LFM2.5-2.6B had 69 right with drafts and 70 without, and LFM2.5-1.2B-Instruct 73 and 75 (NVIDIA A100, LiteRT-LM 0.21.0, December 31, 2026; a reply that was cut at 1,024 tokens counts as wrong). That is too few questions to show a small loss.

A draft model can cost right answers. So count yours before others get the file:

```sh
uv run fast.py ask drafts.litertlm without.replies
uv run fast.py ask drafts.litertlm with.replies --drafts
uv run fast.py compare without.replies with.replies
```

[SMALLER.md](SMALLER.md#before-the-new-file-replaces-another) says what `compare` answers.

## Find a draft model

```sh
uv run fast.py draft OLD.litertlm auto
```

Without a new name, `auto` only lists what it finds: the kind, the maker, the licence, the downloads, and whether the tool takes it. It downloads no weights and writes no file. A draft model that passes the check of its settings stands first, and the last line is the command for it.

With a new name, it takes that one. If none passes, it writes nothing. Draft models from the maker of your language model come first. If the draft model comes from somebody else, the first line says so. Read both licences; some makers want your consent on their page before you can download.

If the tool cannot tell which model your file holds, add `--original OWNER/MODEL`.

`auto` compares names and sizes. It can miss a draft model, and it does not know whether one makes replies faster or costs right answers. It does not list the look-ahead layer of Qwen 3.5: name the original model, as in [the example of Qwen3.5-4B](#how-the-files-of-the-table-were-made). To choose for yourself, give the name or the folder of a draft model in place of `auto`.

## Which draft models it takes

A draft model works with one language model, or with close relatives of it.

- **The look-ahead layer of Qwen 3.5.** Its makers trained it with the model and left it in the original weights. A model that somebody trained further from Qwen 3.5 can use the layer of its parent. On the GPU of an Apple M5 Max, a file of Ornith-1.5-9B with the layer of its own weights and 3 guesses a step replied 1.4 times as fast as the file without a draft model: 1.6 times in word problems and code, 1.2 in explanations and rewriting, 1.1 in translations (20 questions, drafts `on`, LiteRT-LM 0.21.0, January 1, 2027). With the drafts turned off, this file gave the same 20 replies, word for word; 13 of them have other words than those of the file without a draft model.
- **DFlash, DFlash 2 and DSpark models** that name your language model.
- **EAGLE 3 models** with one layer that reads three layers of the language model, and with a short token list of their own. Those with more layers, with another number of layers to read or with the full token list do not fit, and neither do EAGLE 1 and 2. Nor does a language model in which some layers are not ordinary attention, such as Qwen 3.5 or LFM2.5. Some settings number the three layers in a way that programs read differently: then `draft` stops and asks for `--eagle-taps I,J,K`, the three layers counted from zero, in the order of the training. Take them from the draft model's `config.json`; where its training code counts the token vectors as layer 0, give each number less one. In our test with salamandra-7b-instruct-2606 and a draft model from somebody else (four questions, on a CPU, 3 guesses a step), one step gave 3.6 tokens in a list, 2.3 in code and 1.2 in prose, so free prose can gain little. The command is the same as for the others, here for a file of [llm-jp-4.2-8b-thinking](https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking) (both models are under Apache 2.0):
  ```sh
  uv run fast.py draft OLD.litertlm llm-jp/llm-jp-4.2-8b-thinking-eagle3 NEW.litertlm
  ```
- **DSpark for Spark-X2.5 and Spark-X2.6:** give `draft` a finished `.litertlm` file of the language model and a folder with the makers' DSpark model, in its original BF16 weights. On the GPU of an Apple M5 Max, a file of Spark-X2.6 4B with 7 guesses a step replied 1.3 times as fast as the file without a draft model: 1.9 times in word problems, 1.55 in code and 1.15 in rewriting, but up to 10 percent slower in explanations and translations (20 questions, drafts `on`, LiteRT-LM 0.21.0, January 1, 2027). Every reply had the same words as without drafts.
- **DFlash 2 for Inkling 2 Mini:** start from the text-only file that `model` writes. One written before January 2, 2027, or with a copy of this tool from before that day, [gives wrong answers on a GPU](EXPERTS.md#which-models-it-takes). For [incoai's draft model](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), add `--inkling-embedding-norm` to `draft`: one step then gave 3.4 tokens on a CPU, and 1.0 without it (three questions). If few guesses of another draft model are right, try this option too. A file with drafts for Inkling has not given right answers on a GPU yet: the one that we tried was made from a file with that fault.
- **NVIDIA's DSpark model for Nemotron 3.5 Lightning 30B:** `draft` takes [the draft model](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark) as NVIDIA publishes it, with its 4-bit weights. The file with drafts runs on a GPU only. On an Apple M5 Max the file replied 1.2 times as fast with drafts on as with them off: 1.5 times in word problems, 1.3 in translations, 1.2 in code and in rewriting, but 3 percent slower in explanations (ten questions, two of each kind, 4 guesses a step, LiteRT-LM 0.21.0, January 1, 2027). A file with the same weights and no draft model was not timed. With `adaptive`, translations gained nothing. Of the first 100 questions of GSM8K, 87 were right with drafts on and 86 with them off (Apple M4 Max).
- **A draft model that leaves out `mask_token_id`:** name it yourself, without `auto`, and add `--mask-token N` with the number from its maker's config or GGUF file. For Liquid AI's DFlash 2 model of LFM3-1.7B it is `--mask-token 124893`. With a wrong number, the replies can stay the same while almost every guess is rejected. An EAGLE 3 model needs no such number.

On the GPU of an Apple M5 Max, files with an EAGLE 3 model and 3 guesses a step replied faster than the same models without a draft model: llm-jp-4.2-8b-thinking 1.6 times as fast (14 questions in Japanese: 2.1 in mathematics, 1.5 in every other kind), salamandra-7b-instruct-2606 1.35 times (14 questions in five languages: 1.5 in Spanish, but only 1.05 in English). Ten of the 14 replies of each had other words than those of the file without a draft model (drafts `on`, LiteRT-LM 0.21.0, January 1, 2027).

`--drafts N` sets how many tokens a trained draft model guesses in a step, from 1 to 6 (to 7 for Inkling, Spark-X and EAGLE 3, to 8 for LFM2.5 with experts). A draft model can allow fewer. Without it, a look-ahead layer and an EAGLE 3 model guess 3, DFlash 2 guesses 5 (7 for Inkling), and the others 4. With Qwen3.5-4B, one step gave 2.7 tokens in the tasks and 1.8 in the short answers.

- **8-bit cache:** files written with `--kv-cache int8` take no drafts of any kind.
- **LFM2.5 and Qwen 3.5:** the file with drafts runs on a GPU only.
- **Files that read pictures or take sound:** `draft` takes them as they are, with a trained draft model. An EAGLE 3 model needs a text-only file. The models for pictures and sound stay the same, byte for byte. [PICTURES.md](PICTURES.md#drafts-helped-little-here) has two examples: one took longer, the other 12 percent less time.
- **A mixture of experts:** only [some text models](EXPERTS.md#which-models-it-takes).
- **Dory 2.0** runs some of its layers more than once for each token (`model --passes`, 2 by default). Take a DFlash 2 model that was trained for the same number of passes. `draft` stops when the numbers do not fit, and warns when the draft model does not say how many passes it was made for. There is one for two passes, [Nemotron-Labs-Dory2.0-4B-DFlash2](https://huggingface.co/mlboydaisuke/Nemotron-Labs-Dory2.0-4B-DFlash2); its page gives `--drafts 3`. Start from a file that `model` writes: the one in litert-community cannot take it.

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

By default the file guesses three tokens a step; `--drafts` changes that, up to 15 (6 for LFM2.5 and Qwen 3.5). `copy` takes text-only files without experts. It does not take Dory 2.0, models with a sliding window or [an 8-bit cache](#which-draft-models-it-takes). In Python, choose the mode as shown above. Compare with `OFF` on your own prompts.

## What is checked

- **Before it writes:** whether the draft model names your language model, whether the sizes fit, and whether both number their tokens alike. Wrong sizes stop the command. A different numbering of the tokens stops `auto`, and it stops an EAGLE 3 model that you name; for other draft models that you name, `draft` only warns.
- **On the CPU:** the guesses on sample texts, in 32-bit numbers and again rounded to 16. `draft` refuses a draft model whose guesses change too much. Then, if a CPU can run the file, the replies to four prompts, with drafts and without. A draft model fails there when a step gives fewer than 1.5 tokens on average.
- **With `--gpu`:** the test questions on your GPU too. Without it, a file that only a GPU can run [stays unchecked](#if-something-goes-wrong).
- **Not checked:** how fast it is with your prompts, and the encoder for pictures. After `--no-test` or `--no-gpu` the file can keep its plain name; `--json REPORT` lists under `test.not_run` what was left out.

For Qwen3.5-4B, `draft` downloads the draft layer and some rows of the token table, about 240 MB, and not the whole model. Only where a server cannot send parts of a file does it take the whole files that hold them.

## When you share the file

Name both models and both licences beside the file: the terms of the draft model hold for the file as well. `draft` prints the licence that the draft model's page names, and writes it into the file's notes. If the page names none, ask its makers first. The layer of Qwen3.5-4B is in [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache 2.0).

## If something goes wrong

- **`draft` refuses the old file:** it takes files that this tool wrote, and some that others wrote. Run `file` first, and give `draft` the new file.
- **`cache     The draft graph fixes the context at 4,096 tokens.`:** many downloaded files take any length that you ask for, up to a limit. With drafts, prompt and reply share at most the fixed length that this message names.
- **The new name ends with `.unchecked.litertlm`, or the last line says that no GPU has opened the file:** on the machine with the GPU, run the `test` command with `--gpu` that the tool printed. If it printed none, repeat your command with `--gpu` and a new output name.
- **`look` or `draft` says that the file asks for 32-bit numbers:** these are slower on many GPUs. `fast.py file OLD NEW --form activations.fp16 --gpu` writes a file that asks for 16 and tries it on your GPU. Some files ask for 32 because answers went wrong in 16 bits, so count right answers with both files. With a context above 4,096 tokens, write `activations.fp16_fp32_accum`.
- **A file whose name ends with `.litertlm.part`** is what an interrupted `file` or `draft` left, if no other run is writing it. Delete it, or choose another output name.
- **Wrong words on a GPU, from a file with drafts of an older version of this tool:** LiteRT-LM 0.21.0 misreads it when `vocab_size` in the model's `config.json` is not a multiple of four. Run `draft` again on the file without drafts. With `copy`, `test OLD NEW` finds such a file.
- **Replies got slower:** keep the file without a draft model, or write a new one with fewer drafts: `draft OLD DRAFTER NEW --drafts 2`.

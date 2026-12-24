# A faster `.litertlm` file with the same weights

Needs Python 3.12, 3.13 or 3.14 on a Mac or Linux. Windows is not tried.

`fast.py` takes a finished `.litertlm` file, the model file of [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), and writes a second one. The new file has the same weights. What changes is the graph, the list of calculation steps in the file: the new graph is arranged in a way that suits a GPU better. A second command makes such a file from the original model on Hugging Face.

Long prompts can also become more exact. Some files keep the position of a token as a floating-point number, and a GPU that computes in 16 bits rounds it behind 2,048 tokens. A file that is written anew (see below) keeps positions as whole numbers; for such a file `test OLD NEW --gpu` compares both files there and says if the old one goes wrong.

With [uv](https://docs.astral.sh/uv/), which gets the right Python and the packages by itself (without it, see [Without uv](#without-uv)):

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/fast
uvx --from huggingface-hub==2.8.0 hf download litert-community/MiniCPM5-2B MiniCPM5-2B_int4_gptq_v0200.litertlm --local-dir .
uv run fast.py file MiniCPM5-2B_int4_gptq_v0200.litertlm faster.litertlm
```

The second line gets a file to try, 1.5 GB. The last line takes 51 seconds on a Mac Studio with an M5 Max, or 3 minutes of processor time, most of it for the checks. On a busy server it took an hour.

**What it changes, and when it does not work.** Your file stays as it is in every case.

- Text models that are built from the usual layers alone (attention, then feed-forward), with 4-bit, 8-bit or floating-point weights, such as MiniCPM5 1B and 2B, Ministral 3 3B and 8B, Granite 4.2 3B, G9v3-3B, Olmo 3 7B and K2 Horizon 7B: the whole graph is written anew.
- Files with other layers, such as Qwen 3.5, LFM2.5 and Gemma 3: it changes less, for example only what is computed for nothing while the prompt is read, or it changes nothing. `look` names each change.
- Of a file with pictures or sound that the tool takes, only the text part is rewritten and the other parts stay byte for byte. From a model with pictures, `model` writes the text part alone. No check looks at a picture or listens to a sound, so ask the new file about one of your own.
- Gemma 4, files that are compiled for one chip, and files without a text model that LiteRT-LM opens, such as text-to-speech files: nothing. The tool says why and writes no file. A model with a mixture of experts is changed in part, as Qwen4-35B-A3B is, or not at all, as MiniCPM5-15B-A2.5B.

Ask first; it writes nothing. Many files are of a kind that the tool does not take, and it mostly says so within a minute. For the example it takes seconds on a Mac; for an 8B model it took an hour on a busy server. `model.litertlm` stands for your file:

```sh
uv run fast.py look model.litertlm
```

`look` also takes the https address of a file, so you can ask before you download it.

## Without uv

```sh
python3.12 -m venv .venv    # or python3.13, python3.14
.venv/bin/pip install -r requirements.txt
.venv/bin/python fast.py look model.litertlm
```

## The commands

```
uv run fast.py look  FILE                       what the file is and what would change; writes nothing
uv run fast.py file  OLD NEW                    the faster file, same weights
uv run fast.py model MODEL NEW --bits 4|8       from the original model: a folder, or its name on Hugging Face
uv run fast.py test  OLD NEW [--gpu]            same weights? same answers? `file` runs this by itself
```

Without uv, write `.venv/bin/python` in place of `uv run`, `.venv/bin/hf` in place of `uvx --from huggingface-hub==2.8.0 hf`, and `.venv/bin/litert-lm` in place of `uvx litert-lm@0.21.0`.

| Exit code | |
|---|---|
| 0 | done, or in the fast form already |
| 1 | a check failed or did not finish; `file` then calls the new file `faster.failed.litertlm`, or `faster.unchecked.litertlm` where the checks did not finish or only a GPU can tell the rest |
| 2 | a file, an argument or a download can not be used |
| 3 | not a model for this tool, or nothing in it that it can change; nothing is written |
| 4 | a fault of this tool |

`look --json` prints a report for programs, and `file --json REPORT` writes one into a new file. No command ever writes over a file.

When the checks of `file` were stopped or one of them failed, you need not begin again: `test OLD NEW` alone repeats them, with the name that the new file has now, such as `faster.unchecked.litertlm`. If it passes, it prints the `mv` command that renames the file, unless another file has that name.

To talk to a file:

```sh
uvx litert-lm@0.21.0 run faster.litertlm --backend gpu --prompt "What is the capital of France?"
```

## Is it faster on your machine?

How much a file gains depends on the model and on the file it starts from; these are measured, and each name leads to the file it started from. GPU of an Apple M5 Max (macOS 27.3.1), LiteRT-LM 0.21.0, 1,024 prompt and 256 reply tokens, a context of 4,096 tokens (Qwen3.5-0.8B: 2,048), the median of six launches of each file, December 24, 2026:

| | Reply, times as fast | Prompt, times as fast | Reply, tokens a second | Prompt, tokens a second |
|---|---|---|---|---|
| [Nanbeige 4.3 3B](https://huggingface.co/mlboydaisuke/Nanbeige4.3-3B-LiteRT-LM/blob/main/Nanbeige4.3-3B_int4.litertlm), 4 bits | 2.64 | 1.64 | 31.3 to 82.6 | 384 to 629 |
| [G9v3-3B](https://huggingface.co/litert-community/G9v3-3B/blob/main/G9v3-3B_int4_gpu_composite_v0200.litertlm), 4 bits | 1.25 | 1.00 | 134.1 to 167.4 | 2,725 to 2,738 |
| [MiniCPM5-2B](https://huggingface.co/litert-community/MiniCPM5-2B/blob/main/MiniCPM5-2B_int4_gptq_v0200.litertlm), 4 bits | 1.18 | 1.03 | 200.1 to 235.4 | 3,327 to 3,411 |
| [Granite 4.2 3B](https://huggingface.co/litert-community/granite-4.2-3b/blob/main/granite-4.2-3b_int4_gpu_composite_v0200.litertlm), 4 bits | 1.10 | 1.00 | 157.3 to 173.5 | 2,157 to 2,154 |
| [Ministral 3 8B](https://huggingface.co/litert-community/Ministral-3-8B-Instruct-2512/blob/main/Ministral-3-8B-Instruct-2512_int4.litertlm), 4 bits | 1.09 | 1.10 | 73.8 to 80.5 | 880 to 971 |
| [Granite 4.2 8B](https://huggingface.co/litert-community/granite-4.2-8b/blob/main/granite-4.2-8b_int4_decode-lookup.litertlm), 4 bits | 1.06 | 1.02 | 71.8 to 75.8 | 874 to 894 |
| [Ministral 3 3B](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512/blob/main/Ministral-3-3B-Instruct-2512_q4_gpu_composite_v0200.litertlm), 4 bits | 1.05 | 1.00 | 172.7 to 181.8 | 2,275 to 2,267 |
| [Qwen3.5-0.8B](https://huggingface.co/litert-community/Qwen3.5-0.8B/blob/main/Qwen3.5-0.8B_int8_gpu_composite_v0200.litertlm), 8 bits | 1.00 | 1.40 | 324.5 to 325.1 | 7,890 to 11,031 |

The two files of a row were timed in turn within the same hour, with nothing else running. On an Apple M4 Max, G9v3-3B replied 1.28 times as fast and Ministral 3 3B 1.04 times.

In Qwen3.5-0.8B only the end of the prompt was cut, so its replies are as fast as before; one of the published files of that model has this change already. It also took the highest memory from 2,463 to 1,512 MiB.

For your file and your machine the tool does not know: time both files. Name the GPU, or the runtime may take the CPU.

```sh
uvx litert-lm@0.21.0 benchmark model.litertlm  --backend gpu
uvx litert-lm@0.21.0 benchmark faster.litertlm --backend gpu
```

Run the pair twice, with nothing else running, and compare Decode speed (the reply) and Prefill speed (the prompt). With `-p 1024 --max-num-tokens 4096` added, they measure what the table shows.

The default is for a GPU. For a CPU, write the file with `--path cpu` (`uv run fast.py file OLD NEW --path cpu`) or keep the old one, and time both with `--backend cpu`. A phone is another machine: measure on the phone you mean.

## What it does to a file

The matrices are copied number by number; the tokenizer and the chat template stay. A graph can write the same calculation in several ways, and by default the tool chooses among them by timings on the GPU of a Mac with LiteRT-LM 0.21.0. A later version can run another form faster: keep the old file, and time both again after an update. `look` calls such a way a form, and one step of the graph an operator. These are the names that it prints most:

| `look` says | In plain words |
|---|---|
| `projection.joined` | the three matrix products that begin a layer's attention (q, k and v) become one |
| `rotation.fused` | their result is cut up, and q and k are turned by the position of the token, in one step |
| `feed_forward.joined` | the first two matrix products of the feed-forward part (gate and up) become one |
| `cache.operator` | the cache, which keeps what earlier tokens left behind, stays where it is, and only the new entry is written; the plain way copies all of it for every token |
| `attention.one_operator` | the attention is one step |
| `attention.two_products` | the attention is two matrix products and what lies between them; mostly for replies, where four or more query heads share a key head, and with `--path cpu` (unless every graph of the old file has the one operator already) |
| `end.cache` | reading the prompt ends when the cache is filled; the scores behind it, which nobody reads, are not computed |

`fast/forms.json` lists every form, with timings where there are any to show, and `look --why` gives the reasons for your file. Where `look` says "in place", the tool does not know all the layers of the model: it changes the steps that it names and copies all others.

## How a new file is checked

For a file that is written anew, the old and the new graph are both compared before anything is written, on random weights, with a simple decoder in this folder that computes every layer step by step. Then the new file is read again and every number is compared. Then both files run on your CPU: they have to give the same scores for the next token, to one part in ten thousand of the largest, and with LiteRT-LM 0.21.0 the new one has to get right each of seven or more short tasks that the old one gets right. On a CPU, LiteRT-LM 0.21.0 usually runs the new file in a newer library than the one used here; no check looks at its answers there. A longer reply can part from the old one after some words.

A file that is changed only in part is compared with the old one: everything outside the change has to be the same. Then both files run on your CPU, and every cache and the scores for the next token have to be the same to the last bit; where this comparison can not run, the tool says so. LiteRT-LM also has to give the same answers to nine questions with both files, letter by letter, and the same scores for a sentence behind long texts, to the last bit.

A file from `model` has no old file, so it is compared with the original weights: every number, the scores of the graph, and the next word at up to 97 places of an English text.

A CPU does not run the steps in the way that a GPU does. `file` and `test` take `--gpu`, which lets the GPU of your machine answer as well. On that Mac Studio this took 47 seconds for the example. Ask the new file a few questions of your own before you ship it.

## Limits

- LiteRT-LM 0.20.0 or later opens the new file, or the later version that the old file asks for.
- The checks take most of the time; a line every minute says which one is running. The example needs 6.4 GB of memory, and 4.7 GB of disk with both files. A file that is changed only in part can need more memory: 11 GB for LFM2.5-230M, a file of 268 MB. With `--no-test` neither file is run: the graphs and the numbers are still compared, and the new file gets its name although nothing has answered with it.
- `model` for Qwen 3 0.6B with 4 bits: 54 seconds and 4.7 GB of memory on the Mac Studio, with the download of the original weights (1.5 GB), for a file of 498 MB.
- There is no package of the runtime for a Mac with an Intel processor, and the tool was not tried on one.

## If you change the tool

```sh
uv run tests/run.py          # the quick ones, for every change; a minute on an M4 Max
uv run tests/run.py --all    # all of them, before you hand a change on
```

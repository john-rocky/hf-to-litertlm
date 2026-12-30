# A faster `.litertlm` file with the same weights

`fast.py` takes a finished `.litertlm` file, the model file of [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), and writes a second one that can answer faster on a GPU. The weights stay the same; what changes is the graph, the list of calculation steps in the file. On an Apple M5 Max, the six models below replied 1.05 to 2.64 times as fast (December 2026). You need Linux or a Mac with Apple silicon, and [uv](https://docs.astral.sh/uv/) or [Python 3.12 to 3.14](#without-uv).

The tool can also put [a draft model](DRAFTS.md) into a file, which makes many replies faster still, or make [a smaller file](SMALLER.md) from the original model; answers can change then.

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/fast
uvx --from huggingface-hub==2.8.0 hf download litert-community/MiniCPM5-2B MiniCPM5-2B_int4_gptq_v0200.litertlm --local-dir .
uv run fast.py look MiniCPM5-2B_int4_gptq_v0200.litertlm
uv run fast.py file MiniCPM5-2B_int4_gptq_v0200.litertlm faster.litertlm
```

The second command gets a file to try, 1.5 GB. For your own file, leave it out and put its path in the last two. `look` says what would change, or why nothing can, and writes nothing. `file` writes the new file, checks it, and gives it its name when the checks have passed. This example took about 70 seconds and 6.5 GB of memory on a Mac Studio with an M4 Max. No command changes or overwrites an existing file.

For files of Qwen 3.5, Ternary-Bonsai-2, Falcon-H1 and Granite 4.0 H, even `look` runs a long check: about 15 minutes for Qwen3.5-0.8B on 8 cores of a busy Linux server. A Mac uses only one.

Then time both files, twice, with nothing else running. Compare Decode speed (the reply) and Prefill speed (the prompt), and ask the new file a few questions of your own:

```sh
uvx litert-lm@0.21.0 benchmark MiniCPM5-2B_int4_gptq_v0200.litertlm --backend gpu
uvx litert-lm@0.21.0 benchmark faster.litertlm --backend gpu
uvx litert-lm@0.21.0 run faster.litertlm --backend gpu --prompt "What is the capital of France?"
```

## How much faster

| Started from | Reply, tokens a second (times as fast) | Prompt, tokens a second (times as fast) |
|---|---|---|
| [Nanbeige 4.3 3B](https://huggingface.co/mlboydaisuke/Nanbeige4.3-3B-LiteRT-LM/blob/main/Nanbeige4.3-3B_int4.litertlm), 4 bits | 31.3 to 82.6 (2.64) | 384 to 629 (1.64) |
| [Qwen3.5-0.8B](https://huggingface.co/litert-community/Qwen3.5-0.8B/blob/main/Qwen3.5-0.8B_int8.litertlm), 8 bits | 201.0 to 400.0 (1.99) | 4,462 to 10,359 (2.32) |
| [G9v3-3B](https://huggingface.co/litert-community/G9v3-3B/blob/main/G9v3-3B_int4_gpu_composite_v0200.litertlm), 4 bits | 134.1 to 167.4 (1.25) | 2,725 to 2,738 (1.00) |
| [MiniCPM5-2B](https://huggingface.co/litert-community/MiniCPM5-2B/blob/main/MiniCPM5-2B_int4_gptq_v0200.litertlm), 4 bits | 200.1 to 235.4 (1.18) | 3,327 to 3,411 (1.03) |
| [Granite 4.2 3B](https://huggingface.co/litert-community/granite-4.2-3b/blob/main/granite-4.2-3b_int4_gpu_composite_v0200.litertlm), 4 bits | 157.3 to 173.5 (1.10) | 2,157 to 2,154 (1.00) |
| [Ministral 3 3B](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512/blob/main/Ministral-3-3B-Instruct-2512_q4_gpu_composite_v0200.litertlm), 4 bits | 172.7 to 181.8 (1.05) | 2,275 to 2,267 (1.00) |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, 1,024 prompt and 256 reply tokens, a context of 4,096 tokens (Qwen3.5-0.8B: 2,048). Each number is the median of six launches, the two files in turn, on December 24 and 25, 2026. All new files were written by earlier versions of this tool.

The new Qwen3.5-0.8B file started from the page's file for a CPU. For a GPU, its `Qwen3.5-0.8B_mixed48_h1024.litertlm` replies faster still.

## Which files it takes

`look` tells you for your own file. By kind:

- **Text models**, such as MiniCPM5 1B and 2B, Ministral 3 3B and 8B, Granite 4.2 3B and 8B, G9v3-3B, Olmo 3 7B, K2 Horizon 7B and Qwen 3.5.
- **Most GPU files of LFM2.5 and LFM3, and some models with a sliding window**, such as Phi-3-mini-4k. Few of these were checked, on a CPU. One was timed: LFM2.5-VL-450M (4 bits), edited with `--in-place`, replied 1.05 times as fast on an Apple M4 Max.
- **Files with 2-bit weights, a mixture of experts or Mamba-2 layers**, such as Ternary-Bonsai-2-2B, MiniCPM5-15B-A2.5B, Qwen3-30B-A3B, Falcon-H1 and Granite 4.0 H. Falcon-H1 and Granite 4.0 H need `--form mamba.step` with `file`. On a Mac's GPU, Ternary-Bonsai-2-2B, MiniCPM5-15B-A2.5B with `--form input.tokens`, and Falcon-H1-0.5B answered. None was timed.
- **Models that also take pictures or sound:** only the text part changes. No check uses a picture or a sound, so try one with the new file.
- **Little or nothing changes** in files with other layers, such as Gemma 3 and gpt-oss-120b. The large Nemotron 3 and 3.5 models have [a script of their own](../nemotron_h_fast/README.md).
- **Not taken:** most Gemma 4 files, files compiled for one chip, and files that LiteRT-LM does not open as a text model, such as text-to-speech.

### From the original model

`model` goes by the type that the model's `config.json` names: Llama, Mistral, Ministral 3, Qwen 2 to 3.5, Granite, Olmo 2 and 3, SmolLM3, Phi-3, Hunyuan, K2 Horizon, Nanbeige, LFM2.5, LFM3 or Relic. MiniCPM5 and G9v3-3B, for example, are `llama`.

Of models that read pictures, such as Ministral 3, Qwen 3.5, Qwen3-VL, MiniCPM-V 4.7 and MiniCPM-OCR, `model` writes the text part alone.

Where `model` cannot take a model, such as one with a mixture of experts, it says why and writes nothing. In the new file, prompt and reply share up to 4,096 tokens; `--context` changes that.

## Before you use the new file

- For an Android phone, add `--path opencl` to the `file` command. For a CPU, add `--path cpu` and time with `--backend cpu`. Time both files on the machine they are for.
- LiteRT-LM 0.20.0 or later opens most new files. Files with experts need 0.21.0; so do LFM3 files on a GPU. `look` and `file` print the oldest version that opens yours.
- After a model's thought, LiteRT-LM 0.21.0 can end a message with the error `The new rendered string ...`, even with thinking off. A file from this version of `model` avoids this, or `model` says that it cannot. Otherwise, create the conversation in Python with `filter_channel_content_from_kv_cache=False`, or, if the file has a Hugging Face tokenizer, try `--form text.original`.
- With some files, LiteRT-LM 0.21.0 stops when a paragraph begins with an emoji: `INTERNAL: Stable text shrunk compared to released.` `look` names this fault, and `file` mends it where it can. With `--form tokenizer.line_ends`, nothing else changes.
- Keep the old file, and time both again after a LiteRT-LM update. The new steps were chosen by timings with 0.21.0.

`file` compares the weights of both files and then runs both on your CPU. Their scores for the next token have to agree to about one part in ten thousand, and the new file has to do small tasks as well as the old one. A long reply can still take other words at some point. Some files run only on a GPU: the CPU then compares numbers, and only a GPU can answer.

With `--gpu`, `file`, `test` and `draft` also run the check on your GPU. Without it, and always in `model`, your GPU only opens the new file and writes a short reply. `--no-gpu` skips that.

## All commands

| | |
|---|---|
| `look FILE` | what would change. `FILE` can be an https address, and `--why` gives the reasons |
| `file OLD NEW` | writes the faster file and checks it |
| `test OLD NEW` | checks a new file again; `OLD` can also be the original model's folder |
| `model MODEL NEW --bits 4` | writes a file with 4 bits (or 8) from the original model, a folder or its name on Hugging Face: [which models](#from-the-original-model). `--rounding text` (4 bits), also with `--spread`: [smaller](SMALLER.md) |
| `draft OLD DRAFTER NEW` | puts a draft model into a file that this tool wrote: [when it pays](DRAFTS.md) |
| `ask`, `compare` | does a file still answer as many questions right? [How to count](SMALLER.md#before-the-new-file-replaces-another) |
| `pieces`, `read`, `compare` | has a file lost a language, or the thread in a longer text? [How to look](LANGUAGES.md) |
| `replace OLD NEW OUT` | when a new file with the same main graph and chat template takes the name of a published one: `OUT` is `NEW`, laid out so that a download of `OLD` that broke off can go on with it. `replace --help` names the one exception |

Rarely needed options of `file`:

- `--in-place`: edits the graph without rebuilding it.
- `--form head.int4 --original MODEL`: the output matrix in 4 bits, made again from the original weights; answers can change. `--keep-table` leaves the token table as it is.
- `--form text.original --original MODEL`: the chat template, stop tokens, sampling settings and tokenizer that the author publishes today. Graph and weights stay. `--template FILE` takes another template. To check it again, repeat the command with a new name.
- `--form activations.fp16 --gpu`: 16-bit floats, for a file that asks for 32-bit ones. Where its answers go wrong, try `--form activations.fp16_fp32_accum --gpu`: the sums of matrix products stay in 32 bits. That needs LiteRT-LM 0.21.0.

| Exit code | |
|---|---|
| 0 | done, or already in the fast form (no new file) |
| 1 | keep the old file. With `.failed` in the new name, a check failed; with `.unchecked`, one could not finish, and the last lines say what to run |
| 2 | a file, an argument or a download can not be used |
| 3 | not a model for this tool, or nothing in it that it can change; from `replace`: the new file needs another name. No file is written |
| 4 | a fault of this tool |

`compare` has its own, for [right answers](SMALLER.md#before-the-new-file-replaces-another) and [languages](LANGUAGES.md). With uv, write `uv run` where a printed command says `python`. `look` and `test` take `--json`; `file`, `model`, `draft`, `compare` and `replace` take it with a file name.

## Other pages

- [MADE.md](MADE.md): files on Hugging Face that were made this way, and how to make them again.

## Without uv

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python fast.py look MiniCPM5-2B_int4_gptq_v0200.litertlm
```

In the other commands, `.venv/bin/python` stands for `uv run`, `.venv/bin/hf` for `uvx --from huggingface-hub==2.8.0 hf`, and `.venv/bin/litert-lm` for `uvx litert-lm@0.21.0`.

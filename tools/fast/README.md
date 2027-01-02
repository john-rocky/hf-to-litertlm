# A faster `.litertlm` file with the same weights

`fast.py` takes a finished `.litertlm` file, the model file of [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM), and writes a second one that can answer faster on a GPU or on a CPU. The weights stay the same; what changes is the graph, the list of calculation steps in the file. On an Apple M5 Max, the six models below replied 1.05 to 2.64 times as fast (December 2026). You need Linux or a Mac with Apple silicon, and [uv](https://docs.astral.sh/uv/) or [Python 3.12 to 3.14](#without-uv). With uv you can also [install it as a command](#without-a-clone).

The tool can also put [a draft model](DRAFTS.md) into a file, which makes many replies faster still, or write a new file from the original model: [a smaller one](SMALLER.md), one of [a mixture of experts](EXPERTS.md), or one that [also reads pictures](PICTURES.md). A 4-bit file can also [learn](TUNE.md) from its original. Answers can change then.

```sh
git clone https://github.com/john-rocky/hf-to-litertlm && cd hf-to-litertlm/tools/fast
uvx --from huggingface-hub==2.8.0 hf download litert-community/MiniCPM5-2B MiniCPM5-2B_int4_gptq_v0200.litertlm --local-dir .
uv run fast.py look MiniCPM5-2B_int4_gptq_v0200.litertlm
uv run fast.py file MiniCPM5-2B_int4_gptq_v0200.litertlm faster.litertlm
```

The second command gets a file to try, 1.5 GB. For your own file, leave it out and put its path in the last two. `look` says what would change, or why nothing can, and names the new file if [our list of published files](MADE.md) has it already. `file` writes the new file, checks it, and gives it its name when the checks have passed. No command changes a file of yours. If a stopped `file` left something behind, the next one names it: delete it, then repeat.

With this example, `file` took about 70 seconds and 6.5 GB of memory on a Mac Studio with an M4 Max. For G9v3-3B it took 28 minutes and 7 GB on a busy Linux server. The new file was on the disk after five of them, and the checks took the rest. A machine without a GPU can write and check most files, and you then time them on another. Without `--path`, the file is made for the GPU of a Mac or a PC; it is also the one to try first on [many CPUs](#before-you-use-the-new-file).

For files of Qwen 3.5, Ternary-Bonsai-2, Falcon-H1 and Granite 4.0 H, `look` runs a long check: about 15 minutes for Qwen3.5-0.8B on 8 cores of a busy Linux server. A Mac uses only one.

Then time both files, twice, with nothing else running. Compare Decode speed (the reply) and Prefill speed (the prompt). If `benchmark` prints neither, it has failed, whatever its exit status says. Ask the new file a few questions as well:

```sh
uvx litert-lm@0.21.0 benchmark MiniCPM5-2B_int4_gptq_v0200.litertlm --backend gpu -p 1024 -d 256
uvx litert-lm@0.21.0 benchmark faster.litertlm --backend gpu -p 1024 -d 256
uvx litert-lm@0.21.0 run faster.litertlm --backend gpu --prompt "What is the capital of France?"
```

On a CPU, `run` can first print hundreds of lines that begin with `ERROR:`, or more than a thousand. Most end with `allow_blockwise was not true.` The answer comes after them. Some files print none, so the old file can be silent where the new one is not. LiteRT-LM also leaves caches beside each file, 0.5 GB and 2.5 GB a file in two of our tests: names that end with `.xnnpack_cache` or `_cache.bin`. You can delete them.

## How much faster

| Started from | Reply, tokens a second (times as fast) | Prompt, tokens a second (times as fast) |
|---|---|---|
| [Nanbeige 4.3 3B](https://huggingface.co/mlboydaisuke/Nanbeige4.3-3B-LiteRT-LM/blob/main/Nanbeige4.3-3B_int4.litertlm), 4 bits | 31.3 to 82.6 (2.64) | 384 to 629 (1.64) |
| [Qwen3.5-0.8B](https://huggingface.co/litert-community/Qwen3.5-0.8B/blob/main/Qwen3.5-0.8B_int8.litertlm), 8 bits | 201.0 to 400.0 (1.99) | 4,462 to 10,359 (2.32) |
| [G9v3-3B](https://huggingface.co/litert-community/G9v3-3B/blob/main/G9v3-3B_int4_gpu_composite_v0200.litertlm), 4 bits | 134.1 to 167.4 (1.25) | 2,725 to 2,738 (1.00) |
| [MiniCPM5-2B](https://huggingface.co/litert-community/MiniCPM5-2B/blob/main/MiniCPM5-2B_int4_gptq_v0200.litertlm), 4 bits | 200.1 to 235.4 (1.18) | 3,327 to 3,411 (1.03) |
| [Granite 4.2 3B](https://huggingface.co/litert-community/granite-4.2-3b/blob/main/granite-4.2-3b_int4_gpu_composite_v0200.litertlm), 4 bits | 157.3 to 173.5 (1.10) | 2,157 to 2,154 (1.00) |
| [Ministral 3 3B](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512/blob/main/Ministral-3-3B-Instruct-2512_q4_gpu_composite_v0200.litertlm), 4 bits | 172.7 to 181.8 (1.05) | 2,275 to 2,267 (1.00) |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, 1,024 prompt and 256 reply tokens, a context of 4,096 tokens (Qwen3.5-0.8B: 2,048). Each number is the median of six launches, the two files in turn, on December 24 and 25, 2026. Earlier versions of this tool wrote the new files.

**On a phone,** the GPU of a Galaxy S26 (Snapdragon), the [light 4-bit file of Granite 4.2 3B](https://huggingface.co/litert-community/granite-4.2-3b/blob/main/granite-4.2-3b_int4_light_v0200.litertlm) replied at 30.3 tokens a second, 1.15 times as fast as [the file that its page gives for the GPU of a phone](https://huggingface.co/litert-community/granite-4.2-3b/blob/main/granite-4.2-3b_int4_gpu_composite_v0200.litertlm) (26.4). It read the prompt 1.03 times as fast. The program's own memory peaked at 0.79 GB in place of 1.38; what the GPU driver holds is not in these numbers. `model` wrote the light file from the original ([how](SMALLER.md#one-scale-for-a-whole-row)). This was our own Android build of LiteRT-LM 0.21.0, with 1,024 prompt and 256 reply tokens, and two launches of each file in the order old, new, new, old, on December 30, 2026. The light file ran with a context of 4,096 tokens, the other with 2,048.

The new Qwen3.5-0.8B file started from the page's file for a CPU. For a GPU, its `Qwen3.5-0.8B_mixed48_h1024.litertlm` replies faster still.

On a CPU, an older file can spend as much on every token of a reply as with a full context, also in a short chat. In a new file written without `--path cpu`, the cost can grow with the chat instead; `look` says when this applies. On an AMD Ryzen 7 5800X, an x86 processor, the reply with the [8-bit file of Qwen3-0.6B](https://huggingface.co/litert-community/Qwen3-0.6B/blob/main/Qwen3-0.6B.litertlm) went from 15 to 48 tokens a second after a prompt of 128 tokens (3.2 times as fast) and from 15 to 24 after one of 3,000 (1.6 times), and a prompt of 1,024 tokens was read at 553 tokens a second in place of 181. On a Mac with an M4 Max, the reply went from 33 to 113 tokens a second after 128 tokens and from 33 to 57 after 1,024, but after 3,000 the new file was a little slower, 31 in place of 33; a prompt of 1,024 tokens was read at 2,500 tokens a second in place of 777. Written with `--path cpu`, the file stayed at 15 tokens a second on the Ryzen and at 34 on the Mac. These speeds say nothing about phones: [which file to write for a CPU](#before-you-use-the-new-file).

After the first start, the new file took up to 2.7 GB of memory, the old one 1.9. Measured on January 1, 2027 on the processor alone with 4 threads, LiteRT-LM 0.21.0, a context of 4,096 tokens and 128 reply tokens: each speed is the median of three rounds, the old and the new file in turn. On the Ryzen, under Linux, the file with `--path cpu` was timed an hour later, twice in turn with the new one. Under Windows, on an Intel Core Ultra 9 386H with the same settings, the file written without `--path cpu` replied with 46 tokens a second after 128 prompt tokens and 32 after 1,000, and the one written with it with 10 after both (the median of three rounds in turn).

## Which files it takes

- **Text models**, such as MiniCPM5 1B and 2B, Granite 4.2 3B and 8B, G9v3-3B, K2 Horizon 7B and Qwen 3.5.
- **Most GPU files of LFM2.5 and LFM3, and some models with a sliding window**, such as Phi-3-mini-4k. Few were checked, on a CPU. LFM2.5-VL-450M replied 1.05 times as fast (M4 Max, `--in-place`: the graph is edited, not rebuilt).
- **Files with 2-bit weights, a mixture of experts or Mamba-2 layers**, such as Ternary-Bonsai-2-2B, MiniCPM5-15B-A2.5B, Qwen3-30B-A3B, Falcon-H1 and Granite 4.0 H. The last two need `--form mamba.step` with `file`. One file of each kind answered on a Mac's GPU; no speeds here.
- **Models that also take pictures or sound:** `file` changes only the text part, unless you ask it to [save GPU memory in the other parts](PICTURES.md#less-gpu-memory-for-the-encoder). The checks show a drawn picture or play a tone to both files then, and only then, on your CPU and not with `--gpu`: try one of your own.
- **Little or nothing changes** in files with other layers, such as Gemma 3 and gpt-oss-120b. The large Nemotron 3 and 3.5 models have [a script of their own](../nemotron_h_fast/README.md).
- **NVIDIA Nemotron 3.5 Bolt E4B**, where each layer reads a second table. The new file keeps the room of the old one (2,048 tokens in the public file). The original model limits its scores and the public file does not. `--form logits.softcap` puts the limit back, which can change answers. It needs LiteRT-LM 0.21.0 or later. `file` always writes this decoder anew: it refuses `--in-place`, `--past author` and the forms that change only another section, such as `text.original`, `tokenizer.thought_marks` and `metadata.stop_list`.
- **Not taken:** most Gemma 4 files, files compiled for one chip, and files without a text model, such as text-to-speech.

### From the original model

Is there a 4-bit file of your model already? Then start with `file`, which keeps its weights. To add pictures, start from the original model. A file that `model` rounds from the original can answer worse.

If there is none, begin with 8 bits:

```sh
uv run fast.py model openbmb/MiniCPM5-1B eight.litertlm --bits 8
```

This downloads the original model, 2.2 GB, and writes a file with 8 bits a weight, which stays close to it.

For a smaller file, which usually replies faster, ask for 4 bits:

```sh
uv run --with torch fast.py model openbmb/MiniCPM5-1B small.litertlm --bits 4
```

**4 bits can cost right answers, so the tool also writes an 8-bit file and asks both the same questions:** more than 2,000 short ones, and 40 with long replies. It stops asking when a file has clearly lost. Before falling back to 8 bits, `model` always asks for long replies, even if `--kinds` leaves them out. If no 4-bit file keeps up, `small.litertlm` is the 8-bit file. The last lines say so and why, and the careful 4-bit file stays beside it as `small.failed.litertlm`. Where 8 bits could not be asked, for example because the disk is too small, or where the answers were too close to tell, `model` compares the forms with the careful file alone and does not learn. The output then says that the answers were not compared with 8 bits, and ends with the commands to do it yourself.

With `--bits 4`, `model` writes a careful file first, usually with a scale (step size) for every 32 weights. If the scales leave too little room under the 2 GiB graph limit, `model` automatically tries 64 weights per scale, then 128. It keeps finer scales for the output matrix where they fit and prints the choice.

Then it writes the 8-bit file, and tries forms that are faster, above all one with a single scale for a whole row of weights. Your GPU times each form beside the careful file. You get the first one that reads about as well as the careful file, answers about as well as the 8-bit file, and either replies faster or is smaller and about as fast. If there is none, you get the careful file, if that one answers about as well as 8 bits. If not, it learns from the original model once ([`tune`](TUNE.md), on an NVIDIA GPU only) and is asked again. The output says which one it is and why the others were dropped. Keep other work off the GPU meanwhile, or the times say little.

On a Mac, where the tool does not learn from the original, MiniCPM5-1B ended with the 8-bit file (LiteRT-LM 0.21.0, January 2, 2027). An earlier version, which did not compare with 8 bits, took the small Qwen3-0.6B from 503 to 315 MB in 15 minutes on a Mac Studio with an M4 Max, and of 1,000 short calculations 983 were right, against 989 with the careful file. With the larger MiniCPM5-2B it took more than 4 hours on a busy NVIDIA A100. PyTorch (`--with torch`) lets your GPU do the rounding too. Without it the processor does that, which [can take hours](SMALLER.md) for each form.

- **In a hurry:** `--quick` writes the careful file without trying the others. After the download, a busy Linux server without a GPU took 50 minutes for MiniCPM5-1B, 46 of them for the checks. Where plain rounding clearly costs a model right answers, as with MiniCPM5-2B, this file fails its check, and its name ends with `.failed.litertlm`. Without `--quick`, the tool then rounds it again by reading text.
- **No GPU on this computer:** you get the careful file, for the other forms are compared on a GPU only. Leave out `--with torch` then: `model` uses PyTorch on a GPU only.
- **For a phone or another computer:** the choice was made by the speed of this GPU. Write another file with `--quick`, under another name, and time both where you will use them.
- **For many short questions to a model that stays open on a computer:** add `--prompt-lengths 1024,128,64,16`. New files no longer get the prompt graphs for 64 and 16 tokens on their own. On the processor of a Ryzen 7 5800X, with Qwen3-1.7B in 4 bits, the first token after a prompt of 20 tokens then came after 0.34 seconds in place of 1.1, but the file took 12.7 seconds to open in place of 8.0 (LiteRT-LM 0.21.0, 4 threads, no weight cache, January 2, 2027). On the GPU of a phone, a prompt of 17 to 31 tokens can take longer with these graphs.
- **Mixtures of experts** get only one faster form, `--scales fit`: one scale for a whole row in the experts (finer where a layer needs it), and one for 128, 64 or 32 weights in the other matrices, whichever should be fastest on the GPU of a large Mac. Your processor does this rounding, which can take [many hours](EXPERTS.md).
- **Inkling 2, Sage-NCP, every file with `--pictures` and the models that read documents**, such as Granite Docling, DeepSeek-OCR and Unlimited-OCR-2, get the careful file. No other form is compared.
- **Models with very wide matrices**, as many with 7 to 9 billion weights have: the tool can warn that it has little text for them. You can go on: the comparison still runs.
- **Stopped halfway:** repeat the command. Finished steps stay. Once `small.litertlm` is there, the same command refuses to start: write the second file with [`draft`](DRAFTS.md).
- **You know which form you want:** name it with the options in [SMALLER.md](SMALLER.md). Then `model` writes that one.

In 4 bits, a small model such as MiniCPM5-1B [can lose right answers](SMALLER.md) against the original, also in the careful file; `--bits 8` keeps more of it in a larger file. In the comparison, each form and the careful file read at least 80 pieces of text: English, novels, Python and C. The questions are short calculations, word problems, long numbers to copy, and 40 requests for a long reply, which show whether a file begins to repeat itself. Almost all of them are in English. Ask it questions of your own, in the languages you need, before it replaces another.

When the file has passed its checks, `model` looks for a [draft model](DRAFTS.md). Where one fits, it writes a second file, `small-drafts.litertlm`: the same model with drafts. The first file has none. On a GPU, with its [drafts turned on](DRAFTS.md#turn-the-drafts-on), the second [can be faster](DRAFTS.md#when-it-helps-and-when-not) for code, facts and mathematics, and slower for stories and short answers: time your own questions with both. On an Apple M5 Max, the second file of SmolSwarm-9B in 8 bits replied with 129 tokens a second with its drafts, and the first file with 64 (14 questions of different kinds, LiteRT-LM 0.21.0, January 1, 2027). With Qwen 3.5, LFM2.5 and Nemotron 3.5 Lightning, the second file runs on a GPU only: on a machine without one, `model` prints the command for it instead of writing it. For most other models it writes the second file there too.

`model` takes the look-ahead layer of Qwen 3.5, from your model or the one that it was trained from, or a public draft model from the same account on Hugging Face. For one from another account, for one that is private or asks for consent, and with `--no-test`, it only prints the licence and the command. If you start from a folder, it looks for nothing on Hugging Face. `--no-draft-file` leaves the second file out; with `--kv-cache int8` or `--path cpu` there is none.

`model` goes by the type that the model's `config.json` names. Among others, it takes MiniCPM5, Qwen 3.5, Granite 4.2, LFM3, Aion Instruct and Olmicro, and for pictures MiniCPM-V 4.6, Granite Docling v2, DeepSeek-OCR-2 and Unlimited-OCR-2. [MODELS.md](MODELS.md) lists the types, with examples and what you have to know about them.

If a base model has no chat template, add `--template plain`, and the file continues your text. A model made for chat, such as one that you fine-tuned yourself, needs the template of its training: save it in a file and add `--template FILE`. For a guard or a translator, `--one-question` allows one user message per conversation; if its template accepts only a certain format, give `model` and `test` a text file with such a message: `--example FILE`.

Of models that see or hear, `model` writes the text part alone. With `--pictures`, the new file also reads pictures, such as a scan of a page. [PICTURES.md](PICTURES.md) says for which models. Unlimited-OCR-2 always needs `--pictures`.

It also takes [some models with a mixture of experts](EXPERTS.md#which-models-it-takes). For a model that it cannot take, it says why. In the new file, prompt and reply share up to 4,096 tokens; `--context` changes that.

When `model` chooses the form itself, a file of the Qwen 3, Qwen 2.5 or MiniCPM5 family carries the name that LiteRT-LM has for it, if its chat template passes the check. Models with experts get no name. With `--bits 8`, with `--quick` or with a form that you name, add `--type qwen3`, `qwen2p5` or `minicpm5` for a model without experts. LiteRT-LM then reads the calls of tools as it does for that family: with MiniCPM5 one call per answer, and every value comes as text. A GPU may also read prompts faster, in 8 bits. Both files of the comparison carry the name, so it does not show what that costs. `--type generic_model` leaves the name out: ask the files with and without it the same questions.

## Before you use the new file

- For the GPU of an Android phone, add `--path opencl` to the `file` command. Time the old and the new file on the machine they are for.
- For a CPU, first write the file without `--path cpu`, with `file` and with `model`, if it will run on a Mac with Apple silicon, or under Windows or Linux on an x86 computer (Intel or AMD) whose processor has AVX2. Under Linux, `grep -m1 avx2 /proc/cpuinfo` then prints a line. In [our tests](#how-much-faster) with one model, Qwen3-0.6B in 8 bits, the file written with it replied much slower, under Windows with 10 tokens a second in place of 46; only on the Mac, after a prompt of 3,000 tokens, did it reply about 12 percent faster, and it read that prompt 2.6 times as slowly. Other models may differ. For long chats, on an Arm phone and on a processor without AVX2, only timing shows which is faster: write two files from the old one, `file OLD.litertlm NEW.litertlm` and `file OLD.litertlm NEW-cpu.litertlm --path cpu`, time both with `--backend cpu` on that machine, and keep the faster. Do not make the second from the first: `file` can leave a file alone when `look` says that it is in the fast form already. If `look` says so of your old file, `--path cpu` may change nothing. For a file from `model --pictures`, add `--picture-weights inside`: without it, the encoder computes less exactly on a CPU ([why](PICTURES.md#less-gpu-memory-for-the-encoder)).
- For long chats, or when a large model runs out of memory on a phone, see [Less memory](MEMORY.md).
- LiteRT-LM 0.20.0 or later opens most new files. Files with experts need 0.21.0; so do LFM3 files on a GPU, and files from `model` with a context above 4,096, unless you gave `--path cpu`. `look` and `file` print the oldest version that opens yours, and `--runtime VERSION` makes the file for the version that you name.
- After a model's thought, LiteRT-LM 0.21.0 can end a message with the error `The new rendered string ...`, even with thinking off. A file from this version of `model` avoids this, or `model` says that it cannot. Otherwise, create the conversation in Python with `filter_channel_content_from_kv_cache=False`, or, if the file has a Hugging Face tokenizer, try `--form text.original --original MODEL`.
- When strengths of thinking use different marks and the template and tokenizer pass the checks, `model` and `file` give each opening its own channel and read all the closing marks as one (`--form tokenizer.thought_marks` makes just this change). LiteRT-LM reads channels in order. If a thought quotes the opening mark of an earlier channel, that channel can take the closing mark and hide the answer.
- With some files, LiteRT-LM 0.21.0 stops when a paragraph begins with an emoji: `INTERNAL: Stable text shrunk compared to released.` `look` names this fault, and `file` mends it where it can.
- In some files, the order of the stop list costs a reply its last mark, so “How are you?” ends without its question mark (LiteRT-LM 0.17.0 to 0.21.0). `file` puts the end tokens last where that brings the marks back, and `--form metadata.stop_list` makes just this change.
- After a LiteRT-LM update, time both files again: the steps were chosen with 0.21.0.

`file` compares the weights of both files and then runs both on your CPU. Their scores for the next token have to agree to about one part in ten thousand, and the new file has to do small tasks as well as the old one. A long reply can still take other words at some point. Some files run only on a GPU: the CPU then compares numbers, and only a GPU can answer.

The line `limits` looks for attention scores so low that a GPU could take them for hidden ones. When other layers do matrix products before the first attention and the vocabulary has over 16,384 entries, `model` can start with a sample. It then prints how many tokens it read, and the lowest score. If the margin is narrow it reads the rest. A single low score outside the sample can escape the check.

With `--gpu`, `file`, `test` and `draft` also run the check on your GPU. Without it, and in the first check of a file from `model`, your GPU only opens the new file and writes a short reply, and not even that when the file is larger than 40 percent of the free memory. The comparison of the forms times such a file all the same. The short check also asks one question in a chat: the file fails if the GPU only repeats one token there, or gives an empty reply, while the CPU replies with something else. If the old file does the same on your GPU, the new one passes, with the advice to use neither there. The line `opens` says what was done. `--no-gpu` skips it, and `--no-test` does not run the new file at all. With either, a file can keep its plain name although checks are missing.

When a file of 8 GB or more, with what the check needs beside it, does not fit into the free memory, `model` checks what it can without running it, and tries no faster form. The new name then ends with `.unchecked.litertlm`, and `model` prints the `test` command that finishes the check on a larger computer.

### Stray `</think>` marks in a chat with Qwen 3.5

```sh
uv run fast.py file OLD.litertlm NEW.litertlm --past author
```

With thinking off, the chat template of Qwen 3.5 puts an empty thought before each answer. Its makers leave that thought out of earlier answers. A `.litertlm` file keeps it by default. After a few questions, stray `</think>` marks and wrong answers can then appear. With `--past author`, the new file keeps earlier answers the way the makers do. In our short chats with Qwen3.5-2B, no stray mark was left.

Only the chat settings change; the weights and the graphs stay the same, byte for byte. `model` takes the option too. If the tool does not know the template of your file, add `--form text.original --original MODEL`. The new file then also gets the tokenizer that the author publishes today. Some published files are refused then too: write those again from the original model with `model --past author`.

**What it costs:** after each reply, LiteRT-LM reads the message and the reply once more. Near the end of the context, this second reading can fail without an error. The model then no longer knows that message and its reply. Leave room, or start a new chat.

The new file needs LiteRT-LM 0.21.0 or later. Leave its channel filter on: do not set `filter_channel_content_from_kv_cache=False`. A finished reply carries an empty channel named `prompt_end`. Keep it in saved chats, but do not show it. The option is not for files with pictures or sound.

## All commands

| | |
|---|---|
| `look FILE` | what would change. `FILE` can be an https address, and `--why` gives the reasons |
| `sixteen FILE` | tries 16-bit numbers on a CPU: ok, failed or cannot tell. Not for files that read pictures or have an 8-bit cache |
| `file OLD NEW` | writes the faster file and checks it |
| `test OLD NEW` | checks a new file again, also one with an EAGLE 3 model or the look-ahead layer of Qwen 3.5; for most other trained draft models it tells you to run `draft` again. For a file without drafts, `OLD` can also be the original model's folder |
| `model MODEL NEW --bits 4` | looks for a faster 4-bit file (or writes one with 8 bits) from the original model, a folder or its name on Hugging Face, and a second one with drafts where a draft model fits: [which models](#from-the-original-model). With `--rounding text`: [smaller](SMALLER.md). With `--pictures`: [it reads pictures](PICTURES.md) |
| `choose MODEL NEW` | [looks for a smaller or faster 4-bit file](CHOOSE.md) that answers about as well, for hours; also with the counting on one machine and the timing on another |
| `tune OLD NEW --original MODEL` | lets a 4-bit file learn from the original model: [when it lost answers](TUNE.md) |
| `draft OLD auto NEW` | [finds a draft model](DRAFTS.md#find-a-draft-model) on Hugging Face and puts it into a file. Without `NEW` it only lists what it finds |
| `draft OLD DRAFTER NEW` | puts the draft model that you name, or `copy`, into a file: [when it pays](DRAFTS.md) |
| `ask`, `compare` | does a file still answer as many questions right? [How to count](SMALLER.md#before-the-new-file-replaces-another) |
| `pieces`, `read`, `compare` | has a file lost a language, or the thread in a longer text? [How to look](LANGUAGES.md) |
| `replace OLD NEW OUT` | when `NEW` takes the name of a published file with the same main graph and chat settings: `OUT` holds `NEW`, laid out so that a broken-off download of `OLD` can go on with it |

Two more commands are explained only by `--help`. `pick` times several forms on your machine and writes the fastest. `describe FOLDER` is for developers: it reads the `config.json` of a model type that the tool does not know, and proposes a description of its layers. It needs PyTorch and Transformers, and writes no file.

Rarely needed options of `file`:

- `--form input.tokens`: the graph that writes the reply looks up its tokens itself. Five files wrote 6 to 12 percent faster with it (GPU of an M4 Max or M5 Max, LiteRT-LM 0.21.0, December 2026). It can cost right answers, and the checks do not show that: [count them](SMALLER.md#before-the-new-file-replaces-another). `look OLD --form input.tokens --why` says whether your file can take it. Files from `model` have it already.
- `--form head.int4 --original MODEL`: the output matrix in 4 bits, made again from the original weights; answers can change.
- `--form text.original --original MODEL`: the chat template, stop tokens, sampling settings and tokenizer that the author publishes today. Graph and weights stay. `--template FILE` takes another template.
- `--past author`: for [chats with Qwen 3.5](#stray-think-marks-in-a-chat-with-qwen-35).
- `--form activations.fp32`: keep the request for 32-bit floats. Some files ask a GPU for them because answers went wrong in 16 bits, others only because their exporter always does. A file does not say which, so `file` stops, names the 16-bit forms to try, and writes a file with that request only with this option. It writes without the question where no 16-bit form is possible, with `--path cpu`, `--prompt-lengths` alone or `mamba.step`, and with the forms that leave the numbers of the graph as they are: `order`, `expert_bias.centred`, `weights.outside`, and those for the text and the tokenizer. `draft`, `tune` and `pick` keep the request of their input and say so.
- `--form products.fp16 --gpu`: only the large matrix products in 16 bits, and every other number in the 32 bits that the file asks for. It is meant for files whose answers go wrong when all numbers have 16 bits. For a decoder that is edited in place, the tool runs it on your CPU first and keeps a product in 32 bits if its values come near the limit of 16 bits. With a long context that can take an hour or more, and much memory: about 13 GB for a file of 1.1 GB with room for 32,768 tokens. It reads a fixed set of texts, and a larger value that they do not show goes unseen: count right answers on the GPU before you use the file. A decoder with experts or a Nemotron-H schedule is written anew: there each product goes by its role, and the check after writing reads the values.
- `--form activations.fp16 --gpu`: 16-bit floats, for a file that asks for 32-bit ones. For more than 4,096 tokens, or if answers go wrong, `--form activations.fp16_fp32_accum --gpu` keeps sums in 32 bits (LiteRT-LM 0.21.0). Both run `sixteen` first, but not with `--no-test`.

| Exit code | |
|---|---|
| 0 | done. **There is no new file** when nothing was left to change; the last lines say so. `sixteen` ends with 0 whatever it finds |
| 1 | keep the old file. With `.failed` in the new name, a check failed; with `.unchecked`, one could not finish, and the last lines say what to run |
| 2 | a file, an argument or a download can not be used |
| 3 | refused: not a model for this tool, or not with these options. From `replace`: the new file needs another name. No model is written |
| 4 | a fault of this tool |

`compare` has its own, for [right answers](SMALLER.md#before-the-new-file-replaces-another) and [languages](LANGUAGES.md). `look`, `sixteen` and `test` take `--json`; `ask`, `choose`, `compare`, `draft`, `file`, `model`, `replace` and `tune` take it with a file name.

## Other pages

- [MADE.md](MADE.md): files on Hugging Face made this way, and how to make them again.

## Without a clone

```sh
uv tool install "git+https://github.com/john-rocky/hf-to-litertlm#subdirectory=tools/fast"
litertlm-fast look OLD.litertlm
litertlm-fast file OLD.litertlm NEW.litertlm
```

`litertlm-fast` takes the same commands as `uv run fast.py`. Use the clone for examples that name files of this folder, such as `fast/sample_text_ko_ar.json`. `tune` and `describe` need PyTorch, `describe` also needs Transformers, and `model` rounds on your GPU only with PyTorch: install with `uv tool install --with torch` and the same address, for `describe` with `--with transformers` too. `uv tool upgrade litertlm-fast` gets the latest version.

## Without uv

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python fast.py look MiniCPM5-2B_int4_gptq_v0200.litertlm
```

In the other commands, `.venv/bin/python` stands for `uv run`, `.venv/bin/hf` for `uvx --from huggingface-hub==2.8.0 hf`, and `.venv/bin/litert-lm` for `uvx litert-lm@0.21.0`. For `uv run --with torch`, first run `.venv/bin/pip install torch`.

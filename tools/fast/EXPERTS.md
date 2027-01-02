# A mixture of experts, from its original weights

`model` writes a 4-bit `.litertlm` file of a mixture of experts from the weights on Hugging Face. Such a model holds many small networks, the experts, and uses a few for each token. With Nemotron-Labs-Cascade-3-30B-A3B, the file of the command below replied 1.19 times as fast as the file on the model's LiteRT page, and read prompts 1.51 times as fast (Apple M5 Max, December 2026). That file needs LiteRT-LM 0.21.0 or later and a GPU that holds all of it.

Run this in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py model nvidia/Nemotron-Labs-Cascade-3-30B-A3B cascade3.litertlm --bits 4 --rounding text --output-bits 4 --table 4 --form products.fp16 --form steps.short --form mamba_input.joined --context 8192
uvx litert-lm@0.21.0 run cascade3.litertlm --backend gpu --prompt "What is the capital of France?"
```

This downloads 63 GB and writes a file of 15.9 GB. Keep 115 GB of disk free. With `--bits 4 --rounding text` alone, an earlier version of the tool took seven hours with 12 threads of a busy Linux server, and 29 GB of memory.

## How it compares

| Model | Size | Reply, tokens a second (times as fast) | Prompt, tokens a second (times as fast) | Short calculations right | Word problems right |
|---|---|---|---|---|---|
| [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B), [older file](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/nemotron_labs_cascade3_30b_a3b_mixed_int4v2_ekv4096_gpu_v0210.litertlm) | 20.1 GB | 114.9 | 1,268 | 1,946 of 2,000 | 270 of 300 |
| new file | 15.9 GB | 136.7 (1.19) | 1,911 (1.51) | 1,957 of 2,000 | 279 of 300 |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), [older file](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT/blob/main/MiniCPM5-15B-A2.5B_gpu_fp32.litertlm) | 8.3 GB | 118.5 | 2,003 | 1,930 of 2,000 | 283 of 300 |
| new file | 7.6 GB | 140.1 (1.18) | 2,037 (1.02) | 1,999 of 2,000 | 289 of 300 |

GPU of an Apple M5 Max with 64 GB, macOS 27.3.1, LiteRT-LM 0.21.0, December 29 and 30, 2026: 1,024 prompt and 128 reply tokens, the median of six replies, the files in turn. Right answers: LiteRT-LM 0.21.0, always the most likely token. The short calculations were asked with thinking off. Cascade-3 got the word problems with thinking on and at most 3,000 tokens, MiniCPM5 with thinking off and at most 1,500.

The new Cascade-3 file had fewer word problems right on a longer list: of the 1,319 questions of GSM8K, with thinking off, it had 1,189 right and the older file 1,203.

MiniCPM5-15B-A2.5B was written with `--bits 4 --rounding text` alone.

## Which models it takes

By the type that `config.json` names, among others:

- `nemotron_h` with experts, such as Nemotron-Labs-Cascade-3-30B-A3B: Mamba-2 layers, a few layers with attention, and experts.
- `minicpm5_moe`: MiniCPM5-15B-A2.5B.
- `qwen3_5_moe`: Qwen 3.5 with experts. MiniCPM-o 5.5 has the same layers.
- `bailing_hybrid`: Ling 3.0 tiny and Moon-Beam 8B-A1B. In 4 bits with `--rounding text`, they had 12 and 11 of 12 short questions right (NVIDIA A100, LiteRT-LM 0.21.0, December 31, 2026). Since January 2, 2027, the tool writes them in another form. In 4 bits on an Apple M5 Max with LiteRT-LM 0.21.0, the new file of Ling 3.0 tiny read a prompt of 1,024 tokens 6.0 times as fast as the earlier one (2,914 instead of 483 tokens a second) and replied 1.1 times as fast (146 instead of 131). Both files had 8 of 8 small tasks right there. We have not timed Moon-Beam. For this form, update the tool and write your file again; `--form kimi.rows` writes the earlier one.

It also takes Inkling 2 Mini, for text alone. **If you wrote your file of it before January 2, 2027, or with a copy of this tool from before that day, update the tool (`git pull`, or `uv tool upgrade litertlm-fast`) and write the file again: with LiteRT-LM 0.21.0 on a computer's GPU, such a file gives wrong answers.** We saw that on an Apple M5 Max. One step in the file was larger than WebGPU allows, and WebGPU refused it, together with the steps that were sent along with it. The new file answered 16 of our 20 questions there, and each answer fitted its question (January 1, 2027). Our limit of 640 or 768 tokens cut three of these answers short. With the other four questions, the thinking used up the limit of 512 to 768 tokens before an answer came. In a file of this model, the routers keep 32-bit numbers. They choose the experts for each token, and rounding a single row can change the choice.

`--spread`, `--kv-cache int8` and [drafts from the chat itself](DRAFTS.md#drafts-from-the-chat-itself) do not take models with experts. [Draft models](DRAFTS.md#which-draft-models-it-takes) can go into a file of MiniCPM5, Qwen 3.5 with experts, LFM2.5 with experts, Inkling 2 Mini or Nemotron 3.5 Lightning, for text alone. With NVIDIA's draft model, a file of Nemotron 3.5 Lightning [replied 1.2 times as fast](DRAFTS.md#which-draft-models-it-takes) on an Apple M5 Max with drafts on as with them off. Our file with drafts for Inkling 2 Mini [was made from one with the fault above](DRAFTS.md#which-draft-models-it-takes).

Prompt and reply share up to 4,096 tokens (4,032 with Cascade-3, MiniCPM5 and Ling) unless you give `--context`. The new Cascade-3 file in the table has 8,192. Without `mamba_input.joined`, its replies were 1% slower with 8,192 than with 4,160, 3.5% with 16,448 and 8% with 32,768.

`--prompt-lengths` sets how many tokens of a prompt the new file reads at once: [when it helps, and what it can do with experts](MEMORY.md#large-models-on-a-phone---prompt-lengths-256).

## Matrices that keep 8 bits

In some models one matrix writes a very long vector into the hidden state at a few tokens, and a later layer takes most of it away again. What 4 bits cost in that matrix then stays behind, and Mamba-2 layers carry it on to every later token. For models with such layers, `model` first looks for these matrices with the original weights, names them, and keeps 8 bits for them.

In Cascade-3 it finds one, and the file grows by 5 MB. We read 260 texts with the finished files on a GPU: news and stories in eleven languages, English novels, Python code. With 4 bits in that matrix too, a token was 9% less likely than with the older file, and 22% in Dutch. With 8 bits, and 40 more texts in Dutch and Arabic, it is 1% on average, 3% in Dutch and in the novels, and 4% in Arabic. Arabic was lower in both sets of texts, by more than chance would give. [LANGUAGES.md](LANGUAGES.md) calls that `BELOW`: for Arabic, keep the older file.

`--long-outputs 4` leaves this out, and `--long-outputs 8` looks in models of other kinds too. MiniCPM5-15B-A2.5B has no such matrix.

## Forms to ask for by name

Give `--form` once for each. `file` keeps them, and it can add the first three to a file that `model` wrote before. If that file asks for 32-bit floats and does not get `products.fp16`, add `--form activations.fp32`.

| Form | What it does | When to use it |
|---|---|---|
| `products.fp16` | The large matrix products run in 16 bits, everything else in 32. With Cascade-3, prompts were 1.36 and replies 1.04 times as fast. **The file runs on a GPU only.** | Where the numbers of a model do not fit into 16 bits. `model` asks for 32 bits then. If `model` stops because a product is too large for 16 bits, build again without this form. |
| `steps.short` | The same sums in fewer steps on the GPU. Replies were 1.01 times as fast. | `nemotron_h` |
| `mamba_input.joined` | The three products at the start of a Mamba layer become one. With Cascade-3, replies were 1.06 times as fast, and prompts as fast as before. | `nemotron_h` |
| `experts.with_dense` | The part of a layer that every token uses is computed together with the experts. No whole file has been timed with it yet, and prompts can get slower. | When that part is exactly one, two, three or four times as wide as an expert. |

## How it is checked

`model` proves the new graph against a plain decoder, reads every weight of the finished file again, and compares scores with the original model on the CPU. With `products.fp16` the CPU computes these products in 32 bits, and if `model` finds no GPU that opens the file, the name ends with `.unchecked.litertlm`. Use that name in the commands here. With `--no-gpu`, the file can keep its plain name although no GPU has opened it. Let your GPU answer before you trust the file:

```sh
uv run fast.py test FOLDER-OF-THE-ORIGINAL cascade3.litertlm --gpu
```

`model` prints this command with the folder in it. On another machine, the original weights have to be there too. When the test has passed, it prints the command that takes `.unchecked` out of the name.

With `--rounding text`, each expert is rounded for the inputs that it sees in a sample text. An expert that the text does not reach is rounded for the inputs of its whole layer.

**More text helps here.** With the sample text, half of the experts of MiniCPM-o 5.5 (40 layers with 256 each) saw fewer than 1,200 tokens. With 557,000 tokens, from the sample text and the texts of the command [`pieces`](LANGUAGES.md) (48 languages, novels and code), it was over 8,300, and the file came about 20% closer to the original on text that neither had seen.

`--text FILE` replaces the sample text and takes up to 589,824 tokens for such a model (98,304 for Ling), as pairs: `[["Question", "Answer"]]`. In the file that `pieces` writes, `given` of each piece can be the question and `rest` the answer. Add the pairs of `fast/sample_text.json`, as we did. [SMALLER.md](SMALLER.md#before-the-new-file-replaces-another) shows how to count right answers, and [LANGUAGES.md](LANGUAGES.md) how to find a language that got worse.

## If something goes wrong

- **The machine runs out of memory:** give fewer `--threads`. Rounding with a text holds one whole layer of the original model.
- **Replies are empty or make no sense:** make the file without `products.fp16`, and tell us.
- **You want other forms or a longer context later:** `--layers-from cascade3.litertlm` takes the rounded layers from the finished file. The new file was then written in about 15 minutes, and checked in two hours more.

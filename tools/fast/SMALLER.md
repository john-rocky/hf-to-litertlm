# A smaller 4-bit file

This makes a smaller 4-bit file from the original model; a `.litertlm` file alone is not enough. [`choose`](CHOOSE.md) tries several forms itself. Run it in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py model openbmb/MiniCPM5-2B smaller.litertlm --bits 4 --rounding text --scales fit --no-draft-file
```

The new file has 1.35 GB, the README's `faster.litertlm`, also in 4 bits, 1.54 GB. On the GPU of an Apple M5 Max, the new file replied at 244 tokens a second, `faster.litertlm` at 235, and one without `--scales fit` at 212. All three read the prompt equally fast. These are medians of six launches each, in turn, with LiteRT-LM 0.21.0, 1,024 prompt and 256 reply tokens. [One scale for a whole row](#one-scale-for-a-whole-row) can reply faster still on a Mac; its answers need more care.

The tool downloads the original model, 5 GB, so have 10 GB of disk free. On a busy 8-core Linux PC, the rest took 34 minutes and 10 GB of memory with `--no-gpu`. On a crowded server it can take hours: from the second layer on, the tool says about how long the others will take. If you stop it before the file is written, the work is lost. A GPU can do [the rounding](TUNE.md) too, and there the same command goes on after a stop.

For each matrix, the tool looks for 4-bit weights with a small error on a sample text. For about two thirds of the weights, 128 share one scale (step size), not 32; the token table has 4 bits, not 8. In models with Mamba-2 layers, [a few other matrices](EXPERTS.md#matrices-that-keep-8-bits) can keep 8 bits.

In models of the Qwen 3.5 family, the output matrix and the token table keep 8 bits. In other models, the tool tries the output matrix in 4 bits on a short text, and keeps 8 bits where 4 would change the next word too much. With 8 bits, each reply token reads more bytes. The file can still be smaller, if the original uses one matrix for both. `--output-bits 4` or `--output-bits 8` skips the trial.

`--scales fit` is for the GPU of a large Mac, such as the M5 Max: in some matrices of this model, 128 weights a scale leave part of it idle. `--scales fit` was not compared with the plain form on a phone or a smaller GPU: there, leave it out (1.33 GB) or time both.

**This example costs right answers.** Asked for nothing but the number, `smaller.litertlm` had fewer short calculations right than `faster.litertlm` ([the whole count](#before-the-new-file-replaces-another)). Where short exact answers matter, keep `faster.litertlm`. `model` gives the original and the new file up to 120 short calculations and refuses a file that clearly loses some; that is too few to show a small loss. [`tune`](TUNE.md) can win back a part.

**Models with fewer than about two billion weights can lose many short calculations in 4 bits:** with plain rounding on a CPU, SmolLM2-360M lost 28 of the 104 that the original had right, and Qwen3-1.7B 16 of 52. `model` prints this count and refuses the file when the loss is clear, as with SmolLM2-360M; for such models, take `--bits 8` (then without this count).

The sample text, 162 question-answer pairs of OpenAssistant oasst2 (Apache 2.0, `fast/sample_text_source.json`), holds no Korean or Arabic. Next to `faster.litertlm`, a token (piece of a word) became 6 to 9% less likely in Korean and 3 to 4% in Arabic.

If you need Korean or Arabic, add `--text fast/sample_text_ko_ar.json` to the command. It adds 30 Korean and 12 Arabic pairs from oasst2 and Cohere's [aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Apache 2.0, `fast/sample_text_ko_ar_source.json`). The file is no larger.

With these pairs, a token became 3.6% more likely in Korean and 1.2% in Arabic next to `faster.litertlm` on an Apple M4 Max, in 80 pieces of text each. [The comparison](LANGUAGES.md) found no loss there, nor in English, German, French, Spanish, Japanese, Russian, English novels, Python, C or Chinese, the lowest at 2% less likely in 20 pieces.

`--text FILE` takes your own pairs instead, in your languages and kinds of text: JSON like `[["Question", "Answer"]]`, at least 12,300 tokens; with fewer than 24,600, `model` warns for this model. At most 98,304 are used. Compare the files on other text than this.

## Before the new file replaces another

```sh
uv run fast.py ask faster.litertlm trusted.replies
uv run fast.py ask smaller.litertlm new.replies
uv run fast.py compare trusted.replies new.replies
```

`ask` puts 2,397 questions to a file on your GPU, each in its own chat: 1,000 short calculations in two wordings, 57 long numbers to copy, 300 word problems from [GSM8K](https://github.com/openai/grade-school-math) (MIT), which it downloads, and 40 requests for a long reply. Without the long ones that took 11 minutes a file on an Apple M4 Max. After a stop, the same command goes on where it was; if the chat template writes the date, only on the same day. Without a GPU, add `--cpu` to both `ask` commands. All questions can then take a day or more. `--sets sums,only --first 400`, added to both, asks 400 of the calculations in both wordings: enough to see a large loss, but not for `CLEAR`.

`compare` goes by the questions that only one of the two files got right, and ends with one word:

| Word | Exit code | What to do |
|---|---|---|
| `CLEAR` | 0 | No clear loss. In the calculations, a loss of 2 in 100 is unlikely; of the word problems, at most 3 in 100 fewer were right. Go on with the steps below |
| `BELOW` | 1 | The new file lost right answers, or more of its replies broke off, or more of its long replies repeat themselves: keep the other |
| `OPEN` | 3 | Too close to tell, or only a part of the questions could be compared. Above the word, `compare` says what to ask next, mostly 1,000 more calculations (`--sets sums2,only2`). Then give `compare` all replies: `trusted.replies new.replies trusted2.replies new2.replies`. If it says `OPEN` again, keep the other file |
| `VOID` | 2 | The replies cannot be compared; the reason stands beside the word or above it |

If the first file given to `compare` itself reaches the limit on more than 5% of the copies, `compare` does not judge the number of cut replies for that set.

On an Apple M4 Max with LiteRT-LM 0.21.0, these two files gave `BELOW`:

| Right answers | `faster.litertlm` | `smaller.litertlm` |
|---|---|---|
| 1,000 calculations, asked for a brief answer | 970 | 976 |
| the same, asked for nothing but the number | 994 | 975 |
| 57 long numbers | 57 | 57 |
| 300 word problems | 265 | 260 |

Do not try more than three new files of one model this way: the best of many looks better than it is. To compare a file with the original model, give `ask` the model's name; that runs on the CPU, much slower, and not with Mamba layers.

After `CLEAR`:

1. Let both read text in your languages, as [LANGUAGES.md](LANGUAGES.md) shows with these two.
2. Give both some questions of your own, of the kind that you need answered.
3. With a GPU, run `uv run fast.py test FOLDER smaller.litertlm --gpu`; `model` prints it with the original model's `FOLDER`. It repeats the checks, asks up to 150 small sums on the GPU, and counts replies that repeat themselves or hold a word very unlikely for the original.

## One scale for a whole row

```sh
uv run fast.py model ibm-granite/granite-4.2-3b mac.litertlm --bits 4 --rounding text --spread --scales row --form attention.rows
```

In the matrices of the layers, all weights of a row then share one scale. The file gets smaller, and the GPU reads fewer bytes for every token.

In many models a few numbers of the hidden state, which each layer hands to the next, are many times larger than the others. The weights that meet them would set the scale of their whole row.

`--spread` first turns the hidden state by one fixed rotation, which spreads the large values over many numbers. The scores stay the same until the weights are rounded. The reply takes no more steps, except in two kinds of models, for which the tool adds a small 8-bit matrix: those with one matrix for the token table and the output, such as Ministral 3 3B, and those that run their layers twice, such as Nanbeige 4.3.

`--form attention.rows` computes the attention in another way. On the GPU of an Apple M5 Max, MiniCPM5-2B replied 1.02 times as fast with it (LiteRT-LM 0.21.0).

On the GPU of a Galaxy S26, a file of Granite 4.2 3B made this way replied 1.15 times as fast as the file that its page gives for the GPU of a phone. The program's own memory peaked at 0.79 GB in place of 1.38, without what the GPU driver holds ([the numbers](README.md#how-much-faster)). We timed no other phone with it: there, time the new file and your present one first, the prompt too.

**Count right answers before you use such a file**, with [`ask` and `compare`](#before-the-new-file-replaces-another). That it finds your texts as likely as before does not show that it still solves problems. Unless `compare` says `CLEAR`, keep your present file, or leave `--scales row` out and ask again: the two matrices that write into the hidden state then keep finer scales.

If you let the model think before it answers, ask that way too: add `--think --tokens 3000` to both `ask` commands. The new file can think much longer, and a calculation that meets its limit counts as wrong: `compare` shows how many were `cut` for each file.

`--spread` does not take models with a norm behind the attention or the feed-forward part (Olmo 2 and 3, LFM3).

## The same model with another setting

With `--rounding text`, the layers take most of the time. When you change only the length of the context (`--context`), the bits of the token table (`--table`) or those of the output matrix (`--output-bits`), name the file that you have:

```sh
uv run fast.py model openbmb/MiniCPM5-2B longer.litertlm --bits 4 --rounding text --scales fit --context 32768 --layers-from smaller.litertlm --no-draft-file
```

The tool then copies the rounded layers from `smaller.litertlm`. On a Linux PC with 8 cores, their rounding had taken 24 minutes, and the new file was written in half a minute. With the longer context, the checks took 35 minutes and 26 GB of memory.

With a context above 4,096 tokens, the file asks a GPU for sums in 32 bits and needs LiteRT-LM 0.21.0; with `--path cpu` it does neither. In 16 bits, this model repeated 1 of 9 numbers from texts of 11,000 words on an NVIDIA RTX PRO 6000, and all 9 with such sums. An Apple M5 Max repeated all 9 either way, and read 1,024 prompt tokens 11% slower with them. An older file from `model` gets them with `file OLD NEW --form activations.fp16_fp32_accum --gpu`.

Give all other options as before: the tool refuses a file rounded in another way. Use the file as `model` wrote it, not one that `file` has changed since. A file with `--kv-cache int8` cannot reuse layers: write it from the start.

Another chat template works too (`--template FILE`), as long as the sample text reads the same with it.

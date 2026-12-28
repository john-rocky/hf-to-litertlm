# A smaller 4-bit file

This makes a smaller 4-bit file from the original model; a `.litertlm` file alone is not enough. Run it in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py model openbmb/MiniCPM5-2B smaller.litertlm --bits 4 --rounding text --scales fit
```

The new file has 1.35 GB, the README's `faster.litertlm` 1.54 GB: the same model in 4 bits. On the GPU of an Apple M5 Max, the new file replied at 244 tokens a second, `faster.litertlm` at 235, and one without `--scales fit` at 212. All three read the prompt equally fast. These are medians of six launches each, in turn, with LiteRT-LM 0.21.0, 1,024 prompt and 256 reply tokens. [One scale for a whole row](#one-scale-for-a-whole-row) can reply faster still on a Mac; its answers need more care.

The original model, 5 GB, is first downloaded into the Hugging Face cache, so have 10 GB of disk free. On an 8-core Linux PC that was busy with other work, the rest took 32 minutes and 10 GB of memory with `--no-gpu`.

For each matrix, the tool looks for 4-bit weights with a small error on a sample text. For about two thirds of the weights, 128 share one scale (step size), not 32; the token table has 4 bits, not 8. In models of the Qwen 3.5 family, the token table and the output matrix keep 8 bits; `--output-bits 8` does the same for any other model.

`--scales fit` is for the GPU of a large Mac, such as the M5 Max: in some matrices of this model, 128 weights a scale leave part of it idle. `--scales fit` was not timed on a phone or a smaller GPU: there, leave it out (1.33 GB) or time both.

**Answers can change, and the checks are too small to tell how much.** The sample text, 162 question-answer pairs of OpenAssistant oasst2 (Apache 2.0, `fast/sample_text_source.json`), holds no Korean or Arabic. Next to `faster.litertlm`, a token (piece of a word) became 6 to 8% less likely in Korean and about 4% in Arabic.

If you need Korean or Arabic, add `--text fast/sample_text_ko_ar.json` to the command. It adds 30 Korean and 12 Arabic pairs from oasst2 and Cohere's [aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) (Apache 2.0, `fast/sample_text_ko_ar_source.json`). The run takes longer, but the file is no larger. Next to `faster.litertlm` on an Apple M4 Max, a token then became 3.6% more likely in Korean and 1.2% in Arabic, in 80 pieces of text each. [The comparison](LANGUAGES.md) found no loss there, nor in English, German, French, Spanish, Japanese, Russian, English novels, Python, C or Chinese, the lowest at 2% less likely in 20 pieces.

Before the new file replaces another:

1. Let both read text in your languages, as [LANGUAGES.md](LANGUAGES.md) shows with these two.
2. Ask both 100 or more questions of your own. If the new one gets clearly fewer right, keep the other.
3. With a GPU, run `uv run fast.py test FOLDER smaller.litertlm --gpu`; `model` prints it with the original model's `FOLDER`. It repeats the checks, asks up to 150 small sums on the GPU, and counts replies that repeat themselves or hold a word very unlikely for the original.

`--text FILE` takes your own pairs instead, in your languages and kinds of text: JSON like `[["Question", "Answer"]]`, at least 12,300 tokens (24,600 for this model); at most 98,304 are used. Compare the files on other text than this. What your own pairs gain is not measured.

## One scale for a whole row

```sh
uv run fast.py model ibm-granite/granite-4.2-3b mac.litertlm --bits 4 --rounding text --spread --scales row --form attention.rows
```

In the matrices of the layers, all weights of a row then share one scale; the token table and the output matrix keep one for 32 weights. The file gets smaller, and the GPU reads fewer bytes for every token.

In many models a few numbers of the hidden state, which each layer hands to the next, are many times larger than the others. The weights that meet them would set the scale of their whole row. `--spread` first turns the hidden state by one fixed rotation, and then no number stands out. The scores stay the same until the weights are rounded. The reply takes no more steps, except in a model with one matrix for the token table and the output, such as Ministral 3 3B: there the tool adds a small 8-bit matrix.

`--form attention.rows` computes the attention in another way. On the GPU of an Apple M5 Max, MiniCPM5-2B replied 1.02 times as fast with it (LiteRT-LM 0.21.0).

We timed files made this way on Macs only. On a phone, time the new file and your present one first, the prompt too.

**Count right answers before you use such a file.** That it finds your texts as likely as before does not show that it still solves problems: ask it and the file that you use now the same 300 or more questions, a few hundred short calculations among them (`What is 17 + 25? Reply with the number only.`). If it gets clearly fewer right, keep your present file, or leave `--scales row` out and ask again: the two matrices that write into the hidden state then keep finer scales.

If the model thinks before it answers, allow long replies: the new file can think much longer, and a reply that meets its limit can come back empty. Compare the length of the thoughts too, on the GPU or CPU that you will use.

`--spread` does not take models with a norm behind the attention or the feed-forward part (Olmo 2 and 3, LFM3), or models that run their layers twice (Nanbeige 4.3).

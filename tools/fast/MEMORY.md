# Less memory while a file runs

Three options can lower the memory that a file needs while it runs. None of them changes the size of the file by much. Run the commands in the folder `tools/fast` of the [README](README.md).

## Long conversations: `--kv-cache int8`

To answer, a model keeps some numbers for each word, or part of a word, that it has read. They are called the key and value cache. In a long chat they take a lot of memory. This stores them in 8 bits (`--rounding text` is there because plain rounding costs this model right sums):

```sh
uv run fast.py model openbmb/MiniCPM5-2B small.litertlm --bits 4 --rounding text --scales 32 --kv-cache int8
```

Where a GPU keeps each number in 16 bits, this halves their space. With room for 32,768 tokens (`--context 32768`) on the GPU of an Apple M5 Max, a file of [G9v3-3B](https://huggingface.co/ai9stars/G9v3-3B) in 4 bits took 3.43 GB of memory at most with the option and 4.25 GB without it. Its replies did not get faster: after 16,384 tokens it wrote 134 tokens a second with the option and 132 without. The new file needs LiteRT-LM 0.21.0 or later. Models with a sliding window are refused. For short chats with room to spare, leave the option out.

It does not work with experts, Mamba layers, pictures, drafts, `tune` or `--layers-from`; the tool says so. Even with this cache, the output matrix can have 4 or 8 bits.

**It can cost right answers.** The tool reads sample text to see how large the numbers get, and leaves some room above that. Still larger ones are cut off later. On an NVIDIA A100 (LiteRT-LM 0.21.0, December 31, 2026), MiniCPM5-2B in 4 bits answered about as well with the option as without it: 1,952 of 2,000 short calculations right against 1,949, 267 of 300 word problems against 271, and 110 of 240 questions about things said earlier in the chat against 104.

The smaller Qwen3-0.6B lost some: 143 of 300 word problems against 155, and 40 of its 240 replies about the chat were cut at the limit of 80 tokens, against 23. So let both files [answer the same questions](SMALLER.md#before-the-new-file-replaces-another) before you keep the new one, and ask once more with `--sets facts`, the questions about the chat.

## Let the app choose the room: `--context open`

The room for prompt and answer is usually fixed in the file. With `--context open`, for `model` and `file`, the app that opens the file chooses it, and a shorter one takes less memory:

```sh
uv run fast.py file OLD.litertlm NEW.litertlm --context open
```

The app can ask for any multiple of four, from the length of the shortest prompt graph (128 in files that `model` writes now, if you do not name others) up to the room of OLD. The command prints both numbers. OLD needs room for a multiple of 256 tokens. For `model`, `--context open:8192` sets the most that an app can ask for, give or take a few tokens.

## Large models on a phone: `--prompt-lengths 256`

A file can hold several graphs that read a prompt, one for each length. With `--prompt-lengths 256`, for `model` and `file`, the new file holds one, like the phone file of [SmolSwarm-9B](https://huggingface.co/litert-community/SmolSwarm-9B). It reads 256 tokens at a time. A short question takes as long as one of 256 tokens. We did not measure the saving. For a model with Mamba-2 layers, `file` also needs `--form mamba.step`, because the new graph of these layers asks a GPU for 32-bit floats.

Use it before you add a draft model. A later `file` keeps the lengths. For a file with experts, `file` can only choose among the lengths that the file already has. `model` can write others that fit the context.

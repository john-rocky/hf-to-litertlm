# Let the tool look for a smaller file

`model` with `--bits 4` [does this by itself](README.md#from-the-original-model), for most models with the forms `row` and `down`. `choose` has more options: a file of your own as the yardstick, other forms, a CPU.

`choose` writes a careful 4-bit file of a model, tries forms that are smaller or faster, and keeps the first that reads and answers about as well. It can take many hours. Run it on the machine where you will use the file, in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py choose openbmb/MiniCPM5-2B best.litertlm
```

For this model it took 7.5 hours on a shared NVIDIA A100 (LiteRT-LM 0.21.0, December 2026). It dropped one form, which lost short sums, and chose the next: 6% smaller than the careful file, 1,982 of 2,000 short calculations right against 1,949, and 263 of 300 word problems against 271, which is within chance (p = 0.18).

It needs the original model, by its name on Hugging Face or as a folder, and room for that download, two files and one in the making. It says how much disk, memory and time it expects as it goes.

It takes files for text alone. Of a model that also takes pictures or sound, it writes and compares the text part. It does not take Inkling 2 or the models that read documents, such as Granite Docling and DeepSeek-OCR. Give the new file, and the report of `--json`, names that do not exist yet.

## What it does

1. It writes a careful 4-bit file and checks it. This file is the yardstick. When plain rounding loses answers, as with this model, it writes the file again with rounding by text, which takes longer.
2. It writes another form. On a GPU the order is `row`, `down`, `fit`. `row` has [one scale for a whole row](SMALLER.md#one-scale-for-a-whole-row) of a matrix, `down` has the same but finer scales in one matrix of each layer, and [`fit`](SMALLER.md) chooses the scales matrix by matrix. With `--cpu` it tries `fit` first, using two products for attention where possible.
3. It times both files in turn, three times each. The new one goes on if even its slowest reply beats the yardstick's fastest, or if it is at least 5% smaller.
4. Both files read text, then answer questions. Only `CLEAR` in both can win. A form that has lost for certain is not asked the rest. When a comparison asks for more, the command goes on with new texts or the next thousand calculations, as long as the tool has some. If the answer stays `OPEN`, the form is dropped.
5. The first form that passes becomes `best.litertlm`. If none passes, you get the yardstick. The command ends with 0 either way. Its table gives the size, the speeds, the right, cut and broken replies, and the reason for each form that it tried. If the yardstick itself fails its checks, the command stops there with 1 and prints no table.

Try three forms at most for one model, even across runs. With more, the winner looks better than it is.

## Options

| Option | |
|---|---|
| `--from OLD.litertlm` | takes a file that you already trust as the yardstick. The original weights are still needed |
| `--forms down,fit` | the forms and their order |
| `--kinds en,fr,python` | the kinds of text to read |
| `--think` | lets the model think before it replies |
| `--cpu` | writes, times and asks for a CPU. Asking can take a long time. It writes with `--path cpu`, and the 8-bit file that we timed [replied more slowly in that form](README.md#before-you-use-the-new-file) in most tests, on a Mac and on x86 computers under Linux and Windows |
| `--hours H` | starts no new form that is expected to need more than the time left. A form that has begun can take longer |
| `--first 2` | asks only the first questions of each set. That can show a loss, but it cannot qualify a smaller file |
| `--kv-cache int8` | stores what the model remembers of the chat in 8 bits, in every file that it writes, but not in the one from `--from`: [what that saves and costs](MEMORY.md) |
| `--keep-all` | keeps the files that were dropped |
| `--json report.json` | writes the decision, the measurements and the reasons into a file |

## If it stops

- **After a stop, repeat the same command.** Finished steps are not done again. Keep the folder `best.litertlm.work` beside the file, or name one with `--work`, and leave it on the same machine. If the disk was full, make room first.
- **The chat template names the date:** replies of two different days are not compared. The command asks the older ones again.
- **Your GPU cannot run the yardstick:** repeat the command with `--cpu`, or take the file that the message names to another machine and give it there with `--from`.
- **Your GPU is in another machine:** write the yardstick here and take it there for `--from`, or write all files here with the commands in [SMALLER.md](SMALLER.md) and compare them there.

If your task needs exact answers of another kind, check those yourself before you replace a file.

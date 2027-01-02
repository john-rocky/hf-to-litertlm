# Let the tool look for a smaller file

`model` with `--bits 4` [does this by itself](README.md#from-the-original-model), for most models with the forms `row` and `down`, takes a file that is only a little smaller (step 3 below), and measures the answers against an 8-bit file. `choose` has more options: a file of your own as the yardstick, other forms, a CPU.

`choose` writes a careful 4-bit file of a model, tries forms that are smaller or faster, and keeps the first that reads and answers about as well. It can take many hours. Run it on the machine where you will use the file, in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py choose openbmb/MiniCPM5-2B best.litertlm
```

For this model it took 7.5 hours on a shared NVIDIA A100 (LiteRT-LM 0.21.0, December 2026). It dropped one form, which lost short sums, and chose the next: 6% smaller than the careful file, 1,982 of 2,000 short calculations right against 1,949, and 263 of 300 word problems against 271, which is within chance (p = 0.18).

Give a Hugging Face name or a checkpoint folder. Allow the download and three model files, plus any rejected files kept by `--keep-all`.

It takes files for text alone. Of a model that also takes pictures or sound, it writes and compares the text part. It does not take Inkling 2 or the models that read documents, such as Granite Docling and DeepSeek-OCR. Give the new file, and the report of `--json`, names that do not exist yet.

## What it does

1. It writes a careful 4-bit file and checks it. This file is the yardstick. When plain rounding loses answers, as with this model, it writes the file again with rounding by text, which takes longer.
2. It writes another form. On a GPU the order is `row`, `down`, `fit`. `row` has [one scale for a whole row](SMALLER.md#one-scale-for-a-whole-row) of a matrix, `down` has the same but finer scales in one matrix of each layer, and [`fit`](SMALLER.md) chooses the scales matrix by matrix. With `--cpu` it tries `fit` first, using two products for attention where possible.
3. It times both files in turn, three times each. With `choose MODEL NEW`, the new one goes on if even its slowest reply beats the yardstick's fastest, or if it is at least 5% smaller. There is no limit on how much slower a full turn can be. With `model`, a form goes on if it replies faster, or if it is smaller and replies and reads at least 0.97 times as fast. In both cases `model` also checks that a turn of 256 prompt and 64 reply tokens takes at most 3% longer.
4. Both files read text, then answer questions, at the same time if the GPU has room for both. Only `CLEAR` in both can win. A form that has lost for certain is not asked the rest. When a comparison asks for more, the command goes on with new texts or the next thousand calculations, as long as the tool has some. If the answer stays `OPEN`, the form is dropped.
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

- **After a stop, repeat the same command.** The tool checks saved steps. Keep the folder `best.litertlm.work` beside the file, or name one with `--work`, and leave it on the same machine. If the disk was full, make room first.
- **The chat template names the date:** replies of two different days are not compared. The command asks the older ones again.
- **Your GPU cannot run the yardstick:** repeat the command with `--cpu`, or take the file that the message names to another machine and give it there with `--from`.
- **Your GPU is in another machine:** write the yardstick here and take it there for `--from`, or write all files here with the commands in [SMALLER.md](SMALLER.md) and compare them there.

If your task needs exact answers of another kind, check those yourself before you replace a file.

## Count on one GPU, time on another

Counting right answers can take many hours and wants a large GPU. The speed has to be measured on the machine where the file will run. So the work can be split.

**1. On the machine with the large GPU:**

```sh
uv run --with torch fast.py choose MODEL FOLDER --for-another-gpu
```

`--with torch` lets this GPU do the rounding too. FOLDER then holds `careful.litertlm` and every form that read and answered about as well. Nothing is timed. `forms.json` is written last: once it is there, the folder is complete. Leave room for the download and up to nine model files. After a stop, repeat the same command on the same machine. It goes on from `FOLDER.work`, which lies beside FOLDER unless `--work` names another place.

**2. Copy FOLDER to the other machine.** `FOLDER.work` stays behind.

**3. On the machine that will use the file:**

```sh
uv run fast.py choose --from-folder FOLDER NEW.litertlm
```

This needs a GPU and the same version of LiteRT-LM, but neither the original model nor PyTorch. It checks the copies, lets every file write a short reply, and times each form in turn with the careful file. The questions are not asked again. In each pair, both files are timed three times. A form stays in if its slowest replies are faster than the careful file's fastest ones, or if it is smaller and replies and reads at least 0.97 times as fast. Either way, a turn of 256 prompt and 64 reply tokens may take at most 3% longer. Of these you get the one with the fastest replies, and the careful file if none is left. Leave room for one more file. After a stop, repeat the same command.

FOLDER has to be new or empty in the first command, and NEW and the report of `--json` need names that do not exist yet.

**To time the files on an arm64 Android phone**, turn on USB debugging, connect by USB and authorize the computer.
Use the serial number from `adb devices`. Leave the phone alone until the command finishes.

Build LiteRT-LM 0.21.0 from a clone of the [LiteRT-LM repository](https://github.com/google-ai-edge/LiteRT-LM): `git checkout v0.21.0` first, because the main branch is another version.
Follow its `docs/getting-started/build-and-run.md` with target `//runtime/engine:litert_lm_advanced_main` and `--config=android_arm64`.
Put `bazel-bin/runtime/engine/litert_lm_advanced_main` and the .so files of `prebuilt/android_arm64` together in PROGRAM_FOLDER on this computer.

```sh
uv run fast.py choose --from-folder FOLDER NEW.litertlm --phone SERIAL --phone-program PROGRAM_FOLDER
```

Add `--adb FILE` to give the path to adb. The tool copies the program, libraries and up to two models at a time into `/data/local/tmp/fast-…` and removes that folder afterwards.
It installs nothing and changes no settings. The phone needs room for the program, two models and 8 GiB more. We have tried this on one phone, a Pixel 8a. Allow at least three minutes per pair plus time for copies, cooling and one short question on the phone.
After a stop, repeat the same command with the same phone to remove any leftover folder and resume. Keep `NEW.litertlm.work` until then: it holds the name of that folder.
The other GPU still counts the answers. If the file identifies its model family (such as MiniCPM5), count answers for `row` and `down` on a GPU other than Apple's with `--for-another-gpu`.
If unsure, use that GPU for both files because the phone can round their inputs differently.

## Reply attention on this GPU

The same weights can compute the attention of a reply token in three ways, and which one is fastest depends on the GPU and the version of LiteRT-LM. This command writes the other ways, times them against your file and keeps the fastest:

```sh
uv run fast.py choose --same-weights OLD.litertlm NEW.litertlm
```

It needs no original model and no download. OLD is a finished text file whose layers share keys among heads, without a draft model, pictures or sound. It does not take decoders with a sliding window, short convolutions, Mamba-2 layers, attention sinks, low-rank queries, or linear or latent attention. If OLD is the fastest already, the command says so and writes no model.

Like `file`, this command can also mend line ends before an emoji and put the end tokens last in the stop list so that a reply keeps its last mark.

**What counts as faster.** Each new file takes turns with OLD, three times each. All its replies have to be faster than all those of OLD, and a turn of 256 prompt and 64 reply tokens may take at most 3% longer. If the two fastest files overlap, they and OLD take turns once more, and one that no longer beats OLD is dropped. A tie goes to OLD, then to the smaller file.

**What is checked.** The weights are the same numbers as before. The GPU then reads the same texts with both files, also behind 512 and 2,048 tokens where they fit. Every most probable token has to agree, and the log scores may differ by at most 0.30 for a token and 0.03 on average for a text. Both files also write 24 tokens on their own, and the first eight have to be the same. What could not be settled rules a file out. `--json REPORT` keeps the lengths, the counts and the texts that were left out.

Leave room for three more files of this size beside NEW. Each run starts from the beginning. The command removes its temporary folder when it ends, also after Ctrl-C. If the machine went down, the next run names the folder that is left, and you can delete it.

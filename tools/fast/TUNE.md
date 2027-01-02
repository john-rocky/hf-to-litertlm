# Rounding and learning on a GPU

`model` calculates on your processor. With PyTorch it can round by text on your GPU, an NVIDIA one or that of a Mac. On an NVIDIA GPU, `tune` lets a 4-bit file that lost answers learn from the original model. Run both in the folder `tools/fast` of the [README](README.md).

## `model` on a GPU

```sh
uv run --with torch fast.py model ai9stars/G9v3-3B g9.litertlm --bits 4 --rounding text --device cuda
```

G9v3-3B took 14 minutes on an NVIDIA RTX PRO 6000, 5 of them for the rounding. Use `--room 12` to allow 12 GB for the calculation. If the rounding is interrupted, repeat the command. Finished layers wait beside the new file in a folder ending in `.layers`. Without `uv`, install PyTorch into the `.venv` of the README (`.venv/bin/pip install torch`) and write `.venv/bin/python` for `uv run --with torch`.

[SMALLER.md](SMALLER.md) explains the other options, and what a smaller file can lose.

## When a lighter file loses answers: `tune`

Rounding leaves every matrix a little off, and the errors add up from layer to layer. `tune` takes the 4-bit file that `model` wrote and lets its numbers learn from the original, so that both choose the next word alike more often. Size and speed stay the same.

```sh
uv run --with torch fast.py tune g9.litertlm g9-tuned.litertlm --original ai9stars/G9v3-3B --device cuda
```

`--device` takes `cuda` or `cpu`, and `--room` works as with `model`. The default is `cpu`, which is only for very small models: there it learns from less text, without requests and calculations, in 192 steps. A model of 3 billion weights took 25 minutes on an NVIDIA RTX PRO 6000 with `--room 16`. With `--room 12`, its layers learn in two groups, one after the other, which takes longer.

First the original writes: texts of its own, answers to requests in 18 languages, and short calculations. The sample talks supply the rest, or your own pairs with `--text FILE`. Then 300 steps for each group of layers move the 4-bit numbers, one factor for every row, and the norms. In an expert, only the factors of the rows learn. About one piece in eight is held back. The new file is written only if it came closer to the original on those.

After a stop, repeat the same command, and keep `NEW.tune` and `NEW.tune.json` beside the output until the checks finish. If `tune` cannot tell that it wrote the saved text in `NEW.tune.json`, it leaves the file alone. Use another output name to start again. `--no-test` leaves out the checks that take long for a large model.

`tune` takes 4-bit files with [8-bit matrices](EXPERTS.md#matrices-that-keep-8-bits) in their layers and leaves the codes and scales of those matrices unchanged. It refuses Olmicro, files written with `--kv-cache int8`, those of Dory 2.0 and those of models whose experts have two matrices instead of three, such as Nemotron-H.

What it gave with [G9v3-3B](https://huggingface.co/ai9stars/G9v3-3B), in 1,000 short calculations (LiteRT-LM 0.21.0, NVIDIA RTX PRO 6000):

| file | "Answer briefly." | "Reply with the number only." |
|---|---|---|
| one scale for a whole row | 978 | 953 |
| the same behind `tune` | 987 | 979 |
| a third larger: one scale for 128 weights, output matrix and token table in 8 bits | 987 | 984 |

The first file came from the command for [one scale for a whole row](SMALLER.md#one-scale-for-a-whole-row), with this model's name and `--device cuda`. The last is `G9v3-3B_int4_mac_gpu_v0200.litertlm` on [the model's LiteRT page](https://huggingface.co/litert-community/G9v3-3B).

**Count more than calculations before you keep the new file.** A tuned file can gain calculations and lose names that it was told one message before. These sets ask for such things, in 240 chats in 11 languages and 480 in English:

```sh
uv run fast.py ask g9.litertlm before.replies --sets facts,names
uv run fast.py ask g9-tuned.litertlm after.replies --sets facts,names
uv run fast.py compare before.replies after.replies
```

[SMALLER.md](SMALLER.md#before-the-new-file-replaces-another) has the sets for calculations and long numbers, and says what the last word of `compare` means.

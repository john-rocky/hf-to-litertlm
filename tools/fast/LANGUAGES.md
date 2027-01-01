# Has a file lost a language?

A `.litertlm` file can answer short questions well and still have lost a language, or lose the thread in a longer text. Rounding to 4 bits can do that. Three commands look for it in two files of one model, whatever tool made them: one that you trust and the new one.

Here `faster.litertlm` from the [README](README.md) is trusted and `smaller.litertlm` from [SMALLER.md](SMALLER.md) is new. Run this in the README's folder `tools/fast`, on one machine with a GPU:

```sh
uv run fast.py pieces set1.json --kinds en,zh,ko,ar,novel,python
uv run fast.py read faster.litertlm set1.json trusted1.json
uv run fast.py read smaller.litertlm set1.json new1.json
uv run fast.py compare trusted1.json new1.json
```

`pieces` fetches 20 pieces of text of each kind, always the same ones: news and stories in English and 55 other languages and dialects from [google/wmt24pp](https://huggingface.co/datasets/google/wmt24pp), English novels, and source code. Name those that you need; a wrong name prints the list. `read` writes down how likely the file finds each token (piece of a word) after the first quarter. With this 2B model, that took about four minutes a file on an M4 Max.

With `--json REPORT`, `compare` also writes the devices and the number of pieces into a report, under `coverage`.

`compare` then printed, among other lines:

```
reference faster.litertlm, read by LiteRT-LM 0.21.0 on Apple M4 Max, floats: as the runtime chooses
new       smaller.litertlm, read by LiteRT-LM 0.21.0 on Apple M4 Max, floats: as the runtime chooses
set 1     120 pieces, 29,949 tokens; new minus reference:
kind       pieces   a token   lower in   chance by signs, by size
en             20    +0.001     9 of 20      0.82       0.91
zh             20    -0.029    15 of 20     0.041     0.0084
ko             20    -0.079    19 of 20     4e-05    3.8e-06  LOWER
ar             20    -0.036    16 of 20     0.012    0.00046  LOWER
novel          20    -0.018    13 of 20      0.26       0.13
python         20    -0.021    13 of 20      0.26      0.097
...
OPEN      ko, ar looked lower in the last set: read set 2 with both files.
```

`a token` is the mean difference in the logarithm of a token's chance, new minus trusted, with the same weight for every piece: Korean, at -0.079, is about 8% less likely. `LOWER` marks a kind more than 0.03 lower, and more than chance would give.

| Word | Exit code | What to do |
|---|---|---|
| `CLEAR` | 0 | No loss was found in these texts. Still ask both files your own questions |
| `OPEN` | 3 | No verdict yet, mostly because a kind looked lower. Let both files read the next set, with the kinds that the last line names (`pieces set2.json --set 2 --kinds ko,ar`), and give `compare` all readings: `trusted1.json new1.json trusted2.json new2.json` |
| `BELOW` | 1 | A kind was lower in two sets: for such text, do not let the new file replace the old one |
| `LOST` | 1 | In one piece the new file finds the whole text, or many tokens from some place on, far less likely: do not let it replace the old one |
| `VOID` | 2 | The readings can not be compared; the reason follows, such as another GPU or version of LiteRT-LM |

Here the second set gave `BELOW`: for Korean and Arabic, `smaller.litertlm` must not replace `faster.litertlm`. A file made with Korean and Arabic pairs in the sample text gave `CLEAR`: [SMALLER.md](SMALLER.md) has the command.

For a model that knows only its own chats, add `--front TEXT` to both `read` commands, with the beginning of a chat as `TEXT`, without the model's start token. Without a GPU, add `--cpu` to both; that is much slower: reading 120 pieces with MNN-Pocket-0.3B took over half an hour a file on a busy Linux server.

`read --plain` and `read --original MODEL` compute on a CPU in 32-bit floats, with the numbers in the file or the author's weights. For a model with experts, or with layers that keep a state, `--plain` also needs `--original MODEL`: it then takes the settings from there and the numbers from the file. `compare --stronger` is for this pair, original first: it shows what the rounding cost, not what a GPU does. It judges single pieces only, so read the differences yourself, also after `CLEAR`. Beside a GPU reading, both give `VOID`.

None of this measures speed or right answers. To count right answers, see [`ask`](SMALLER.md#before-the-new-file-replaces-another).

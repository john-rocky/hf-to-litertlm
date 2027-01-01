# A file that also reads pictures

Many models have an encoder for pictures beside the language model. For [these models](#which-models-it-takes), `model --pictures` builds it from the original weights and puts both into one `.litertlm` file. LiteRT-LM 0.21.0 and later run it. [The list](#which-models-it-takes) says which files have run on a GPU.

This writes a file that turns a picture of a page into text, and lets it read one. Run it in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py model lightonai/LightOnOCR-3-0.8B reader.litertlm --bits 8 --pictures --picture-cells 1564
uvx litert-lm@0.21.0 run reader.litertlm --backend gpu --vision-backend gpu --attachment page.png --prompt " "
```

LightOnOCR-3 needs no question, only the picture. With an empty prompt, `run` gives no answer, so give it a space. For other models, write your question there. Without a GPU, write `cpu` for `gpu` both times.

In Python:

```python
import litert_lm

gpu = litert_lm.Backend.GPU()
with litert_lm.Engine("reader.litertlm", backend=gpu, vision_backend=gpu, max_num_images=1) as engine:
    with engine.create_conversation() as chat:
        reply = chat.send_message({"role": "user", "content": [{"type": "image", "path": "page.png"}]})
        print("".join(part.get("text", "") for part in reply["content"]))
```

**Try pictures of your own whose answer you know, before others get the file.** The tool does not ask the model about a picture.

## How well the files read

| Model | Bits | Size | Letters wrong on eight drawn pages |
|---|---|---|---|
| [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) | 8 | 0.89 GB | 3 of 7,682 |
| [LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B) | 8 | 1.03 GB | 0 of 7,682 |
| [LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | 4 | 3.03 GB | 0 of 7,682 |
| [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B) | 8 | 1.03 GB | 0 of 7,682 |
| [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0), `--picture-grid 3x2` | 4 | 1.01 GB | 29 of 7,682 (a CPU, and the GPU of an Apple M5 Max) |
| [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR), [pages laid out first](#deepseek-ocr-lay-out-the-page-first) | 8 | 3.38 GB | 628 of 7,682 (a CPU), all in the list of part numbers: the file writes its table as two, one below the other, as the original program does. 0 of 6,742 on the other seven pages |

The pages were a letter, a receipt, two columns, small print, a form, a notice in Japanese, a table and a list of part numbers. A program drew them, so every letter is known. NVIDIA A100 where the table names no CPU, LiteRT-LM 0.21.0, December 31, 2026 to January 1, 2027.

Real pages are harder: on 120 pages from [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), the 0.8B file passed 392 of 596 checks, and the original weights in 16 bits 389. These were 24 pages each of old scans, columns, headers and footers, small print, and tables. Both were stopped at 2,048 tokens a page, which cut about one reply in five.

[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) in 4 bits (2.56 GB) is no page reader. It had 11 of 11 questions about drawn pictures right, on a CPU. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) in 4 bits (3.03 GB), with 400 cells, had the same 11 right on the A100.

## How long a page takes

| Model | A page | Before the first word |
|---|---|---|
| LightOnOCR-3-0.8B, 8 bits | 2.1 s | 0.6 s |
| LightOnOCR-3-1B, 8 bits | 4.8 s | 3.3 s |
| LightOnOCR-3-4B, 4 bits | 6.2 s | 2.1 s |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, the eight drawn pages, December 31, 2026.

## How large a picture may be

The encoder cuts a picture into cells, of 32 by 32 pixels in Qwen 3.5 and 28 by 28 in Pixtral. Each cell becomes one token of the prompt (Pixtral adds one for each row of cells). `--picture-cells` sets the largest number: `phone` for 196 (the default for Qwen 3.5, Qwen3-VL and Pixtral), `computer` for 784, or your own number. LiteRT-LM makes every picture as large as this number allows, small ones too.

- **Pages with small print** need many cells. The LightOnOCR files of the table have 1,564, those of the two 1B models 2,145.
- **More cells cost time and memory**, and more than in proportion: every part of the picture looks at every other part. `model` prints an estimate of the memory. If a GPU has too little, `--form picture_tiles.small` computes the picture in smaller pieces, for Qwen 3.5, Qwen3-VL and Pixtral. It can take longer, and we have not measured it on a GPU.
- **The tokens of the picture share the context** with the question and the answer. `--context` makes it longer.

**Do not go below the full size for real pages.** With 784 cells, the 0.8B file passed 301 of the 596 checks, and 392 with 1,564: it left passages out, wrote words that are not there, or repeated itself. (With 784 cells, 26 of the 120 pages were read on the A100 and 94 on a CPU.) The eight drawn pages did not show this. On a CPU they had 3 letters wrong with both sizes, and 1.2 percent of the letters with 256 cells.

### Several sizes in one file

The weights are stored once, so this file is hardly larger:

```sh
uv run fast.py model lightonai/LightOnOCR-3-0.8B sizes.litertlm --bits 8 --pictures --picture-cells 256,784,1564
```

LiteRT-LM takes the smallest size that holds the picture. When the program names no number, that is the largest size, or the one that `--picture-default` named when the file was written. Name a number where less is enough, for example to ask what a photo shows. In the Python example above, open `sizes.litertlm` and write `engine.create_conversation(visual_token_budget=256)`.

On the M5 Max, with `visual_token_budget=256`, the first word about a page came after 0.09 s from this file, and after 0.47 s from the file with 1,564 cells alone.

If you named a smaller size with `--picture-default`, LiteRT-LM does not open the larger ones. That saves memory. A program that wants a larger one gives its number twice: `max_vision_tokens_per_image=1564` to `litert_lm.Engine`, and `visual_token_budget=1564` to `create_conversation`.

## Which models it takes

- **The encoder of Qwen 3.5:** models built like Qwen 3.5, such as Qwen3.5-4B, LightOnOCR-3-0.8B and LightOnOCR-3-4B. All three have run on a GPU.
- **Qwen3-VL:** the 2B and 4B models. They read pictures; videos are refused. We have run these files on a CPU only.
- **Pixtral:** Ministral 3 (3B and 8B), LightOnOCR-3-1B and LightOnOCR-2-1B. All four have run on a GPU.
- **MiniCPM-OCR 1.0 and MiniCPM-V 4.7:** one view of the picture, or an overview and a fixed grid of 2 to 9 slices, such as `--picture-grid 3x2` for three rows of two. Pictures of another shape are stretched to fit. Ask MiniCPM-OCR `Text Recognition:`. With `3x2`, it read our eight pages equally well on a CPU and on the GPU of an Apple M5 Max. We have run MiniCPM-V 4.7 on a CPU only. **If you wrote your file with a grid before January 2, 2027, or with a copy of this tool from before that day, update the tool and write the file again: with LiteRT-LM 0.21.0 on a computer's GPU, such a file can misread the picture.** On the same Mac, an earlier `3x2` file of MiniCPM-OCR read none of our eight pages right. The fault was the same as in [the files of Inkling 2 Mini](EXPERTS.md#which-models-it-takes). MiniCPM-V 4.7 1B needs `--rounding text` in 4 bits: with plain rounding, `model` refused the file, because it lost 13 of 117 short calculations.
- **DeepSeek-OCR, Unlimited-OCR and Unlimited-SVG:** one size for each file, 256, 656, 856 or 1156 cells. We have run only DeepSeek-OCR, and only on a CPU: [how to use it](#deepseek-ocr-lay-out-the-page-first). A GPU can refuse its encoder.

For any other encoder, `model` says so and writes nothing. If you have finished graphs for one, `--media PARTS` puts them into the file; `fast/media.py` describes the JSON file that names them.

In all of these files, the encoder keeps 8 bits a weight, also with `--bits 4`. `--picture-bits 16` stores it in 16.

### DeepSeek-OCR: lay out the page first

```sh
uv run fast.py model deepseek-ai/DeepSeek-OCR deepseek.litertlm --bits 8 --pictures --picture-cells 856 --picture-mode prepared
uv run --no-project --python 3.12 --with-requirements requirements.txt --with pillow layout.py
uvx litert-lm@0.21.0 run deepseek.litertlm --backend cpu --vision-backend cpu --attachment prepared.png --prompt "Free OCR."
```

`layout.py` is these lines, saved in the folder `tools/fast`. They turn `page.png` into `prepared.png`, which holds the page cut into six tiles and, below them, the whole page on a grey square:

```python
import numpy as np
from PIL import Image
from fast.ocr_eye import prepare_page

page = np.array(Image.open("page.png").convert("RGB"))
Image.fromarray(prepare_page(page, 856)).save("prepared.png")
```

- **Keep `--bits 8`.** In 4 bits, the file left out the headline of three of the seven pages, and with `--rounding text`, 91 of the 6,742 letters were wrong.
- **Give this file only pictures that were laid out.** Without `--picture-mode prepared`, the file takes the page as it is. Then 49 of the 7,682 letters were wrong: 26 on the page with two columns and 23 in the list of part numbers, whose table stayed whole. Laid out, that list alone had 628 wrong.
- **856 cells suit a page in portrait.** For a square one, write 656 or 1156 in both places. No number suits a page in landscape: its tiles come out stretched. 256 does not work with `prepared`.

## Faster replies with drafts

`draft` adds a small draft model to a file that reads pictures, as [DRAFTS.md](DRAFTS.md) describes for text. It takes the file as it is, and the encoder stays the same, byte for byte. `copy` and models with experts need a text-only file. LightOnOCR-3-0.8B is built like Qwen3.5-0.8B, and the look-ahead layer that Qwen publishes with that model fits it:

```sh
uv run fast.py draft sizes.litertlm Qwen/Qwen3.5-0.8B drafts.litertlm --gpu
```

The new file runs on a GPU only. We have not run such a file on a GPU yet. Try and time your own.

## What is checked

`model` gives generated pictures to the new encoder and to one of its own, made from the original weights. It refuses the file when the two differ by more than the rounding of the weights explains. The check starts after a picture has its size: LiteRT-LM can shrink or enlarge a picture in another way than the original program.

With all checks, the file with three sizes took 13 minutes to write on a Linux server, and that of LightOnOCR-2-1B 46 minutes.

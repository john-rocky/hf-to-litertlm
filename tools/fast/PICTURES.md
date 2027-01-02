# A file that also reads pictures

Many models have an encoder for pictures beside the language model. For [these models](#which-models-it-takes), `model --pictures` builds it from the original weights and puts both into one `.litertlm` file. LiteRT-LM 0.21.0 and later run it. [The list](#which-models-it-takes) says which files have run on a GPU.

This writes a file that turns a picture of a page into text, and lets it read one. Run it in the folder `tools/fast` of the [README](README.md):

```sh
uv run fast.py model lightonai/LightOnOCR-3-0.8B reader.litertlm --bits 8 --pictures --picture-cells 1564
uvx litert-lm@0.21.0 run reader.litertlm --backend gpu --vision-backend gpu --attachment page.png --prompt " "
```

LightOnOCR-3 needs no question, only the picture. With an empty prompt, `run` gives no answer, so give it a space. For other models, write your question there. Without a GPU, add `--picture-weights inside` to the first command, and write `cpu` for `gpu` both times in the second.

In Python:

```python
import litert_lm

gpu = litert_lm.Backend.GPU()
with litert_lm.Engine("reader.litertlm", backend=gpu, vision_backend=gpu, max_num_images=1) as engine:
    with engine.create_conversation() as chat:
        reply = chat.send_message({"role": "user", "content": [{"type": "image", "path": "page.png"}]})
        print("".join(part.get("text", "") for part in reply["content"]))
```

**Try pictures of your own whose answer you know, before others get the file.** The tool does not ask the model about a picture, except a drawn one when you use `--form weights.outside`.

## How well the files read

| Model | Bits | Size | Letters wrong on eight drawn pages |
|---|---|---|---|
| [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) | 8 | 0.89 GB | 3 of 7,682 |
| [LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B) | 8 | 1.03 GB | 0 of 7,682 |
| [LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | 4 | 3.03 GB | 0 of 7,682 |
| [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B) | 8 | 1.03 GB | 0 of 7,682 |
| [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0), `--picture-grid 3x2` | 4 | 1.01 GB | 29 of 7,682, on a CPU and on the GPU of a Mac |
| [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR), [pages laid out first](#deepseek-ocr-lay-out-the-page-first) | 8 | 3.38 GB | 628 of 7,682 on a CPU and 639 on the GPU of a Mac, all in the list of part numbers: the file writes its table as two, one below the other, as the original program does. 0 of 6,742 on the other seven pages |

The pages were a letter, a receipt, two columns, small print, a form, a notice in Japanese, a table and a list of part numbers. A program drew them, so every letter is known. NVIDIA A100 where the table names nothing else, LiteRT-LM 0.21.0, December 31, 2026 to January 1, 2027.

Real pages are harder: on 120 pages from [olmOCR-bench](https://huggingface.co/datasets/allenai/olmOCR-bench), the 0.8B file passed 392 of 596 checks, and the original weights in 16 bits 389. These were 24 pages each of old scans, columns, headers and footers, small print, and tables. Both were stopped at 2,048 tokens a page, which cut about one reply in five.

[Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) in 4 bits (2.56 GB) is no page reader. It had all 11 questions about drawn pictures right, on the GPU of a Mac. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) in 4 bits (3.03 GB), with 400 cells, had 11 of 11 right on the A100.

## How long a page takes

| Model | A page | Before the first word |
|---|---|---|
| LightOnOCR-3-0.8B, 8 bits | 2.1 s | 0.6 s |
| LightOnOCR-3-1B, 8 bits | 4.8 s | 3.3 s |
| LightOnOCR-3-4B, 4 bits | 6.2 s | 2.1 s |
| DeepSeek-OCR, 8 bits, the page laid out before | 1.3 s | 0.6 s |
| MiniCPM-OCR-1.0, 4 bits, `--picture-grid 3x2` | 1.6 s | 0.9 s |

GPU of an Apple M5 Max, macOS 27.3.1, LiteRT-LM 0.21.0, the eight drawn pages, December 31, 2026 and January 1, 2027.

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

Files of these models, in 8 bits, opened on an NVIDIA A100 and read the same lines of a drawn page there as on a CPU (LiteRT-LM 0.21.0, January 2, 2027): Qwen2-VL 2B, InternVL3 1B, InternVL3.5 1B, SmolVLM 256M, SmolVLM2 500M, LLaVA-OneVision 0.5B, Phi-3.5-vision, dots.ocr, GOT-OCR 2.0, DeepSeek-OCR-2, MiniCPM-V 4.6, Granite Docling 258M and Granite Docling v2 2B and 500M. SmolVLM 256M read only the first of the page's four lines, on both. MinerU2.5-Pro opened there too: it gave the places of the text blocks instead of their text, nearly the same as on a CPU. Where neither this paragraph nor an entry names a GPU, we have not run such a file on one.

- **MiniCPM-V 4.6** takes one view with `--picture-grid 1x1`, or an overview followed by 2 to 9 slices with a fixed grid such as `--picture-grid 3x2`. Other page shapes stretch to fit.
- **Qwen2-VL** models, MinerU2.5-Pro among them, take still pictures in cells of 28 by 28 pixels. `--picture-cells` takes up to 2,048 cells, within the limits that the model's `preprocessor_config.json` sets in pixels (784 to a cell). For MinerU2.5-Pro, that is 64 to 2,048.
- **The encoder of Qwen 3.5:** models built like Qwen 3.5, such as Qwen3.5-4B, LightOnOCR-3-0.8B and LightOnOCR-3-4B. All three have run on a GPU.
- **Qwen3-VL** models read still pictures only. The 2B and 4B models have run on a GPU.
- **Pixtral:** Ministral 3 (3B and 8B), LightOnOCR-3-1B and LightOnOCR-2-1B. All four have run on a GPU.
- **MiniCPM-OCR 1.0 and MiniCPM-V 4.7:** one view of the picture, or an overview and a fixed grid of 2 to 9 slices, such as `--picture-grid 3x2` for three rows of two. Pictures of another shape are stretched to fit. Ask MiniCPM-OCR `Text Recognition:`. With `3x2`, it read our eight pages equally well on a CPU and on the GPU of an Apple M5 Max. MiniCPM-V 4.7 1B, in 4 bits with `3x2`, answered all 11 of our short questions about drawn pictures correctly on the same GPU (LiteRT-LM 0.21.0, January 1, 2027). **If you wrote your file with a grid before January 2, 2027, or with a copy of this tool from before that day, update the tool and write the file again: with LiteRT-LM 0.21.0 on a computer's GPU, such a file can misread the picture.** On the same Mac, an earlier `3x2` file of MiniCPM-OCR read none of our eight pages right. The fault was the same as in [the files of Inkling 2 Mini](EXPERTS.md#which-models-it-takes). MiniCPM-V 4.7 1B needs `--rounding text` in 4 bits: with plain rounding, `model` refused the file, because it lost 13 of 117 short calculations.
- **Phi-3 vision** takes a fixed sheet of tiles followed by a global view. The default fits an upright A4 page. To keep the original proportions and white padding, save `fast.phi3_eye.prepare_picture(rgb, (rows, cols))` as a lossless PNG first. Give it a NumPy array of RGB bytes and the grid printed by `model`. LiteRT-LM stretches other sizes. Send the picture as an image part before the question. The template supplies its place.
- **LLaVA-OneVision** stretches pages to a fixed grid without padding or cropping. The overview comes first. Each row of detail ends with a line break. Even `--picture-grid 1x1` gives two views. The grid for upright A4 shrinks to fit the context. The counts below are for the 0.5B model.
  - **OneVision** uses 1,485 tokens at `1x1`. The smallest accepted `--context` is 1,536. The default context of 4,096 fits `2x2` (3,699 tokens). With `--context 8192`, the grid is `5x4` (7,299 tokens). Send one picture per question. The file always uses tiles, even when the original processor would skip them for several pictures. Video is left out.
  - The smallest contexts leave little room for the chat template, question and reply. Use a longer context for text.
- **Idefics3 and SmolVLM** (including Granite Docling 258M and SmolVLM2) take a fixed grid with the overview last. The A4 default is `4x3` on these models, smaller for short contexts. Other page shapes stretch to fit. Use `--picture-grid 1x1` for one view. Send the picture first, then a question or, for Docling, `Convert this page to docling.` Video is left out.
- **InternVL** (`internvl_chat` or `internvl`) with LayerNorm and v2 shuffle stretches pictures to one fixed grid of up to 12 tiles. The A4 default `--picture-grid 3x2` costs 1,792 cells including the final overview, with a smaller grid for short contexts. Use `1x1` for 256 cells without an overview. For an overview resized directly from the original, use `--picture-mode prepared` and send `fast.internvl_eye.prepare_picture(Image.open(FILE), (3, 2))`, saved as PNG (it needs Pillow), with the grid that you chose.
- **Granite Docling v2 2B and 500M** take one fixed grid per file. The default `3x2` matches the processor's choice for a 1,240 by 1,754 pixel upright A4 page. Three rows of two 512-pixel squares followed by an overview cost 1,792 cells per page on 2B or 448 on 500M. Other page shapes stretch to fit. The encoder makes the overview from the stretched canvas instead of resizing the original page directly.
  - Both models default to 4,032 tokens. With 18 or 19 tokens for marks and line breaks, one page leaves 2,222 or 2,221 tokens on 2B and 3,566 or 3,565 on 500M for the chat template, prompt and answer together. The command reports the exact space for your tokenizer. Use a longer `--context` for more text.
  - Use `--picture-grid 1x1` for a single square without an overview. Allow up to 16 per side and 30 detail tiles in all on 2B or 32 on 500M. The 500M file uses the coarse route only. Send the image first, then `<doclang>` for the whole page or `<doclang> [<table>]` for tables.
- **[GOT-OCR 2.0](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf)** stretches one page to 1024 by 1024 pixels for 256 cells. Send the image first, then `OCR: ` or `OCR with format: ` including the trailing space. Grids are unsupported.
- **[Unlimited-OCR-2](#unlimited-ocr-2)** takes one 1024 by 1024 page per conversation at 256 cells. Center the page before sending it. Run the file that this tool writes on a CPU: on an NVIDIA A100, LiteRT-LM 0.21.0 refused its decoder.
- **[dots.ocr](https://huggingface.co/dots-studio/dots.ocr)** takes cells of 28 by 28 pixels, one token each, by default half of the context (2,048 cells with a context of 4,096). An upright A4 page at 200 dots per inch, as its authors advise, has 4,956: write `--context 16384 --picture-cells 4956`. Every cell looks at every other one, so such a page takes more time and memory. The number is a budget: LiteRT-LM scales each page to fit it and rounds both sides down to whole cells, so a larger page shrinks. With 4,956 cells, a page of exactly 1,652 by 2,352 pixels goes in unchanged, and the authors' program brings an A4 scan of 1,654 by 2,339 pixels to that size. Without this step, LiteRT-LM gives the scan 4,897 cells. Write the prompt as in the inline Transformers example on the model's page, not as in the vLLM set-up of its evaluation: first the page, then the text with its line breaks.
- **DeepSeek-OCR, Unlimited-OCR and Unlimited-SVG:** one size for each file, 256, 656, 856 or 1156 cells. We have run only DeepSeek-OCR, on a CPU and on the GPU of a Mac: [how to use it](#deepseek-ocr-lay-out-the-page-first). Another GPU can refuse its encoder.
- **[DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2):** one grid for each file. The original program reads a picture of up to 768 pixels a side in one view. It cuts a larger one into two to six tiles, in the grid nearest to the shape of the page, and reads the whole page after them.
  - The page shape ranges that `model` prints are approximate. Use `fast.ocr_eye.page_grid(WIDTH, HEIGHT)` to decide which grid fits a page. It gives rows first, then columns.
  - The default `1x1` takes 256 cells. Each tile adds 144 cells. `--picture-cells 832` selects `2x2` and `--picture-cells 1120` selects `3x2`. Every grid except `1x1`, `2x2` and `3x2` needs `--picture-grid`. For example, use `--picture-grid 2x3` for A4 on its side.
  - For tiles, add `--picture-mode prepared` and [lay out each page first](#deepseek-ocr-lay-out-the-page-first), with your grid in place of the number there: `prepare_page(page, (3, 2))` for upright A4. It stops at a page that belongs to another grid.
  - For `1x1`, use the ordinary mode. Omit `--picture-mode`. Use `prepare_page(page, (1, 1))` to fit the page on a grey square. Otherwise the runtime stretches it. The original program also offers `crop_mode=False, image_size=768`. That stretches the page to 768 by 768 pixels without tiles and gives 145 rows. This file does not support that option.
  - Ask `Free OCR.` or `<|grounding|>Convert the document to markdown.` The makers block repeated runs of 20 tokens in the example and 35 in the evaluation. The file cannot store this rule, so an answer can repeat itself.
  - Its encoder needs buffers of up to 255 MB, which some GPUs refuse.

For any other encoder, `model` says so and writes nothing. If you have finished graphs for one, `--media PARTS` puts them into the file; `fast/media.py` describes the JSON file that names them.

In all of these files, the encoder keeps 8 bits a weight, also with `--bits 4`. `--picture-bits 16` stores it in 16.

### Less GPU memory for the encoder

`model` keeps the large matrices of the encoder outside its graph, as [LiteRT's guide for large models](https://github.com/google-ai-edge/LiteRT/blob/main/docs/instructions/LARGE_TFLITE_MODELS.md) describes. That saves memory on a GPU. On an Apple M5 Max, LiteRT-LM 0.21.0 needed 2.39 GB at its peak for LightOnOCR-3-0.8B with 784 cells for each page, and 4.04 GB with `--picture-weights inside`. It was as fast, and it read 8 drawn pages and 60 real ones with exactly the same text (January 2, 2027).

For a finished file, from this tool or from another one, this command does the same. It needs no original model:

```sh
uv run fast.py file OLD.litertlm NEW.litertlm --form weights.outside
```

Every stored number stays the same. It moves the matrices of sound graphs too. Small matrices, and most of those stored in 16 bits, stay where they are. So do those of a part that asks a GPU for 16-bit numbers.

**Try the new file before you ship it.** A GPU may not take every operation of a picture or sound part. On the GPU of an Apple M4 Max, LiteRT-LM 0.21.0 reported an error for such a sound part, and crashed with the file that this command wrote (January 2, 2027).

**For a CPU, add `--picture-weights inside` to `model`, and do not use `--form weights.outside`.** A file written with `--picture-weights inside` serves a GPU too, with more memory. Without it, LiteRT-LM computes less exactly on a CPU: it also rounds the numbers that it multiplies with a matrix of 8 bits to 8 bits. On the CPU of an Apple M5 Max, with 784 cells, LightOnOCR-3-0.8B then passed 159 of 295 checks on 60 real pages of olmOCR-bench, and 175 with `--picture-weights inside` (174 on the GPU, either way). One page of small print made 14 of these 16, so these pages do not show how much is lost on others. The other CPU numbers on this page come from files with the matrices in the graph, as this option leaves them. `--path cpu` leaves them there too, but it also changes the language model, and replies can get much slower: [which to try first](README.md#before-you-use-the-new-file).

### Unlimited-OCR-2

Run these commands from `tools/fast`. The middle command centers `page.png` on a square of RGB (127, 127, 127) without stretching it. It uses Pillow for PNG input and output.

```sh
uv run fast.py model baidu/Unlimited-OCR-2 page.litertlm --bits 8 --pictures --picture-cells 256 --picture-weights inside
uv run --no-project --python 3.12 --with-requirements requirements.txt --with pillow python -c 'from PIL import Image; import numpy as np; from fast.ocr_eye import prepare_page; Image.fromarray(prepare_page(np.asarray(Image.open("page.png").convert("RGB")), 256)).save("prepared.png")'
uvx litert-lm@0.21.0 run page.litertlm --backend cpu --vision-backend cpu --attachment prepared.png --prompt "Multi page parsing."
```

Start a new conversation for each page. Send the picture first, then one question. An empty question selects `Multi page parsing.` The 273 picture rows, start token and page mark use 275 slots. That leaves **237 tokens for the question and reply together** at the default context of 512. Choose a fixed `--context` from 384 to 512 in multiples of four. The runner can cut a reply short at the context limit without warning.

The decoder includes the makers’ page count guard. It suppresses the end token until the reply opens its page with `<PAGE>` and forces the end token after a second mark. Export checks the router gains in every layer so that masked blocks cannot displace page blocks. Check the transcription against the page even when all file checks pass.

### DeepSeek-OCR: lay out the page first

```sh
uv run fast.py model deepseek-ai/DeepSeek-OCR deepseek.litertlm --bits 8 --pictures --picture-cells 856 --picture-mode prepared --picture-weights inside
uv run --no-project --python 3.12 --with-requirements requirements.txt --with pillow layout.py
uvx litert-lm@0.21.0 run deepseek.litertlm --backend cpu --vision-backend cpu --attachment prepared.png --prompt "Free OCR."
```

On the GPU of a Mac, write `gpu` for `cpu` both times.

`layout.py` is these lines, saved in the folder `tools/fast`. They turn `page.png` into `prepared.png`, which holds the page cut into six tiles and, below them, the whole page on a grey square. A photo that says how to turn it is turned first:

```python
import numpy as np
from PIL import Image, ImageOps
from fast.ocr_eye import prepare_page

page = np.array(ImageOps.exif_transpose(Image.open("page.png")).convert("RGB"))
Image.fromarray(prepare_page(page, 856)).save("prepared.png")
```

- **Keep `--bits 8`.** In 4 bits, the file left out the headline of three of the seven pages, and with `--rounding text`, 91 of the 6,742 letters were wrong.
- **Give this file only pictures that were laid out.** Without `--picture-mode prepared`, the file takes the page as it is. Then 49 of the 7,682 letters were wrong: 26 on the page with two columns and 23 in the list of part numbers, whose table stayed whole. Laid out, that list alone had 628 wrong.
- **856 cells suit a page in portrait.** For a square one, write 656 or 1156 in both places. No number suits a page in landscape: its tiles come out stretched. 256 does not work with `prepared`.

## Drafts helped little here

`draft` adds a small draft model to a file that reads pictures, as [DRAFTS.md](DRAFTS.md) describes for text. It takes the file as it is, and the encoder stays the same, byte for byte. `copy`, EAGLE 3 models and models with experts need a text-only file. LightOnOCR-3-0.8B is built like Qwen3.5-0.8B, and the look-ahead layer that Qwen publishes with that model fits it:

```sh
uv run fast.py draft sizes.litertlm Qwen/Qwen3.5-0.8B drafts.litertlm --gpu
```

The new file runs on a GPU only. On an Apple M5 Max it wrote the same text, but the eight pages took 13 percent longer than without drafts, and 40 percent longer with `--drafts 6`. So keep the file without them, unless your own pages say otherwise.

MiniCPM-OCR gained a little from the [draft model of its makers](https://huggingface.co/openbmb/MiniCPM-OCR-1.0-DSpark) with `--drafts 6`: the same text in 12 percent less time. With the drafts turned off, that file took 11 percent longer than the one without them.

## What is checked

`model` gives generated pictures to the new encoder and to one of its own, made from the original weights. It refuses the file when the two differ by more than the rounding of the weights explains. The check starts after a picture has its size: LiteRT-LM can shrink or enlarge a picture in another way than the original program.

With all checks, the file with three sizes took 13 minutes to write on a Linux server, and that of LightOnOCR-2-1B 46 minutes.

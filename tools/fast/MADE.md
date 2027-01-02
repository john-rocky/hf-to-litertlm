# How each fast file was made

Each line says what a `.litertlm` file on Hugging Face was made from, and how to make it again. The files were written to run fast on a GPU. A file marked "in the page's history" has left its page; the link opens the last state of the page that holds it.

## Files that `fast.py file` wrote

The input is another `.litertlm` file; the weights stay the same. `uv run made/make_again.py NAME` does the whole line for you: it fetches the input, takes the tool at that version, writes the file and compares it with the published one. All files of this table came out the same to the last byte when we did that.

| File | Made from | Tool | Options and extra steps |
|---|---|---|---|
| [Ministral-3-3B-Instruct-2512_q4_mac_gpu_v0200](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512) `7cc06b29` | `Ministral-3-3B-Instruct-2512_q4_gpu_composite_v0200` | 9de5608 | - |
| [G9v3-3B_int4_mac_gpu_v0200](https://huggingface.co/litert-community/G9v3-3B) `f40c1c2b` | `G9v3-3B_int4_gpu_composite_v0200` | 9de5608 | - |
| [granite-4.2-3b_int4_mac_gpu_v0200](https://huggingface.co/litert-community/granite-4.2-3b) `c6718c2d` | `granite-4.2-3b_int4_gpu_composite_v0200` | 9de5608 | - |
| [granite-4.2-3b_int8_mac_gpu_v0200](https://huggingface.co/litert-community/granite-4.2-3b) `d0526bea` | `granite-4.2-3b_int8` | 9de5608 | - |
| [granite-4.2-8b_int4_mac_gpu_v0200](https://huggingface.co/litert-community/granite-4.2-8b) `5358fbd6` | `granite-4.2-8b_int4_decode-lookup` | 9de5608 | - |
| [Ministral-3-8B-Instruct-2512_int4_mac_gpu_v0200](https://huggingface.co/litert-community/Ministral-3-8B-Instruct-2512) `b95b09c6` | `Ministral-3-8B-Instruct-2512_int4` | 9de5608 | - |
| [Shieldstral-1.0-3B_int4_mac_gpu_v0200](https://huggingface.co/litert-community/Shieldstral-1.0-3B) `114b7ef6` | `Shieldstral-1.0-3B_int4` | 2b53dee | `--form rotation.computed` |
| [WeVisOne-VL-2B_int8_mac_gpu_v0200](https://huggingface.co/litert-community/WeVisOne-VL-2B) `e9a0e007` | `WeVisOne-VL-2B_int8` | 9de5608 | - |
| [Qwen3.5-2B_int8_fp16_mac_gpu_v0200](https://huggingface.co/litert-community/Qwen3.5-2B) `8e870123` | `Qwen3.5-2B_int8_fp16_gpu_composite_v0200` | 7437715 | `--in-place` |
| [MNN-Pocket-0.3B_int8_ekv2048_mac_gpu_v0200](https://huggingface.co/litert-community/MNN-Pocket-0.3B) `148640a0` | `MNN-Pocket-0.3B_int8_ekv2048` | 9de5608 | - |
| [MiniTranslator-2B_int8_mac_gpu_v0200](https://huggingface.co/litert-community/MiniTranslator-2B) `d6a8b29c` | `MiniTranslator-2B_int8_v0200` | 9de5608 | prompt graphs of 512, 128, 64, 32 tokens (`made/with_lengths.py`) |
| [Mage-VL_mac_gpu_v0200](https://huggingface.co/litert-community/Mage-VL) `664e3b66` | `Mage-VL` | 9de5608 | `--form attention.two_products` |
| [Hy-MT3-1.8B_int8_mac_gpu_v0200](https://huggingface.co/litert-community/Hy-MT3-1.8B) `c92b4a55` | `Hy-MT3-1.8B_int8_gpu_composite_v0200` | 9de5608 | prompt graphs of 1024, 128, 64, 32 tokens (`made/with_lengths.py`); without one piece of the chat template (`also` in `made/made.json`) |
| [North-Micro-Vision-Instruct_wi8_mac_gpu_v0200](https://huggingface.co/litert-community/North-Micro-Vision-Instruct) `3b0d08ca` | `North-Micro-Vision-Instruct_wi8` | 2b53dee | prompt graphs of 128, 512, 1024 tokens (`made/with_lengths.py`) |
| [Nanbeige4.3-3B_int4_mac_gpu_v0200](https://huggingface.co/mlboydaisuke/Nanbeige4.3-3B-LiteRT-LM) `a1a2f903` | `Nanbeige4.3-3B_int4` | 9de5608 | prompt graphs of 512, 128, 64, 32 tokens (`made/with_lengths.py`) |

`made/made.json` holds the same list with the full SHA-256 sums and, for each page, the revision that was used.

## LFM2, LFM2.5 and LFM2.5-VL files for LiteRT-LM 0.20

On Linux, `python3 ../../lfm_work/rebuild_v0200.py NAME` makes a file of this table once more, to the last byte ([what it needs](../../REPRODUCE.md)). It exports the decoder from the weights of the model's author and copies the chat template, the tokenizer and the parts that see a picture from the published file. The three `_int8_fixB` files without `_v0200` are put together from two other files of their page instead.

| File | Bits | Made from |
|---|---|---|
| [LFM2-2.6B-Exp_int4_v0200](https://huggingface.co/litert-community/LFM2-2.6B-Exp) `0427c38a` | 4 | LiquidAI/LFM2-2.6B-Exp, revision 2251c8653426 |
| [LFM2-2.6B-Exp_int8_v0200](https://huggingface.co/litert-community/LFM2-2.6B-Exp) `05f3285f` | 8 | LiquidAI/LFM2-2.6B-Exp, revision 2251c8653426 |
| [LFM2-2.6B_int4_v0200](https://huggingface.co/litert-community/LFM2-2.6B) `7fe785db` | 4 | LiquidAI/LFM2-2.6B, revision 36ed799f7024 |
| [LFM2-2.6B_int8_v0200](https://huggingface.co/litert-community/LFM2-2.6B) `1a90bcdd` | 8 | LiquidAI/LFM2-2.6B, revision 36ed799f7024 |
| [LFM2-700M_int4_v0200](https://huggingface.co/litert-community/LFM2-700M) `3b40427a` | 4 | LiquidAI/LFM2-700M, revision 86f49fc9a380 |
| [LFM2-700M_int8_v0200](https://huggingface.co/litert-community/LFM2-700M) `0223231e` | 8 | LiquidAI/LFM2-700M, revision 86f49fc9a380 |
| [LFM2.5-1.2B-Instruct_int4_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct) `44d1e3d0` | 4 | LiquidAI/LFM2.5-1.2B-Instruct, revision 0f604ada3f76 |
| [LFM2.5-1.2B-Instruct_int8_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-Instruct) `1daff49c` | 8 | LiquidAI/LFM2.5-1.2B-Instruct, revision 0f604ada3f76 |
| [LFM2.5-1.2B-JP_int4_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-JP) `3aadc995` | 4 | LiquidAI/LFM2.5-1.2B-JP, revision 58ef35ca21bb |
| [LFM2.5-1.2B-JP_int8_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-JP) `11a1d763` | 8 | LiquidAI/LFM2.5-1.2B-JP, revision 58ef35ca21bb |
| [LFM2.5-1.2B-Thinking_int4_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-Thinking) `8cf87a55` | 4 | LiquidAI/LFM2.5-1.2B-Thinking, revision fa4681e33c27 |
| [LFM2.5-1.2B-Thinking_int8_v0200](https://huggingface.co/litert-community/LFM2.5-1.2B-Thinking) `50f3f2a3` | 8 | LiquidAI/LFM2.5-1.2B-Thinking, revision fa4681e33c27 |
| [LFM2.5-2.6B_int4_v0200](https://huggingface.co/litert-community/LFM2.5-2.6B) `ed0c92df` | 4 | LiquidAI/LFM2.5-2.6B, revision 7141b56cd465 |
| [LFM2.5-2.6B_int8_v0200](https://huggingface.co/litert-community/LFM2.5-2.6B) `995d9d28` | 8 | LiquidAI/LFM2.5-2.6B, revision 7141b56cd465 |
| [LFM2.5-230M_int4_v0200](https://huggingface.co/litert-community/LFM2.5-230M) `9b27bafc` | 4 | LiquidAI/LFM2.5-230M, revision 40cb2ad3b304 |
| [LFM2.5-230M_int8_v0200](https://huggingface.co/litert-community/LFM2.5-230M) `e2a215d8` | 8 | LiquidAI/LFM2.5-230M, revision 40cb2ad3b304 |
| [LFM2.5-350M_int4_v0200](https://huggingface.co/litert-community/LFM2.5-350M) `55d2d9a0` | 4 | LiquidAI/LFM2.5-350M, revision 9921cd4d82c0 |
| [LFM2.5-350M_int8_v0200](https://huggingface.co/litert-community/LFM2.5-350M) `86ec4d2d` | 8 | LiquidAI/LFM2.5-350M, revision 9921cd4d82c0 |
| [LFM2.5-VL-1.6B_int4_fixB_v0200](https://huggingface.co/litert-community/LFM2.5-VL-1.6B) `964f4315` | 4 | LiquidAI/LFM2.5-VL-1.6B, revision 919fde3d022e |
| [LFM2.5-VL-1.6B_int4_v0200](https://huggingface.co/litert-community/LFM2.5-VL-1.6B) `a219f3a3` | 4 | LiquidAI/LFM2.5-VL-1.6B, revision 919fde3d022e |
| [LFM2.5-VL-1.6B_int8_fixB](https://huggingface.co/litert-community/LFM2.5-VL-1.6B) `1160985f` | 8 | the parts that see a picture out of `LFM2.5-VL-1.6B_int4_fixB`, all others out of `LFM2.5-VL-1.6B_int8` |
| [LFM2.5-VL-3B_int4_fixB_v0200](https://huggingface.co/litert-community/LFM2.5-VL-3B) `c3f38ea0` | 4 | LiquidAI/LFM2.5-VL-3B, revision 35a118d938ce |
| [LFM2.5-VL-3B_int4_v0200](https://huggingface.co/litert-community/LFM2.5-VL-3B) `05ee7902` | 4 | LiquidAI/LFM2.5-VL-3B, revision 35a118d938ce |
| [LFM2.5-VL-3B_int8_fixB](https://huggingface.co/litert-community/LFM2.5-VL-3B) `761946e7` | 8 | the parts that see a picture out of `LFM2.5-VL-3B_int4_fixB`, all others out of `LFM2.5-VL-3B_int8` |
| [LFM2.5-VL-3B_int8_fixB_v0200](https://huggingface.co/litert-community/LFM2.5-VL-3B/tree/0fd939dcca1a7be068d8016482a1af58b8adbe1b) `eb7ad4af` (in the page's history) | 8 | LiquidAI/LFM2.5-VL-3B, revision 35a118d938ce |
| [LFM2.5-VL-3B_int8_v0200](https://huggingface.co/litert-community/LFM2.5-VL-3B) `98deaf47` | 8 | LiquidAI/LFM2.5-VL-3B, revision 35a118d938ce |
| [LFM2.5-VL-450M_int4_fixB_v0200](https://huggingface.co/litert-community/LFM2.5-VL-450M) `a9367581` | 4 | LiquidAI/LFM2.5-VL-450M, revision fc6221ca597f |
| [LFM2.5-VL-450M_int4_v0200](https://huggingface.co/litert-community/LFM2.5-VL-450M) `70983fbc` | 4 | LiquidAI/LFM2.5-VL-450M, revision fc6221ca597f |
| [LFM2.5-VL-450M_int8_fixB](https://huggingface.co/litert-community/LFM2.5-VL-450M) `ddb0bb82` | 8 | the parts that see a picture out of `LFM2.5-VL-450M_int4_fixB`, all others out of `LFM2.5-VL-450M_int8` |
| [LFM2.5-VL-450M_int8_fixB_v0200](https://huggingface.co/litert-community/LFM2.5-VL-450M/tree/610622370fe22c26994a2ee3d7b55f8d852ca265) `cb4c42db` (in the page's history) | 8 | LiquidAI/LFM2.5-VL-450M, revision fc6221ca597f |
| [LFM2.5-VL-450M_int8_v0200](https://huggingface.co/litert-community/LFM2.5-VL-450M) `846ef936` | 8 | LiquidAI/LFM2.5-VL-450M, revision fc6221ca597f |

## Files that are older than this tool

They were exported in other ways, and they hold the rounded weights of a plain file on the same page. `uv run made/make_again.py NAME` makes a new file from that plain file with today's tool and fetches the published one. Where the plain file asks a GPU for 32-bit floats, the new one goes on asking, unless the table gives it `--form activations.fp16`. Then it compares the matrices of the two, codes and scales, and lets LiteRT-LM read four short texts with both files on a processor. The new file has today's graph, so its bytes are others. The log probability of a token differs by 0.09 to 0.25 in the mean of a file (by 0.00 in one of them), and by 0.34 at most in the mean of the text where the two lie farthest apart. For `VisionPsy2-850M-VL_int8_gpu_composite_v0200` this gap comes from how exactly the numbers are computed, not from the weights. On an Apple M4 Max it averaged 0.12 on the processor; on the GPU, in the 32-bit floats both files ask for, all 250 tokens agreed to within 0.00002.

A dash in the last column means that all numbers that were compared are the same. The rows of a matrix can stand in another order, and settings in the header can differ; the program prints both. It also says where it did not compare the filters and biases of the prompt graphs. Vectors, such as those of the norms, are not compared: only the four texts read them, and a small fault in one of them can pass.

| File | Has the weights of | Options | Numbers that differ |
|---|---|---|---|
| [Falcon-H1R-7B_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Falcon-H1R-7B) `6245f0b2` | `Falcon-H1R-7B_int4` | `--form mamba.step` | - |
| [G9v3-3B_int4_gpu_composite_v0200](https://huggingface.co/litert-community/G9v3-3B) `fbc610e7` | `G9v3-3B_int4` | - | - |
| [granite-4.2-3b_int4_gpu_composite_v0200](https://huggingface.co/litert-community/granite-4.2-3b) `62e42907` | `granite-4.2-3b_int4` | - | - |
| [Hy-MT3-1.8B_int8_gpu_composite_v0200](https://huggingface.co/litert-community/Hy-MT3-1.8B) `2ad0c813` | `Hy-MT3-1.8B_int8` | - | - |
| [LFM2-2.6B-Exp_int4_gpu_composite_v0190](https://huggingface.co/litert-community/LFM2-2.6B-Exp) `4718ef18` | `LFM2-2.6B-Exp_int4` | - | in 3 places, blocks of zeros have another scale, which changes nothing |
| [LFM2-2.6B_int4_gpu_composite_v0190](https://huggingface.co/litert-community/LFM2-2.6B) `03e2b787` | `LFM2-2.6B_int4` | - | in 3 places, blocks of zeros have another scale, which changes nothing |
| [LFM2-700M_int4_gpu_composite_v0190](https://huggingface.co/litert-community/LFM2-700M) `af873216` | `LFM2-700M_int4` | - | - |
| [LFM2.5-350M_int4_gpu_composite_v0190](https://huggingface.co/litert-community/LFM2.5-350M) `18ef9e32` | `LFM2.5-350M_int4` | - | - |
| [MiniCPM-OCR-1.0-VL_int8_gpu_composite_v0200](https://huggingface.co/litert-community/MiniCPM-OCR-1.0) `0cf5d2ea` | `MiniCPM-OCR-1.0-VL_int8` | - | - |
| [MiniCPM-OCR-1.0-VL_int8vis_gpu_composite_v0200](https://huggingface.co/litert-community/MiniCPM-OCR-1.0) `a09b66ce` | `MiniCPM-OCR-1.0-VL_int8vis` | - | - |
| [MiniCPM-V-4.7-1B-VL_int8_gpu_composite_v0200](https://huggingface.co/litert-community/MiniCPM-V-4.7-1B) `f2bc23da` | `MiniCPM-V-4.7-1B-VL_int8` | - | - |
| [Ministral-3-3B-Instruct-2512_q4_gpu_composite_v0200](https://huggingface.co/litert-community/Ministral-3-3B-Instruct-2512) `eeac8a67` | `Ministral-3-3B-Instruct-2512_q4_block32_ekv4096` | - | - |
| [Olmo-3-7B-Think_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Olmo-3-7B-Think) `e63de494` | `Olmo-3-7B-Think_int4` | `--form input.tokens` | - |
| [Ornith-1.0-9B_int8_gpu_composite_v0190](https://huggingface.co/litert-community/Ornith-1.0-9B) `8939d8d8` | `Ornith-1.0-9B_int8` | - | - |
| [Ornith-1.0-9B_int8_gpu_composite_v0200](https://huggingface.co/litert-community/Ornith-1.0-9B) `5c7a71f1` | `Ornith-1.0-9B_int8` | - | - |
| [Ornith-1.0-9B_mixed_int4_gpu_composite_v0190](https://huggingface.co/litert-community/Ornith-1.0-9B) `26234d37` | `Ornith-1.0-9B_mixed_int4` | - | - |
| [Ornith-1.0-9B_mixed_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Ornith-1.0-9B) `6395458b` | `Ornith-1.0-9B_mixed_int4` | - | - |
| [Ornith-1.5-9B_int8_gpu_composite_v0190](https://huggingface.co/litert-community/Ornith-1.5-9B) `a461e785` | `Ornith-1.5-9B_int8` | - | - |
| [Ornith-1.5-9B_int8_gpu_composite_v0200](https://huggingface.co/litert-community/Ornith-1.5-9B) `4ad578ed` | `Ornith-1.5-9B_int8` | - | - |
| [Ornith-1.5-9B_mixed_int4_fp16_gpu_composite_v0200](https://huggingface.co/litert-community/Ornith-1.5-9B) `55169d16` | `Ornith-1.5-9B_mixed_int4` | - | - |
| [Ornith-1.5-9B_mixed_int4_gpu_composite_v0190](https://huggingface.co/litert-community/Ornith-1.5-9B) `fd8c56d1` | `Ornith-1.5-9B_mixed_int4` | - | - |
| [Ornith-1.5-9B_mixed_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Ornith-1.5-9B/tree/b5046be202cc5b053d5bd6335335f072f1bcdf9b) `229d569b` (in the page's history) | `Ornith-1.5-9B_mixed_int4` | - | - |
| [OvisOCR3_int8_gpu_v0200](https://huggingface.co/litert-community/OvisOCR3) `7c1013df` | `OvisOCR3_int8` | - | - |
| [Qwen3.5-2B_int8_fp16_gpu_composite_v0200](https://huggingface.co/litert-community/Qwen3.5-2B) `b3cb1559` | `Qwen3.5-2B_int8` | `--form activations.fp16` | in each of 18 layers, 32 small rows are rounded to 8 bits; the plain file keeps them in floats |
| [Qwen3.5-4B_int8_gpu_composite_v0190](https://huggingface.co/litert-community/Qwen3.5-4B) `5a3bfad2` | `Qwen3.5-4B_int8` | - | - |
| [Qwen3.5-4B_int8_gpu_composite_v0200](https://huggingface.co/litert-community/Qwen3.5-4B) `01af8310` | `Qwen3.5-4B_int8` | - | in each of 24 layers, 64 small rows are rounded to 8 bits; the plain file keeps them in floats |
| [Qwen3.5-4B_mixed_int4_gpu_composite_v0190](https://huggingface.co/litert-community/Qwen3.5-4B) `266a2d72` | `Qwen3.5-4B_mixed_int4` | - | in each of 24 layers, 64 small rows are kept in floats; the plain file has them rounded to 4 bits |
| [Qwen3.5-4B_mixed_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Qwen3.5-4B) `50bdbc91` | `Qwen3.5-4B_mixed_int4` | - | - |
| [Qwen3.5-9B_int8_gpu_composite_v0190](https://huggingface.co/litert-community/Qwen3.5-9B) `f2834e91` | `Qwen3.5-9B_int8` | - | - |
| [Qwen3.5-9B_int8_gpu_composite_v0200](https://huggingface.co/litert-community/Qwen3.5-9B) `ffb51b35` | `Qwen3.5-9B_int8` | - | - |
| [Qwen3.5-9B_mixed_int4_gpu_composite_v0190](https://huggingface.co/litert-community/Qwen3.5-9B) `abcc434c` | `Qwen3.5-9B_mixed_int4` | - | - |
| [Qwen3.5-9B_mixed_int4_gpu_composite_v0200](https://huggingface.co/litert-community/Qwen3.5-9B) `921388ae` | `Qwen3.5-9B_mixed_int4` | - | - |
| [VisionPsy2-850M-VL_int8_gpu_composite_v0190](https://huggingface.co/mlboydaisuke/VisionPsy2-850M-LiteRT-LM) `9ce68558` | `VisionPsy2-850M-VL_int8` | - | - |
| [VisionPsy2-850M-VL_int8_gpu_composite_v0200](https://huggingface.co/mlboydaisuke/VisionPsy2-850M-LiteRT-LM) `48761859` | `VisionPsy2-850M-VL_int8` | - | - |

## Files that name their own steps

The tool writes its command into the header of the new file, next to the revision of the weights and a sum over its own code. `litert-lm-peek` prints these notes. The six files below carry them. We have not made these files a second time to compare the bytes.

| File | Made from the weights | Commands of `fast.py` | Tool |
|---|---|---|---|
| [Qwen3.5-2B_int8_gpu_lookahead_v0210](https://huggingface.co/litert-community/Qwen3.5-2B) `e7b0ca5a` | Qwen/Qwen3.5-2B, revision 15852e8c1636 | `model MODEL BASE --bits 8`, then `draft BASE MODEL NEW --drafts 3` | 16e048e |
| [SmolSwarm-9B_int4_gpu_32k](https://huggingface.co/litert-community/SmolSwarm-9B) `97d2d5ad` | HuggingFaceSwarms/SmolSwarm-9B, revision 55ca9d12254c | `model MODEL BASE --bits 4 --rounding text --spread --scales row --output-bits 4 --table 4 --loops avx --context 32768 --template tests/qwen35.jinja --form attention.rows`, then `draft BASE Qwen/Qwen3.5-9B NEW --drafts 3 --original MODEL` | a828d0a |
| [SmolSwarm-9B_int4_gpu_4k](https://huggingface.co/litert-community/SmolSwarm-9B) `3af39a5d` | HuggingFaceSwarms/SmolSwarm-9B, revision 55ca9d12254c | the same with `--context 4096`, and one line of `fast/prompt_lengths.py` changed to `LENGTHS = {256: range(1, 1 << 31)}` | a828d0a with that change |
| [G9v3-3B_int4_light_v0200](https://huggingface.co/litert-community/G9v3-3B) `f8a5ffac` | ai9stars/G9v3-3B, revision d9553445ff92 | `model MODEL A --bits 4 --rounding text --spread --scales row --output-bits 4 --table 4 --device cuda --room 14 --form attention.rows`, then `tune` with 300 steps, then `file B NEW --form text.original --original MODEL` | no commit noted |
| [Nemotron-Labs-Cascade-3-30B-A3B_int4_gpu_8k_v0210](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B) `9bec2e81` | nvidia/Nemotron-Labs-Cascade-3-30B-A3B, revision 382ac0c782af | `model MODEL NEW --bits 4 --rounding text --scales fit --output-bits 4 --table 4 --long-outputs 8 --loops avx --context 8192 --form products.fp16 --form steps.short --form mamba_input.joined` | 16e048e |
| [MiniCPM5-15B-A2.5B_int4_gpu_8k](https://huggingface.co/mlboydaisuke/MiniCPM5-15B-A2.5B-GPU-LiteRT) `24e8c204` | openbmb/MiniCPM5-15B-A2.5B, revision 060a32668a23 | `model MODEL NEW --bits 4 --rounding text --scales fit,q:32,o:32,up:32,down:32 --output-bits 4 --table 4 --loops avx --context 8192 --text fast/sample_text_ko_ar.json --form attention.one_operator --form products.fp16` | 16e048e |

## Files made in another way

| File | Made from | Steps | Can it be made again from public steps? |
|---|---|---|---|
| [Ministral-3-14B-Instruct-2512_int4](https://huggingface.co/litert-community/Ministral-3-14B-Instruct-2512) `951e2603` | the weights mistralai/Ministral-3-14B-Instruct-2512-BF16, revision e4cc03482199 | `fast.py model mistralai/Ministral-3-14B-Instruct-2512-BF16 NEW --bits 4`, with the tool at 9de5608 | yes |
| [nemotron35_lightning_30b_a3b_mixed_int4_ekv4096_mac_gpu](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B) `9f278f70` | `nemotron35_lightning_30b_a3b_mixed_int4_ekv4096.litertlm` of its page, revision fb4d72b1323e | `uv run nemotron_h_fast.py OLD NEW` in [nemotron_h_fast](../nemotron_h_fast) | yes |
| [granite-4.2-30b_mixed_int4](https://huggingface.co/litert-community/granite-4.2-30b) `af93b670` | the weights ibm-granite/granite-4.2-30b, revision 9e668ce1c538 | `bash build.sh granite work-granite` in [dense_30b_work](../../dense_30b_work) | yes |
| [K2-Horizon-MoVA-36B-A4B_mixed_int4_ekv4096](https://huggingface.co/litert-community/K2-Horizon-MoVA-36B-A4B) `1101c9bb` | the weights IFM/K2-Horizon-MoVA-36B-A4B, revision 920c221b | the steps for `k2` in [north_mini_k2_mova_work](../../north_mini_k2_mova_work) | not tried: the steps are public, but they were not run a second time with the real weights |
| [North-Mini-Code-1.0_mixed_int4_ekv4096_mac_gpu](https://huggingface.co/litert-community/North-Mini-Code-1.0) `19700f49` | `North-Mini-Code-1.0_mixed_int4_ekv4096.litertlm` of its page, SHA-256 `4b7e0413` | [moe_form.py](../gpu_graph/moe_form.py) `COPY --steps products`, on a copy of that file | yes |
| [WeVisOne-VL-2B_int8_mac_gpu_longtext_v0200](https://huggingface.co/litert-community/WeVisOne-VL-2B) `d4922aa4` | `WeVisOne-VL-2B_int8_mac_gpu_v0200.litertlm` of its page (in the first table) | [text_rotation.py](../gpu_graph/text_rotation.py) `OLD NEW --tokens` | yes |
| [WeVisOne-VL-4B_int4_mac_gpu_v0210](https://huggingface.co/litert-community/WeVisOne-VL-4B) `e25e1403` | `WeVisOne-VL-4B_int4.litertlm` of its page, SHA-256 `6ae2e63e` | `fast.py file OLD JOINED --form activations.fp32 --no-test`, then [text_rotation.py](../gpu_graph/text_rotation.py) `JOINED NEW --tokens --sums32` | yes |
| [K2-Horizon-7B_int4_light](https://huggingface.co/litert-community/K2-Horizon-7B) `d19d6959` | the weights IFM/K2-Horizon-7B, revision 5f69be4e0de6 | `fast.py model IFM/K2-Horizon-7B NEW --bits 4 --rounding text --scales fit`, with the tool at 9ffd7d6, on a processor without AVX2 | yes |
| [granite-4.2-3b_int4_light_v0200](https://huggingface.co/litert-community/granite-4.2-3b) `481ee564` | the weights ibm-granite/granite-4.2-3b, revision 4e9c275e232f | `fast.py model ibm-granite/granite-4.2-3b NEW --bits 4 --rounding text --spread --scales row --form attention.rows`, with the tool at 0a13514, on a processor without AVX2 or with `--loops avx` | yes |
| [Ministral-3-14B-Instruct-2512_int4_light](https://huggingface.co/litert-community/Ministral-3-14B-Instruct-2512) `a2c0131e` | the weights mistralai/Ministral-3-14B-Instruct-2512-BF16, revision e4cc03482199 | `fast.py model mistralai/Ministral-3-14B-Instruct-2512-BF16 NEW --bits 4 --rounding text --text fast/sample_text_ko_ar.json --spread --scales row --form attention.rows`, with the tool at 0a13514, on a processor without AVX2 or with `--loops avx` | yes |
| [K2-Horizon-7B_int4](https://huggingface.co/litert-community/K2-Horizon-7B/tree/ac0b68dcd05bb8f9bf0090ee2d0f765902e9a241) `fa63b247` (in the page's history) | the weights IFM/K2-Horizon-7B, revision 4e551ff236ee | `fast.py model` with weights that were rounded by a sample text | in part: the rounding came from an earlier state of this tool |
| [K2-Horizon-32B_int4](https://huggingface.co/litert-community/K2-Horizon-32B) `7ddb592b` | the weights IFM/K2-Horizon-32B, revision 9ab212bfa8bb | the same | in part: the same |
| [Nanbeige4.3-33B_int4](https://huggingface.co/litert-community/Nanbeige4.3-33B) `88db78fa` | the weights Nanbeige/Nanbeige4.3-33B, revision df919e1e2cf0 | the same, then the word `fp16_fp32_accum` in the header (sums in 32 bits) | in part: the same |
| [NVIDIA-Nemotron-Labs-Dory2.0-4B_int4](https://huggingface.co/litert-community/NVIDIA-Nemotron-Labs-Dory2.0-4B) `606c0722` | the weights nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, revision d6a003a0790b | graph scripts of its own, and weights rounded by a sample text | no: the scripts are not public |
| [G9v3-39A5B_mixed_int4](https://huggingface.co/litert-community/G9v3-39A5B) `a9e1525d` | the weights ai9stars/G9v3-39A5B, revision 70213b14ea55 | graph scripts of its own | no: the scripts are not public |
| [nemotron35_bolt_74b_a9b_mixed_int4_ekv4096_mac_gpu](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Bolt-74B-A9B) `93e83707` | the weights nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16, revision e09a4cedb178 | graph scripts of its own | no: the scripts are not public |
| [Mistral-Small-4-119B-2603_int4_gpu_v0210](https://huggingface.co/litert-community/Mistral-Small-4-119B-2603) `09a2f98f` | the weights mistralai/Mistral-Small-4-119B-2603, revision 7ecb947bde38 | graph scripts of its own, and weights rounded by sample texts | no: the scripts are not public |
| [Qwen3.5-122B-A10B_int4_gpu_v0210_r2](https://huggingface.co/litert-community/Qwen3.5-122B-A10B) `c15cede2` | the weights Qwen/Qwen3.5-122B-A10B, revision dc4d348443bc | the same | no: the same. [qwen35_122b_a10b_work](../../qwen35_122b_a10b_work) makes an older, slower file |
| [Ornith-1.5-122B_int4_gpu_v0210_r2](https://huggingface.co/litert-community/Ornith-1.5-122B) `dce4cd35` | the weights ornith-ai/Ornith-1.5-122B, revision 7681ef608624 | the same | no: the scripts are not public |
| [NVIDIA-Nemotron-3.5-Super-VL-120B-A12B_int4_gpu_v0210_r2](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-LiteRT-LM) `ced20ed8` | the weights nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16, revision fb0ee0bc6b3f | the same | no: the same |
| [Qwen3.8-Flash-Next_int4_gpu_v0210_r2](https://huggingface.co/mlboydaisuke/Qwen3.8-Flash-Next-LiteRT-LM) `4098d491` | the weights Qwen/Qwen3.8-Flash-Next, revision 812d96e10a0d | the same | no: the same |
| [Llama-4-Scout-17B-16E-Instruct_int4_gpu_composite_v0210](https://huggingface.co/litert-community/Llama-4-Scout-17B-16E-Instruct) `83cdc876` | the weights meta-llama/Llama-4-Scout-17B-16E-Instruct, revision 92f3b1597a19 | graph scripts of its own | no: the scripts are not public |
| [gpt_oss_120b_mixed_int4_gpu_composite_v0210_ekv4096](https://huggingface.co/litert-community/gpt-oss-120b) `9055cc42` | the weights openai/gpt-oss-120b, revision b5c939de8f75 | the weights as in [gpt_oss_120b_work](../../gpt_oss_120b_work), then another activation and another graph, by scripts of its own | no: those scripts are not public |

The eight digits behind a name begin the SHA-256 of the file. A newer version of the tool can write other bytes: it can choose other prompt graphs, for instance. So can another processor where a sample text guided the rounding. There, `--loops avx` (newer than 9ffd7d6) runs on an x86 processor with AVX2 the loops of one without it. With these loops, K2-Horizon-7B_int4_light came out the same, byte for byte, on an AMD Ryzen 7 5800X and on an Intel Xeon E5-2650 v2, which has no AVX2.

On another processor, or with another version of NumPy or OpenBLAS, some bytes can still differ. `uv run fast.py test PUBLISHED NEW` then compares the weights first, and stops there if the rounding came out differently. In that case, let both files answer the same questions: [`ask` and `compare`](SMALLER.md#before-the-new-file-replaces-another).

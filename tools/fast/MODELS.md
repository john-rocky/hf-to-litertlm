# Which original models the tool takes

`uv run fast.py model` writes a `.litertlm` file from an original model ([how](README.md#from-the-original-model)). For a finished `.litertlm` file, see [which files it takes](README.md#which-files-it-takes).

Look for the type or the name of your model in the table. The type is `model_type` in the model's `config.json`.

If you do not find it, run [the command](README.md#from-the-original-model) all the same. When the tool cannot take a model, it says why and writes no model. That can happen with a listed type too, if its `config.json` holds a setting that the tool does not know.

| Type in `config.json` | Example on Hugging Face | What to know |
|---|---|---|
| **Text** | | |
| `aion_instruct` | [Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) | Its chat template writes a date: the one that `model` prints during the conversion, unless your program passes `current_date` in the extra context. |
| `olmicro` | [olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base) | A base model: add `--template plain` if it has no chat template. |
| `llama` | [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B), G9v3-3B, sarashina2.2-0.5b-instruct | |
| `granite` | [granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) | |
| `granitemoehybrid` | [granite-4.0-h-1b](https://huggingface.co/ibm-granite/granite-4.0-h-1b) | |
| `lfm3` | LFM3-1.7B | On a GPU, the file needs LiteRT-LM 0.21.0 or later. |
| `lfm2` | [LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | |
| `sage_ncp` | Sage-NCP Preview 9B | A reply can hold a stray `</think>` mark. |
| `k2_horizon` | K2 Horizon 7B | Only models without experts. |
| `nanbeige` | Nanbeige 4.3 3B | |
| `dory2` | Dory 2.0 | It runs some of its layers more than once for each token. `--passes` sets how often, 2 by default. |
| `nemotron_h` | [Nemotron Nano 9B v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2), Nemotron 3 Nano 4B | |
| `olmo3`, `olmo2` | Olmo 3, Olmo 2 | |
| `smollm3` | SmolLM3 | |
| `hunyuan_v1_dense` | Hunyuan | |
| `qwen3` | Qwen3-0.6B, Relic | |
| `qwen2` | Qwen 2 and 2.5 | |
| `phi3` | Phi-3-mini-4k | |
| `mistral` | Mistral | |
| **Mixtures of experts** | | [EXPERTS.md](EXPERTS.md) has the command and says more about these types. |
| `inkling2_loop` | Inkling 2 Mini | The file takes text only. If you wrote it with a copy of this tool from before January 2, 2027, update the tool and [write it again](EXPERTS.md#which-models-it-takes). |
| `nemotron_h` | [Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | |
| `minicpm5_moe` | [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | |
| `bailing_hybrid` | Ling 3.0 tiny, Moon-Beam 8B-A1B | |
| `qwen3_5_moe` | Qwen 3.5 with experts | |
| `minicpmo` | MiniCPM-o 5.5 | The file takes text, and with `--pictures` also pictures, which we have not tried with its real weights. It leaves out sound and speech. |
| **Models that read pictures** | | Add `--pictures`. Without it, `model` writes the text part alone; Unlimited-OCR-2 always needs it. [PICTURES.md](PICTURES.md#which-models-it-takes) has the sizes, grids and prompts. |
| `granite_docling` | [granite-docling-v2-2b](https://huggingface.co/ibm-granite/granite-docling-v2-2b), [granite-docling-v2-500m](https://huggingface.co/ibm-granite/granite-docling-v2-500m) | The files ask a GPU for 32-bit numbers. In 16 bits, the 2B model answered only `!` on an NVIDIA A100: if you wrote its file with an earlier version of this tool, write it again. |
| `idefics3` | [granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M) | The file asks a GPU for 32-bit numbers. |
| `unlimited-ocr` | [Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | It always needs `--pictures`: `uv run fast.py model baidu/Unlimited-OCR-2 page.litertlm --bits 8 --pictures --picture-weights inside`. It takes one page per conversation, which you [prepare first](PICTURES.md#unlimited-ocr-2). Run the file that this tool writes on a CPU: on an NVIDIA A100, LiteRT-LM 0.21.0 refused its decoder. |
| `qwen3_5` | [LightOnOCR-3-0.8B](https://huggingface.co/lightonai/LightOnOCR-3-0.8B), [LightOnOCR-3-4B](https://huggingface.co/lightonai/LightOnOCR-3-4B) | |
| `mistral3` | [LightOnOCR-3-1B](https://huggingface.co/lightonai/LightOnOCR-3-1B), [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B) | |
| `qwen2_vl` | [MinerU2.5-Pro-2605-1.2B](https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B) | |
| `minicpm_ocr` | [MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) | |
| `minicpmv4_7` | MiniCPM-V 4.7 | In 4 bits, the 1B model needs `--rounding text`. |
| `minicpmv4_6` | [MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6) | |
| `qwen3_5` | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | In a chat, [stray `</think>` marks](README.md#stray-think-marks-in-a-chat-with-qwen-35) can appear. For a file without pictures, `--past author` helps. |
| `qwen3_vl` | [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Still pictures only, no video. |
| `qwen2_vl` | [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) | Still pictures only, no video. |
| `deepseek_vl_v2` | [DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | A GPU can refuse its encoder. An NVIDIA A100 ran it. |
| `deepseek_vl_v2` | [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR) | Keep `--bits 8`, and [lay out each page first](PICTURES.md#deepseek-ocr-lay-out-the-page-first). GPUs other than a Mac's can refuse its encoder. |
| `mistral3` | Ministral 3 3B and 8B | |
| `internvl_chat` or `internvl` | [InternVL3_5-1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B), [InternVL3_5-1B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF) | |
| `internvl_chat` | [InternVL3-1B](https://huggingface.co/OpenGVLab/InternVL3-1B) | |
| `dots_ocr` | [dots.ocr](https://huggingface.co/dots-studio/dots.ocr) | For an upright A4 page at 200 dots per inch, as its authors advise, give [more cells and a longer context](PICTURES.md#which-models-it-takes). |
| `smolvlm` | [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | Still pictures only, no video. |
| `idefics3` | [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) | |
| `got_ocr2` | [GOT-OCR-2.0-hf](https://huggingface.co/stepfun-ai/GOT-OCR-2.0-hf) | |
| `phi3_v` | [Phi-3.5-vision-instruct](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) | |
| `llava_onevision` | [llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) | Still pictures only, no video. Send one picture per question. |
| **Earlier models** | | Where the model has no chat template, `model` sets `--template plain` by itself, and the file continues your text. |
| `phi` | [phi-1_5](https://huggingface.co/microsoft/phi-1_5) | Taken only if `qk_layernorm` in `config.json` is off. |
| `gpt_bigcode` | [tiny_starcoder_py](https://huggingface.co/bigcode/tiny_starcoder_py) | |
| `gpt_neox` | [pythia-410m](https://huggingface.co/EleutherAI/pythia-410m) | |
| `bloom` | [bloom-560m](https://huggingface.co/bigscience/bloom-560m) | |
| `gpt_neo` | [gpt-neo-125m](https://huggingface.co/EleutherAI/gpt-neo-125m) | |
| `gpt2` | [gpt2](https://huggingface.co/openai-community/gpt2), [distilgpt2](https://huggingface.co/distilbert/distilgpt2) | These two have room for at most 1,024 tokens of prompt and reply together (`n_positions` in `config.json`). `model` takes 960 by default and refuses a longer `--context` than 1,024. |

## Models with a SentencePiece tokenizer

Some models come with a SentencePiece `tokenizer.model` and no `tokenizer.json`. `model` then converts that tokenizer and compares the result with SentencePiece itself on a few hundred texts and every rule of its table of letters. It refuses a tokenizer that gives other tokens there, one with two BPE pieces of one score that can want the same letters, and, in some models, one with user-defined pieces that the tokenizer settings do not name or that start with a space. With a Unigram tokenizer, a run of several spaces can become the same tokens in another order. With a table of letters, a letter that carries two accents written as characters of their own can become other tokens than in SentencePiece. If a model has no chat template, give one with `--template FILE`. A base model only goes on with a text: for such a model, write `--template plain`.

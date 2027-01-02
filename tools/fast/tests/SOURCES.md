# Where the test data comes from

Some test files hold text that the makers of a model wrote. It stands here unchanged, under the licence of the page that it comes from:

| File and entry | Page on Hugging Face, revision | Licence | What is copied |
|---|---|---|---|
| `makers.json`, `aion` | [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) `f0323e11` | MIT | chat template |
| `makers.json`, `ernie-4.5-21b-a3b-thinking` | [baidu/ERNIE-4.5-21B-A3B-Thinking](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-Thinking) `4341bb42` | Apache-2.0 | chat template |
| `makers.json`, `kimi-vl-a3b-instruct` | [moonshotai/Kimi-VL-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct) `398eede0` | MIT | chat template, and the splitting pattern from `tokenization_moonshot.py` |
| `makers.json`, `qwen3-vl-30b-a3b-instruct` | [Qwen/Qwen3-VL-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) `9c4b90e1` | Apache-2.0 | chat template |
| `makers.json`, `seed-oss-36b-instruct` | [ByteDance-Seed/Seed-OSS-36B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct) `811c816c` | Apache-2.0 | chat template |
| `makers.json`, `phi-3.5-v` | [microsoft/Phi-3.5-vision-instruct](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) `12b77fb4` | MIT | chat template |
| `makers.json`, `phi-3-v` | [microsoft/Phi-3-vision-128k-instruct](https://huggingface.co/microsoft/Phi-3-vision-128k-instruct) `ed2772fa` | MIT | chat template |
| `makers.json`, `v-4.0` | [openbmb/MiniCPM-V-4](https://huggingface.co/openbmb/MiniCPM-V-4) `c0d840f2` | Apache-2.0 | chat template |
| `makers.json`, `intern-vl2` | [OpenGVLab/InternVL2-2B](https://huggingface.co/OpenGVLab/InternVL2-2B) `e4f6747b` | MIT | chat template |
| `makers.json`, `intern-3` and `intern-2` | [internlm/internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct) `28c99415` | Apache-2.0 | chat template (InternLM 2.5 has the same text) |
| `granite.json` | [ibm-granite/granite-4.0-h-1b](https://huggingface.co/ibm-granite/granite-4.0-h-1b) `d18cca4c` | Apache-2.0 | chat template |
| `earlier_minicpm.json`, `v-4.6` | [openbmb/MiniCPM-V-4.6](https://huggingface.co/openbmb/MiniCPM-V-4.6) `97328f3c` | Apache-2.0 | chat template |
| `minicpm_pictures.json` | [openbmb/MiniCPM-V-4.7-1B](https://huggingface.co/openbmb/MiniCPM-V-4.7-1B) `ad9bf379` | Apache-2.0 | chat template |
| `minicpm_pictures.json` | [openbmb/MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0) `883ca368` | Apache-2.0 | chat template |
| `dots_ocr.json` | [dots-studio/dots.ocr](https://huggingface.co/dots-studio/dots.ocr) `c0111ce6` | MIT | chat templates, and the prompt for a page from its README; its own agreement comes after the MIT licence |
| `llava.json`, `llava_onevision` | [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf) `74dd0bf8` | Apache-2.0 | chat template |
| `llava.json`, `llava_next` | [llava-hf/llava-v1.6-mistral-7b-hf](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) `2424fdd4` | Apache-2.0 | chat template |
| `idefics.json`, `granite-docling-258m`, and `test_docling_pictures.json` | [ibm-granite/granite-docling-258M](https://huggingface.co/ibm-granite/granite-docling-258M) `cfc93c2f` | Apache-2.0 | chat template (Granite Docling v2 has the same text) |
| `idefics.json`, the SmolVLM models | [HuggingFaceTB/SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) `d039ab0d` | Apache-2.0 | chat template (SmolVLM2 has the same text) |
| `qwen3_vl.json` | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) `89644892` | Apache-2.0 | chat template |
| `qwen35.jinja` | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) `851bf6e8` | Apache-2.0 | chat template |

The chat templates of three other models are not copied. We wrote short ones that give the same prompts: `deepseek-v2-lite-chat` and `v-2.6` in `makers.json`, and `llava` in `llava.json`.

Everything else about published models in these files is settings, and the names, types and shapes of their weights. No file holds a model's weights.

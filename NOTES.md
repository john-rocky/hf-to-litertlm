# Parler-TTS decoder length

Line numbers in this section refer to the original checkout at `ce53482`.

- `parler_work/contract.py:4` sets 96 generated positions. Lines 11–14 subtract nine codebooks for the aligned frame count, reserve 64 more positions for prompt tokens, and set 512 samples per frame at 44,100 Hz. The 32 description tokens go through a separate encoder. Both pinned checkpoints specify 2,610 in their own `generation_config.json`.
- `parler_work/speak.py:76` consumes the prompt once. Lines 83–105 feed back one delayed column at a time, suppress out-of-order EOS, offset book `b` by `b + 1` and discard aligned columns containing a special ID. Thus the old maximum was 87 frames × 512 = 44,544 samples (1.0101 s). `parler_work/reference.py:40` explicitly gave the same ceiling to the source generator.
- `parler_work/export.py:117` projects description K/V once. Lines 124–145 build one decoder step with 24 self-attention layers, 16 heads of width 64, an input cache per key/value and one new column per output. `parler_work/speak.py:60` allocates 48 float32 arrays of 159 positions and lines 66–73 copy them into the interpreter and append the new column on the host. Prefix recomputation was already avoided.
- `parler_work/export.py:49` slices a position table into each embedding graph. Line 186 fixes the DAC input at 87 frames. Lines 189–203 apply validity masks at each convolution scale. Extending that graph directly would scale its intermediate waveform buffers with maximum duration even for short clips. `pixai_work/export.py:77` serializes each graph once with inline weights. Generation steps are never unrolled into the file.
- The original commit (`ac27e82`) and its documentation (`docs/parler-tts.md:3`, `README.md:265`) record a bounded one-second comparison and a short phone fixture. They give no measured memory ceiling, export-time cutoff, or specific reason for choosing exactly 96. The concrete tradeoffs are cache memory, DAC activation memory and reference/check time. Most serialized bytes come from shared model weights. See [the measured comparison](docs/parler-tts.md).

# Curated shell cases

The shipped index at `24bbcd7` selects 23 cases from 24 Hub IDs. The two Qwen2.5 IDs select the same two-input conversion. The table gives the standalone shell behavior and the line of the case in this checkout. Every standalone source selection in the table is unpinned. “Hub ID” means the exporter receives the literal ID and loads the default Hub revision or a local directory at that relative path.

Output names are relative to `out/` for a standalone shell run and to `<--out>/curated/` for a locked run. In the table, `K` stands for the case key. The offline column is for a full model build from the fresh checkout and this run's Hub cache. It contains a cached Nanbeige tokenizer and no model weights. The launcher also needs Hub metadata to resolve and verify a source. The fixture suite supplies both locally.

| Shell case | Hub ID(s) | Shell file and line | Standalone source and preparation | Bundle output(s) | Offline here |
|---|---|---|---|---|---|
| `fastcontext-4b` | `microsoft/FastContext-1.0-4B-SFT` | `scripts/reproduce_llm.sh:41` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `granite42-3b` | `ibm-granite/granite-4.2-3b` | `scripts/reproduce_llm.sh:42` | Reuse `src_models/granite-4.2-3b` if present, else download Hub HEAD. Add the thought channel after export. | `K/model.litertlm`, plus `K/model_thought.litertlm` when the repack adds a channel | No |
| `nanbeige4.1-3b` | `Nanbeige/Nanbeige4.1-3B` | `scripts/reproduce_llm.sh:48` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `nanbeige4.2-3b` | `Nanbeige/Nanbeige4.2-3B` | `scripts/reproduce_llm.sh:49` | Hub ID passed to the dedicated looped-model exporter (`scripts/convert_nanbeige42.py:402`). | `K/model.litertlm` | No |
| `olmo2-1b` | `allenai/OLMo-2-0425-1B-Instruct` | `scripts/reproduce_llm.sh:50` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `olmo2-7b` | `allenai/OLMo-2-1124-7B-Instruct` | `scripts/reproduce_llm.sh:51` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `polaris-4b` | `POLARIS-Project/Polaris-4B-Preview` | `scripts/reproduce_llm.sh:52` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B` | `scripts/reproduce_llm.sh:53` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `qwen3-4b-thinking` | `Qwen/Qwen3-4B-Thinking-2507` | `scripts/reproduce_llm.sh:54` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `r1-distill-qwen-1.5b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | `scripts/reproduce_llm.sh:64` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `r1-distill-qwen-7b` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `scripts/reproduce_llm.sh:65` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `smollm3-3b` | `HuggingFaceTB/SmolLM3-3B` | `scripts/reproduce_llm.sh:66` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `twil-lm3` | `webAI-Official/TwIL-LM3` | `scripts/reproduce_llm.sh:67` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `jan-nano` | `Menlo/Jan-nano` | `scripts/reproduce_llm.sh:71` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `vibethinker-3b` | `WeiboAI/VibeThinker-3B` | `scripts/reproduce_llm.sh:72` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `falcon3-3b` | `tiiuae/Falcon3-3B-Instruct` | `scripts/reproduce_llm.sh:73` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `llama32-3b` | `meta-llama/Llama-3.2-3B-Instruct` | `scripts/reproduce_llm.sh:74` | Hub ID to the shared exporter. | `K/model.litertlm` | No |
| `spark-x2.5-1.7b` | `XHToken/Spark-X2.5-1.7B` | `scripts/reproduce_llm.sh:75` | Reuse/download `src_models/Spark-X2.5-1.7B`. Patch vendor code into its `-export` sibling. | `K/model.litertlm` (int4), `K-int8/model.litertlm` (int8) | No |
| `spark-x2.5-4b` | `XHToken/Spark-X2.5-4B` | `scripts/reproduce_llm.sh:82` | Reuse/download `src_models/Spark-X2.5-4B`. Patch vendor code into its `-export` sibling. | `K/model.litertlm` (int4), `K-int8/model.litertlm` (int8) | No |
| `ministral3-3b` | `mistralai/Ministral-3-3B-Instruct-2512` | `scripts/reproduce_llm.sh:98` | Reuse `src_models/ministral3-3b-text` if its config exists, else extract the text tower from Hub HEAD. | `K/model.litertlm` | No |
| `ministral3-3b-reasoning` | `mistralai/Ministral-3-3B-Reasoning-2512` | `scripts/reproduce_llm.sh:101` | Reuse `src_models/ministral-3-3b-reasoning-text` if the directory exists, else extract from Hub HEAD. | `K/model.litertlm` | No |
| `phi4-mini-reasoning` | `microsoft/Phi-4-mini-reasoning` | `scripts/reproduce_llm.sh:104` | Reuse/download `src_models/phi4-mini-reasoning`, then edit its sliding-window config in place. | `K/model.litertlm` | No |
| `qwen25-3b` | `Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4` | `scripts/reproduce_llm.sh:108` | Reuse `src_models/qwen25-3b-gptq-dequant` if present, else dequantize the GPTQ weights into the base checkpoint using both Hub HEADs. | `K/model.litertlm` | No |

## Build and replay

The existing Hub lookup resolves the primary commit. The launcher resolves the other input of the same indexed case when present. It checks source size and content against the pinned Hub tree, records SHA-256 and size for each staged file, and places those files at the exact relative Hub ID the case uses. Each run starts with empty `src_models/` and `out/` directories. The shared `dl` helper links only to a staged input. The Phi config is a private copy. The Spark patches, Ministral text extractions and Qwen dequantization run afresh. Explicit local input directories are refused before contacting the Hub.

All 23 case bodies keep their original commands. Only the shared shell prologue and `dl` need a locked mode. The two Python export drivers and Granite's thought-channel repack set the builder UUID and timestamp in the packing process. The launcher checks the resulting header before hashing. The case selects its own precision and runs under the converter interpreter with the Hub offline.

On shell success, the launcher writes a lock beside every produced `.litertlm` using `convert.write_lock` and publishes the output directory by rename. A failed case publishes no bundles or locks. Repeated builds in the same output directory publish to `curated-2/`, `curated-3/`, and so on. The report lists the published locks.

The verifier invokes `convert.py` with the indexed Hub ID, `--curated`, the recorded key and all full revisions. It selects the rebuilt lock by the original bundle's relative path. This distinguishes both Spark variants even though both files are named `model.litertlm`. Direct standalone Bash commands continue to use the shell's original input and output conventions.

## Offline validation

The fixture tests drive the actual shell case for every indexed ID using tiny source files and a small LiteRT-LM packer. They replay each lock, exercise the real Granite thought-channel repack, check both Spark output paths and both Qwen2.5 input pins, and cover local input refusal, failed and repeated builds, and a verifier DIFF.

A separate network-disabled run drove the Qwen3-1.7B case with the real exporter and a locally initialized one-layer Qwen3 checkpoint. The initial export and replay produced identical 285,680-byte bundles. No published model weights were used.

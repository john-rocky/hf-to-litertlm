# PaddleOCR-VL page reader

The conversion command supports Linux x86-64 and macOS arm64. The root
`uv.lock` lists `litert-converter` wheels for these two platforms.
The measured runs used Linux x86-64 CPU.

From a checkout with Python 3.12 and the root lock, run

```sh
uv run --frozen python scripts/convert.py PaddlePaddle/PaddleOCR-VL-1.8 --revision 104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5 --out out/page
uv run --frozen python scripts/verify_lock.py out/page/PaddleOCR-VL-1.8.lock.json
```

Substitute a finetune and its revision in the first command. **Omit
`--task`** for PaddleOCR-VL. The converter recognizes the checkpoint during
its usual config lookup. Explicit `--task document` selects the pinned
document handlers or rejects the request before that lookup, even with a
revision. Add `--check` for preflight alone.

Replay rebuilds the bundle with the CPU check disabled and
compares its SHA-256. Choose a fresh, empty output directory for each run,
including preflight. **One fresh output folder serves one conversion.**
Other routes can replace files in a shared directory. An invalid command
line (for example, an unknown `--recipe`) can fail during argument parsing
before the converter writes its first report. A reused folder may still
contain an older report, including a pass from another command.

After argument parsing, the converter retires previous identities and
writes its initial report. This replaces any old report even on a later
refusal. Paddle takes an exclusive directory claim at dispatch and accepts
only that one regular `convert_report.json` with the same parsed JSON
content as the initial report for this request, including its timestamp.
Both LF and CRLF line endings work. The PaddleOCR-VL route uses UTF-8 for
the text files it reads and writes directly and LF for its own JSON output.
The converter scores a temporary file, verifies its digest again and
publishes it at the final path only after a pass. A `--no-gate` build
stays under `unscored/` with status `built`.

## Checkpoint contract

The document route recognizes `paddleocr_vl` with architecture
`PaddleOCRVLForConditionalGeneration`. It reads each safetensors header by
HTTP range, including shards in `model.safetensors.index.json`. It checks
the 18-layer 1024-wide decoder (16 query and 2 KV heads of width 128),
27-layer 1152-wide tower, patch size 14 and 2×2 projector before fetching
weights. Both flat and nested text configs work. The vocabulary may change.
A stored output head takes precedence over a tying flag. A tied checkpoint
may omit it. The original pooling head and packing positions are unused.

Use floating-point weights, the checkpoint's own `tokenizer.json` and a
default chat template with the PaddleOCR image-first turn. Tiny models,
incompatible shapes and pre-quantized or converted layouts are refused.
Header dimensions and byte offsets must be integers. The ranges must match
the shapes and floating dtypes and exactly cover each shard without gaps or
overlap. Safetensors metadata must map strings to strings.

Preflight refuses a root `adapter_config.json` or ambiguous weights before
reading a shard header. Root names are case-sensitive.

* Weights are either one root `.safetensors` file or exactly the shards in
  the root `model.safetensors.index.json` weight map. Shard names must match
  `[\w.-]+\.safetensors` in full.
* The route fetches the index when present, `config.json`, `tokenizer.json`
  and, when present, `generation_config.json`, `tokenizer_config.json`,
  and `chat_template.jinja`. At least one template source is required.

Any additional root `.safetensors` file makes the selection ambiguous.
The route skips every other file, including nested checkpoints, training
logs and side exports. It records their count and the first 20 paths in
sorted order under `decisions.ignored_files` in `convert_report.json`.
License information comes from model card metadata.

An inactive `quantization_config` can contain calibration defaults.
An active method, type, mode or bit width still prevents conversion.
The same native shape and floating dtype checks apply to every selected
tensor, including when a block is empty. The separate `quantization` and
`compression_config` checks are unchanged.

### One-image prompts

The installed model class handles the source. No checkpoint Python or
template is executed. Preflight replaces CRLF with LF before hashing each
default template. The raw size limit is 64 KiB. Unknown hashes appear in
the refusal. If both sources supply a template, their prompt forms must
agree. The report records the checkpoint and bundle template digests.

Each supported template accepts one user message containing an image item
followed by a text item. Templates that require a string and a separate
image are unsupported. The first turn starts with the following exact string,
where `<text>` stands for `OCR:` or `Table Recognition:` and `\n` denotes a line feed.

```text
<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|><text>\nAssistant:
```

Append one final character according to the source SHA-256.

| SHA-256 after line ending conversion | Final character |
|---|---|
| `2f27812dab7f333e471884e0c803d807f11953d5453140dfb1aaba234f872bc8` | LF |
| `ab4f984a185809daf6d36ebb6efa7a27c5fe7772ed7b0f0cabd3a1b30a2069cd` | space |
| `344fea8b69546526a00996468f86f583fd65441582a36f2fa4abc794aa94094c` | space |

The route builds the reference string and the native one-image template
itself. It checks both prompts before expanding the image placeholder.
The runtime supplies the start ID from bundle metadata. A different
start or image marker changes the first turn and fails preflight.

### Greedy generation

The pinned 5.14.1 loader selects the local file and resolves nested model
settings with remote code disabled. A standalone `generation_config.json`
with absent or null `eos_token_id` disables EOS even if `config.json` gives
an ID. At least one in-vocabulary integer stop ID must resolve. The CPU
check compares the runtime's stops to the list used by the original.

Preflight checks both explicit settings, including shadowed entries, and
the resolved settings against the installed defaults. Booleans are distinct
from numbers. These settings can vary for the fixed call.

* The full input IDs and all-ones attention mask are supplied for one
  unpadded row. Integer `bos_token_id`, `decoder_start_token_id` and
  `pad_token_id` do not select tokens. Both sides use a cache regardless
  of `use_cache`. The explicit 513-token lookahead overrides stored
  `max_length` and positive `max_new_tokens`.
* Greedy decoding skips `temperature`, `top_k`, `top_p`, `min_p`, `top_h`,
  `typical_p`, `epsilon_cutoff` and `eta_cutoff`. A single beam skips
  `length_penalty`, `diversity_penalty`, `low_memory` and `early_stopping`.
* No assistant is active, so `num_assistant_tokens`,
  `num_assistant_tokens_schedule`,
  `assistant_confidence_threshold`, `assistant_ensemble_weight`,
  `max_matching_ngram_size`, `assistant_lookbehind` and `target_lookbehind`
  have no effect. The dynamic CPU cache ignores `max_cache_len` and
  `disable_compile`.
* The reference requests IDs directly. `return_dict_in_generate`,
  `output_scores`, `output_logits` and `output_hidden_states` do not
  control token choice. `transformers_version` and `_from_model_config`
  describe serialization.

Zero minimum lengths, unit repetition penalties and `guidance_scale=1`
leave logits unchanged. Preflight refuses sampling, multiple beams,
positive minimum lengths, nonzero n-gram restrictions, forced or
suppressed tokens, active penalties, alternative search modes, custom
processors and stops, and unknown standalone settings. Only the CPU
check establishes conversion parity.

## Using the file

```python
import litert_lm as lm

cpu = lm.Backend.CPU(thread_count=4)
greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=0)
with lm.Engine("out/page/PaddleOCR-VL-1.8.litertlm", backend=cpu, vision_backend=cpu) as engine:
    with engine.create_conversation(sampler_config=greedy, max_output_tokens=512) as chat:
        print(chat.send_message(lm.Contents.of(lm.Content.ImageFile("ocr_pages/notice.png"), "OCR:")))
```

Use **one page first in a fresh conversation**. The fixed 560×560 grid
places 400 image embeddings at offset 5. All prefill lengths (128, 512,
1024) and decode index the same temporal, row and column angle table.
The 4096-position cache still uses linear addresses. The template retains
the space after `User:` and the selected suffix after `Assistant:`. The decoder and
embedder use fp16 weights and the vision tower and adapter use per-channel int8
weights with float32 computation. The encoder applies the learned layer
normalization scale before the inverse standard deviation to keep that
scale out of the quantized projections. GPU composites are checked
structurally. Multi-turn, multi-image, arbitrary image positions,
phone performance and parity at native page resolution are outside this check.

## CPU check

`check/ocr_check.json` compares greedy float32 PyTorch and released LiteRT-LM
outputs with the same RGB pixels and a 512-token limit. The base fixtures
are eight 560×560 PNGs. Card languages add available pages for vi, ja, ko,
hi, ne, bn, th, ar and ru. Both engines run `OCR:` on every page and
`Table Recognition:` on the table page. **Only `OCR:` replies contribute
to readability and to the pool of edits and original characters.**
The table probe can only fail a conversion.

Detection ignores code fences. Any of these triggers the extra check.

- An HTML table tag or an OTSL cell tag.
- Two pipe rows anywhere in the reply, including separator rows.
- Two adjacent lines with the same delimiter (comma, tab or semicolon)
  and the same field count of at least two. Each line handles its own
  quotes, so a quote around a whole table cannot hide the rows.
- Two CSV records with the same delimiter and field count as above,
  even if other records or blank lines separate them. Python's `csv`
  reader handles quoted fields that span lines. It parses the whole
  reply and each block between blank lines, ignoring empty records.

When triggered, the bundle's reply to that same prompt must independently
meet the per-page edit limit and keep the required units. The comparison
uses both complete raw replies, including fences and surrounding text.
The result appears in `pages` with its own edits, character count and
kept units. Otherwise `table_probes` records both replies and the reason
for excluding them, with no effect on the score. Errors or crashes on
either side always fail the check, even for a flat or empty probe.

Both engines get a budget of 513 tokens. Only the first 512 count.
PyTorch exposes the IDs, so the report records the actual stop ID.
LiteRT-LM 0.20.1 conversations expose a decode count including EOS but
can also return partial text at context exhaustion. The Python and native
checks infer `stop` only for a positive count below 513 with at least 128
positions left in the measured executor context after prefill and decode. This reserves
one full smallest prefill block to keep boundary effects out of the
inference. An ambiguous short return is `unknown` and fails. At 513 the
check records `length` and repeats the greedy conversation with 512 tokens
to recover the exact scored text.

### Why a short return can imply EOS

The following paths refer to [LiteRT-LM v0.20.1](https://github.com/google-ai-edge/LiteRT-LM/tree/e88157cd09316fbc8d55956c9e46a05c61c31f42).
Python requires both `litert-lm` and `litert-lm-api` at 0.20.1.
After each decode, including prefix replay, Python checks every
`litert_lm` module in `sys.modules` against the API wheel's RECORD.
The import origin and file path must agree with the module name, and
each file must match its recorded SHA-256. The conversation must use
the binding's mapped library. The audit checks all mappings from the
package and any other copy with a reader library name against the same
RECORD. It uses the Linux process maps (including device and inode),
dyld on macOS or process memory maps on Windows. Missing evidence,
a shadow import or a replacement library leaves the finish unknown.
This assumes trusted installation metadata and files that stay in place
during inference.
The native reader requires the corresponding verified build below.
Any other reader gives `unknown`.

Both readers query `litert_lm_benchmark_info_get_max_num_tokens` on the
conversation after prefill (`c/engine.h` lines 1942–1960). Python uses the
wheel's C binding because its public benchmark object omits this field.
`runtime/core/tasks.cc` lines 719–724 record the resolved executor setting
after `runtime/executor/llm_litert_compiled_model_executor.cc` lines
104–118 and 2478 clamp it to the static cache. A missing or zero measurement
leaves a short return `unknown`. Each reader takes its own measurement.
The requested export size and the saved reference context cannot establish
how much room remained at runtime.

* `runtime/conversation/conversation.cc` lines 709–763 and 981–1073 wait for
  the callback and start decode after prefill. Append-only calls can return
  without decoding (lines 755–757 and 852–897). The reader always sends
  one complete turn in a new conversation. A full prefill fails at lines
  1016–1026. Cancellation and errors fail at
  `runtime/conversation/internal_callback_util.cc` lines 289–317.
* `runtime/core/session_advanced.cc` lines 291–346 queue the decode with the
  call or session token budget. The execution managers call `Tasks::Decode`
  in `runtime/framework/resource_management/threaded_execution_manager.cc`
  line 1209 or `serial_execution_manager.cc` line 968.
* `runtime/core/tasks.cc` lines 140–160 and 944–949 give all normal loop
  exits. Before the output budget (lines 156–158), these are a **stop
  sequence** with no fixed benchmark target (144–147), a **positive
  benchmark target** reached (148–152), or the **context limit** (153–155).
  The stop detector matches the configured sequence for each candidate
  (`runtime/components/stop_token_detector.cc` lines 118–135 and 169–176,
  `runtime/core/tasks.cc` lines 419–435). Here there is one candidate and
  every sequence is one EOS ID. Cancellation and step errors propagate
  (lines 860–876 and 896–900).
* The benchmark target stays zero. Enabling counters in
  `python/litert_lm/engine.py` lines 140–141 and `c/engine.cc` lines
  853–860 creates default parameters (`runtime/engine/engine_settings.cc`
  lines 743–748, `runtime/proto/engine.proto` lines 15–28). Neither reader
  calls the separate setter at `c/engine.cc` lines 872–879.
* `runtime/core/tasks.cc` lines 985–1005 count executor steps and distinguish
  context exhaustion from completion. The callback can accept either as
  successful (`runtime/conversation/internal_callback_util.cc` lines
  319–342). This leaves only EOS and context exhaustion for a successful
  short decode on this path. The context reserve above excludes the latter.

### Passing the comparison

* Missing pages and errors fail. For every scored pair, a bundle must stop
  wherever the original stops and must answer a nonempty reference.
* Raw Unicode Levenshtein distance, including spaces and newlines, may
  reach `max(1, floor(0.01 × original characters))` per scored reply.
  Across `OCR:` replies alone, the limit is `0.005 × total original characters`.
* Every source-read line or cell of at least four characters must survive.
  Only unit matching applies NFKC and removes all whitespace.
* The original must read at least half the units on at least half the
  eligible pages (card languages, English when absent). Each image
  counts once and qualifies only through its `OCR:` reply.
  Otherwise the check is inconclusive and fails.

Only a passing CPU check yields `converted_pass` in `convert_report.json`.
See [the fixture sources](../ocr_pages/ATTRIBUTION.md) to regenerate the pages.

## Native reader

A passing conversion saves three original replies and the corresponding
PNGs in `check/phone/`. These are the paragraph, the table and the first
added language page in fixture order (otherwise Chinese), all with their
ordinary page prompt. The shared reader uses CPU vision and greedy decode.
Build on Linux with a C compiler, Python 3.12 and, for Android, a Linux NDK
with `ANDROID_NDK_HOME` set. The build checks the release archive SHA-256
and writes `page`, `liblitert-lm.so` and `build.json` together. Use a trusted
local build. The host checks the release library digest for the selected
platform, the reported release, and the build record binding the source,
executable and library by SHA-256. The build record detects stale or mixed
files. It is generated locally and carries no signature.

```sh
curl -fLO https://github.com/google-ai-edge/LiteRT-LM/releases/download/v0.20.1/litert_lm_c_api-1.1.0.zip
bash ocr_pages/build_reader.sh linux litert_lm_c_api-1.1.0.zip out/reader-linux
bash ocr_pages/build_reader.sh android litert_lm_c_api-1.1.0.zip out/reader-android

OCR_READER_DIR=out/reader-linux python3 ocr_pages/phone_check.py --local linux out/page cpu fp16

export OCR_READER_DIR=out/reader-android
bash ocr_pages/phone_check.sh "$SERIAL" out/page cpu fp16
bash ocr_pages/phone_check.sh "$SERIAL" out/page gpu fp16
```

Set `SERIAL` to the Android device serial. The host needs adb for the two
phone commands. Each run creates a private temporary directory on the
device and removes it on exit. No phone setting changes. As in the PixAI
script, the optional backend and variant default to `gpu` and `f32`.
The variant (`fp16`, `f32` or `int8`) labels the checked bundle. Use
`fp16` for this route's decoder. The reader verifies the bundle digest.

See `check/phone_<variant>_<backend>.json` (or `check/linux_<variant>_<backend>.json`
for the local run) for `passed`, per-page replies, prefill and decode
tokens per second and the same check applied to the three pages. Exit 0
means pass, 1 means a run or check failure and 2 means bad arguments or
missing inputs. The phone and Linux results are separate from the full CPU check.

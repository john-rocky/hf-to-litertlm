# Unlimited-OCR

This route was tested on Linux x86-64 CPU. It has not been tested on macOS arm64.
The pinned Schift checkpoint **passed the CPU check on all nine pages**
with zero text edits. From a clone, run

```sh
uv run --frozen python scripts/convert.py schift-io/schift-ocr-1-beta --revision 8fc26dce9ef6c0307a9067ee39a97ae15ccd1cbf --out out/schift
```

The Baidu base checkpoint **failed the CPU check** on Linux x86-64 CPU.
The following command builds a reproducible bundle and lock, then exits 1
with `converted_check_failed`. Two of eight pages failed. The notice split
two boxes into four. The words stayed the same, but comparing text by box
counted 72 edits, exceeding both the page and pool limits. On the dense
page two right edges moved by 37 and 27 units, beyond the 20-unit limit.

```sh
uv run --frozen python scripts/convert.py baidu/Unlimited-OCR --revision 17613a82366d5139300f00cf8984aef90dbfe57f --out out/ocr
```

The commands require uv, Python 3.12, Bash and curl. To check whether a
build reproduces the same bundle, run the matching command below.

```sh
uv run --frozen python scripts/verify_lock.py out/schift/schift-ocr-1-beta.lock.json
uv run --frozen python scripts/verify_lock.py out/ocr/Unlimited-OCR.lock.json
```

Leave `--task` unset so the converter can identify the model from its config.
Add `--check` to inspect the config, index, safetensors headers and small
files without downloading weights. A conversion records the resolved revision,
card languages and licence, source hashes, isolated dependencies, recipe and
bundle sections. Lock replay rebuilds without running the page comparison.

## Input contract

The first generation declares `UnlimitedOCRForCausalLM` and either
`unlimited_ocr` or `unlimited-ocr`. The text stack uses full multi-head
attention, 1D RoPE, a 128-token window, dense initial layers and greedy
softmax MoE routing. Layer and expert counts, top k, head count and MLP
widths come from the checkpoint. The SAM ViT-B and CLIP-L encoder and
linear adapter require a 1,280-wide decoder. Before any weight download the
route reads two HTTP ranges per safetensors file, including unindexed copies
and subdirectories. Every shape must be a list of nonnegative integers.
Each offset pair must describe exactly the bytes implied by shape and dtype.
Sorted spans must cover the payload from byte zero to the end determined
from HTTP Content-Range, without gaps or overlaps. Every file must contain
compatible float tensors, apart from the optional int64 CLIP position
index buffer. The exporter checks that buffer's values.

The largest measured checkpoint had 7,277,992,456 payload bytes. Linux
x86-64 CPU runs peaked at 59,489,140,736 bytes of scoped memory (55.40 GiB)
and 66,274,033,664 bytes on disk (61.72 GiB). With 80 GiB RAM and 75 GiB
disk, the preflight ceiling in bytes is

```text
floor(7,277,992,456 × min(80 × 2^30 / 59,489,140,736,
                          75 × 2^30 / 66,274,033,664)) = 8,843,604,873
```

Disk sets the smaller factor, about 1.215116. The route first checks the
config at two bytes per parameter, then sums the actual selected payload
sizes from validated headers including buffers. An unselected float copy
adds no download cost. This proportional estimate cannot guarantee the
peak of a new architecture.

Converted layouts, quantized weights, tiny test models and
incompatible prompt formats are refused. The second generation has
DASH attention and a separate recipe. A compatible source supplies its own
`tokenizer.json` and single-turn template, either as Jinja or the verified
`plain` conversation template used by the author's inference code.
The converter never renders checkpoint Jinja. It checks both the exact
bytes of `chat_template.jinja` and the UTF-8 text of any `chat_template`
in `tokenizer_config.json`. The known SHA-256 is
`690dcec206a691b4876d70db7092b6b0ae14cb8b51396e4c89a25b777f5a6830`
from the pinned Baidu revision. The tested finetune at
`8fc26dce9ef6c0307a9067ee39a97ae15ccd1cbf` has no Jinja text and
uses the hash-pinned `conversation.py` plain template. The reference changes one image-mask
device move for CPU inference.

### Which code runs

The route keeps the checkpoint's config, tokenizer and weights. For each
of the five modules below it uses the checkpoint copy only if its SHA-256
is known. Otherwise it fetches that file from `baidu/Unlimited-OCR` at
`17613a82366d5139300f00cf8984aef90dbfe57f` and checks its original SHA-256
before staging it. A missing module also uses the original. The prompt
and template requirements still apply. In `decisions.author_modules`,
each entry gives the checkpoint SHA-256 (null if absent), the selected
SHA-256 and the copy used, `checkpoint` or `pinned original`. The CPU check
compares against this selected implementation. It says nothing about the
behavior of any replaced code.

The root `auto_map` can name `modeling_unlimitedocr.UnlimitedOCRConfig`
for configuration and `modeling_unlimitedocr.UnlimitedOCRForCausalLM`
for the model. The reference imports these classes directly from
`modeling_unlimitedocr.py`. Its relative imports are `modeling_deepseekv2.py`,
`configuration_deepseek_v2.py`, `deepencoder.py` and `conversation.py`.
The decoder also imports that same configuration module. The vision
export loads the selected `deepencoder.py` directly.

In the pinned reference release (4.57.1), `configuration_utils.py` builds
the explicit class from the local dictionary and `modeling_utils.py`
constructs that model with the supplied config and local safetensors.
Neither call uses the automatic class lookup in `models/auto/`. The
nested language dictionary does not select classes. The tokenizer reads
`tokenizer.json` directly. Only the five checked modules enter the private
source directory, so even the optional `custom_generate/generate.py` lookup
in `generation/utils.py` finds no script. Other root scripts and all
subdirectory scripts stay out. `decisions.ignored_files` gives the count
and first 20 sorted names of unrelated files.

The route creates isolated environments under the converter environment's
`uocr/` directory. The graph exporter uses the hand recipe's litert-torch
0.9.3 with the dependency versions in `unlimitedocr1_work`. The two builders
use 0.19.0 and 0.19.1. Plan for tens of GiB of temporary disk and RAM.

## Reading one page

Use a fresh conversation for each image. Apply EXIF orientation and Pillow
`ImageOps.pad(image.convert("RGB"), (1024, 1024), color=(127, 127, 127))`
before sending the PNG. The fast_vlm template always renders the image
and `document parsing.`. There is no free-form instruction, crop mode,
page history or second image. The 277-token prompt needs `prefill_278`.
The graph reserves 277 prompt slots and a ring of 128 generated positions
in a 4,096-token context. Vision weights are fp16. The embedder and
decoder use int8 weights except for the float RoPE table and non-FC constants.

The route gives every routed expert a separate int8 down projection. A
single concatenated weight shares each output scale across all experts,
so an outlier in one can reduce precision in all the others. Separate
projections let the quantizer choose scales per expert and output row.
They also isolate dynamic activation ranges at runtime. The decoder sums
the partial outputs after routing. Gate and up projections remain fused
because their output rows already belong to individual experts. The
standalone hand export keeps its original layout by default.

## CPU check

The reference runs the hash-checked author model in float32. LiteRT-LM
runs the bundle on CPU. Both receive the same padded pixels and prompt.
Both use greedy decoding, a cache and EOS ID 1. Generation settings are
checked against the converter's Transformers defaults, including shadowed
entries. The single-page configuration accepts the author's default
32,768-token ceiling. Both engines use a shorter budget for this check.
For the base checkpoint both apply a 35-token repetition ban in a sliding
window of 128 tokens. The finetune requests no ban. An unsupported or
incomplete window setting stops conversion before weight download.

Each engine can generate 1,025 tokens. Only the first 1,024 count.
The reference checks the emitted EOS directly. The shared checker audits
the installed and loaded LiteRT-LM 0.20.1 reader and queries the executor
for its context size on each conversation. A successful decode of at most
1,024 tokens including EOS counts as a stop only with the expected 277
prefill tokens and at least 128 context positions left. Unknown finishes
fail. At 1,025 tokens a fresh greedy conversation limited to 1,024 recovers
the scored prefix and the result is marked as a length limit.

The eight fixed pages include English and Chinese. Add each of the nine
language pages explicitly listed by language code on the model card.
When the card lists no specific language, soundness uses English.

`check/ocr_check.json` records the raw outputs, layout and scored texts.
The CPU check renders the preamble and each box separately. It hides
unfinished markup at the end of the reply, keeps the words inside
reference tags, separates adjacent table cells with a vertical bar and
puts each row on its own line. Other tags become spaces. It trims each
line, collapses repeated spaces and drops empty lines.

After NFKC and whitespace removal, the same reading text determines
edits, character counts, unit retention and whether a reply is empty.
The page score sums Levenshtein edits for the preamble and each pair of
boxes in order. Unmatched text counts against an empty string. The page
allowance is the larger of one edit and 2% of reference length rounded
down. The pool allows 2% of all reference characters. A stop in the
original requires a stop in the bundle. Every reference-read true unit
of at least four characters must
survive after NFKC and whitespace removal. Each occurrence counts once
per normalized unit on each side, including repeated cells. The reference
must read at least half the units on at least half the eligible pages,
or the result is inconclusive. Missing, crashed or unexpectedly empty results fail.

A box starts a line after optional spaces or tabs. Its header runs from
`<|det|>` to `<|/det|>` or from `<BLOCK>` to `<FORK>` (optionally preceded by
`<PAGE>`). It needs a nonempty label, an optional level and four bracketed
coordinates from 0 to 1000. After clamping 1000 to 999, width and height
must be positive. Text after the header belongs to that box until the next
box line. Earlier text is the preamble. Both replies must have the same box
count and labels in the same order. A stray layout tag fails the page.
On either side, the entire line prefix through the closing delimiter
must contain only printable ASCII and tabs. Only CR, LF and CRLF start
new lines. Text outside headers can use any script.

Each coordinate may move by at most 20 units. Malformed original replies
also count against reference readability. On up to two pages, a near tie
can excuse excess page edits or coordinate shifts.
The first differing token must be the original's second choice with a
raw logit gap below 0.1. The repeat must record exactly four threads
and reproduce the original IDs and finish. Only emitted
bundle IDs can establish a near tie. Retokenized text cannot do so.
The pinned conversation API normally returns text and counters only,
so those replies cannot earn an exception. All edits count in the pool.

Exit 0 indicates success for the requested operation. Check the report for
`accepted` (inspection), `built` (`--no-gate`) or `converted_pass`. Exit 1
indicates a failed CPU check, 2 a refusal, 3 a build error and 75 a
persistent Hub rate limit. A matching lock proves the file was reproduced.
Check the OCR verdict separately before using a bundle.

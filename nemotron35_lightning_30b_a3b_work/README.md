# NVIDIA Nemotron 3.5 Lightning 30B-A3B on LiteRT-LM: the Nemotron-3-Nano-30B-A3B graph with Lightning's weights, template and tokenizer

[nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16)
(revision `a9904d24`, OpenMDW 1.1) has the architecture of Nemotron-3-Nano-30B-A3B and Nemotron-Labs-Cascade-3-30B-A3B:
52 layers, 23 Mamba-2, 23 mixture-of-experts and 6 attention, in the same order. The graph writer, its LiteRT patch, the
scale scan, the safetensors reader and the check of the finished file are those of
[`../nemotron3_nano_30b_a3b_work/`](../nemotron3_nano_30b_a3b_work/), unchanged. That page explains the graph.

The result is the int4 and int8 file of
[litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/litert-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B).
The same scripts also write an all-int4 form. The model page does not have that one.

| form | routed experts | Mamba-2 projections, shared experts, attention | token table, lm_head |
|---|---|---|---|
| int4 and int8, the published `nemotron35_lightning_30b_a3b_mixed_int4_ekv4096.litertlm` | int4, blocks of 32 | int8 per channel | int8 per channel |
| all-int4, `nemotron35_lightning_30b_a3b_int4_ekv4096.litertlm`, not on the model page | int4, blocks of 64 | int4, blocks of 64 | int4, blocks of 64 |

In both, the router, the norms and the Mamba-2 convolution, A, D and dt bias are fp32, the signatures are `prefill_128`,
`prefill_1024` and `decode`, the cache holds 4,096 tokens, and the file declares fp32 activations. The fp32 tensors are
0.028 % of the 31,577,940,288 weights. Each int4 block and each int8 row takes its scale from its largest absolute value;
an int4 scale is never below 2^-14. No calibration data is used and nothing is trained.

## What is different from the two earlier models

- **Layer order.** The config names the layers in `layers_block_type` and has no `hybrid_override_pattern`.
- **Draft head.** The checkpoint also holds 270 `mtp.*` tensors of a draft head for speculative decoding. The packer does
  not read them, and they are not in the files.
- **Token table.** `--embed int4` is new. It writes the token table in int4 blocks, for the all-int4 form.
- **Chat template.** `make_template.py` makes it from the checkpoint's `chat_template.jinja` with four edits:
  1. a message's content may be a list of text parts;
  2. `messages[0]` is read only when the list is not empty;
  3. an earlier assistant turn always has an empty thought, also while a tool call is being answered;
  4. a tool's result, which LiteRT-LM passes as a `tool_response` part, goes into the template's `<tool_response>` block.
- **Metadata.** The `thought` channel starts at `<think>` and a newline, as in the Nano's file. The metadata also says how
  LiteRT-LM reads a tool call (`tool_call_config`).

## Files

| file | what it does |
|---|---|
| `nh_pack.py` | the Nano's packer with the two additions above (layer order, `--embed int4`). |
| `make_template.py` | writes the chat template from the checkpoint's own; it stops if that file is not the pinned one or if an edit does not fit. |
| `template/lightning_guard.jinja` | its output. |
| `make_litertlm.py` | writes the `.litertlm`: Cascade-3's script with this checkpoint's tokenizer sha256, channel, template and tool calls. |
| `tiny_ckpt.py` | writes a random 5-layer checkpoint with this config's names, to try the steps without the real weights. |

## The runtime it needs

LiteRT-LM 0.21.0, the version the file was checked on. Keep the GPU cache off (`cache_dir=":nocache"` in Python): with an
earlier model of this architecture, Mac GPU starts that read a cached program gave wrong answers on LiteRT-LM 0.19.1
([its README](../nemotron3_nano_30b_a3b_work/README.md)).

## What you need

- Linux x86-64 with `git`, `uv` (it brings the two Pythons) and `bazelisk` (Bazel, for the graph writer).
- About 150 GB of free disk for the published file, or 170 GB for both forms. The checkpoint takes 66 GB. The pack, the graph
  and the finished file each take about 20.6 GB (17.9 GB for the all-int4 form). Building the writer took 12 GB; the
  compiler toolchain that Bazel downloads and unpacks is 7 GB of that.
- Memory: for the published file the packer took 4.4 GiB and the graph writer 19.3 GiB; for the all-int4 form 4.5 GiB and
  16.9 GiB.
- Time: for the all-int4 form the packer took 13 minutes of processor time and the graph writer 20 seconds. Bazel built the
  graph writer in 30 minutes on a machine with other work. The download of the checkpoint was not timed on its own.

## Setup

```bash
git clone https://github.com/john-rocky/hf-to-litertlm.git
cd hf-to-litertlm/nemotron35_lightning_30b_a3b_work     # everything below runs in this folder

# The Python for the packer, and the Python that writes the .litertlm.
uv venv -p 3.13 vpack
uv pip install --python vpack/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
uv pip install --python vpack/bin/python numpy==2.5.4 safetensors==0.8.0 ai-edge-quantizer==0.10.1 \
  flatbuffers==25.12.19 huggingface_hub
uv venv -p 3.12 vbundle
uv pip install --python vbundle/bin/python litert-lm-builder==0.19.0 ai-edge-litert==2.3.0

# The graph writer, in a LiteRT checkout at dcb657e8.
git clone https://github.com/google-ai-edge/LiteRT.git
git -C LiteRT checkout dcb657e8a537b2dc944e53e14c7eb43bcd9ededa
bash ../nemotron3_nano_30b_a3b_work/overlay.sh LiteRT
(cd LiteRT && bazelisk build -c opt //tensor/examples/nemotronh:nemotronh_writer)
```

## First without the real weights

A random 5-layer checkpoint goes through the same steps in about a minute. It needs three small files of the real one,
because step 3 reads the chat template and the tokenizer from `ckpt/`:

```bash
HF_HUB_DISABLE_XET=1 vpack/bin/hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  config.json tokenizer.json chat_template.jinja \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --local-dir ckpt
vpack/bin/python tiny_ckpt.py ckpt/config.json tiny
```

Then, in the block below, run the three variable lines with `OUT=tiny.litertlm`, leave out step 0, and run steps 1 to 4 with
`nh_pack.py tiny pack` in place of `nh_pack.py ckpt pack`. The LlmMetadata and tokenizer hashes that step 4 prints should match
those in [`../REPRODUCE.md`](../REPRODUCE.md); the other two belong to the small model.

## Steps

```bash
N=../nemotron3_nano_30b_a3b_work
WRITER=LiteRT/bazel-bin/tensor/examples/nemotronh/nemotronh_writer
OUT=nemotron35_lightning_30b_a3b_mixed_int4_ekv4096.litertlm

# 0. The checkpoint at the tested revision (66 GB).
HF_HUB_DISABLE_XET=1 vpack/bin/hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --local-dir ckpt

# 1. Pack, then the scale scan (0 zero, tiny or non-finite scales).
vpack/bin/python nh_pack.py ckpt pack --experts xb4 --block 32 --fc int8 --lm-head int8 --embed int8 \
  --relu2 gelu_in --gelu-s 256
vpack/bin/python $N/scale_scan.py pack

# 2. The graph.
$WRITER --weights_dir=pack --out=nemotronh.tflite --prefill=128,1024 --cache=4096

# 3. The template, the .litertlm, and its check against its sources.
vpack/bin/python make_template.py ckpt/chat_template.jinja template/lightning_guard.jinja
vbundle/bin/python make_litertlm.py --tflite nemotronh.tflite --out $OUT --tokenizer ckpt/tokenizer.json
vbundle/bin/python $N/bundle_section_check.py $OUT --tflite nemotronh.tflite --tokenizer ckpt/tokenizer.json

# 4. The sha256 of every section.
vbundle/bin/python ../qwen3_30b_a3b_work/bundle_sections.py $OUT
```

Compare the section hashes with the table in [`../REPRODUCE.md`](../REPRODUCE.md). The sha256 of the whole file differs at
every build, because the header holds a creation time and a uuid.

### The all-int4 form

After the setup and step 0, run these commands. They overwrite `pack/` and `nemotronh.tflite` of the other form, so finish
that one first.

```bash
N=../nemotron3_nano_30b_a3b_work
WRITER=LiteRT/bazel-bin/tensor/examples/nemotronh/nemotronh_writer
OUT=nemotron35_lightning_30b_a3b_int4_ekv4096.litertlm

vpack/bin/python nh_pack.py ckpt pack --experts xb4 --block 64 --block-down 64 --fc int4 --fc-block 64 \
  --lm-head int4 --embed int4 --relu2 gelu_in --gelu-s 256
vpack/bin/python $N/scale_scan.py pack
$WRITER --weights_dir=pack --out=nemotronh.tflite --prefill=128,1024 --cache=4096
vbundle/bin/python make_litertlm.py --tflite nemotronh.tflite --out $OUT --tokenizer ckpt/tokenizer.json
vbundle/bin/python $N/bundle_section_check.py $OUT --tflite nemotronh.tflite --tokenizer ckpt/tokenizer.json
```

## Another checkpoint of this architecture

- **Step 0:** its repository and revision.
- **Step 1:** nothing to change. `nh_pack.py` stops when the config asks for something the graph does not have: tied
  embeddings, other activations, expert groups, `moe_latent_size`, or limits of its own for dt.
- **Step 3, template:** `make_template.py` takes only the pinned template (`VENDOR_SHA`), and its four edits have to fit. For
  another template, change the script, or write the template yourself and pass it to `make_litertlm.py` with `--jinja`.
- **Step 3, metadata:** in `make_litertlm.py`, set `TOK_SHA` to the sha256 of the new `tokenizer.json` or pass
  `--no-tok-check`. The stop tokens, the marks around a thought and the form of a tool call are written in that script, so
  check them against the new model; `--pbtext` takes a complete metadata file instead.
- **Name:** set `OUT` to your file's name.

## What ran

**The published file** was built on 2026-12-22 (UTC) on x86-64 Linux with the code of these scripts. The scale scan found 0
problems (46 int4, 118 int8 and 283 fp32 tensors).

**The all-int4 form:** the scale scan should find 0 problems (164 int4 and 283 fp32 tensors).

**The commands on this page** ran on 2026-12-22 and 23 (UTC) on x86-64 Linux, for both forms, from a new clone with these files
committed and with an empty home folder, the build of the graph writer included. One thing differed: the random checkpoint
stood in for the real weights. Both scale scans and both checks of the
finished files passed. `make_template.py` wrote the committed template, and the metadata and tokenizer sections have the
same sha256 as in the published file. LiteRT-LM 0.21.0 loaded both small files on the CPU and wrote 24 tokens with each. Steps
1 to 3 on a second machine gave the same sha256 for all four sections of each form.

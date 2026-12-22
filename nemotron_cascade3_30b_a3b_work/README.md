# Nemotron-Labs-Cascade-3-30B-A3B on LiteRT-LM: the Nemotron-3-Nano-30B-A3B steps with Cascade-3's checkpoint, template and tokenizer

[nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (revision
`69f8b672`) has the architecture of Nemotron-3-Nano-30B-A3B. So the file is made by the steps of
[`../nemotron3_nano_30b_a3b_work/`](../nemotron3_nano_30b_a3b_work/) unchanged (the pack, the Tensor API writer and the
check of the finished file), on this checkpoint, with one script of its own that writes the `.litertlm`.

The result is
[litert-community/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B)'s
`nemotron_labs_cascade3_30b_a3b_mixed_int4_ekv4096.litertlm`: experts int4 blockwise (block 32), the token table,
Mamba-2 in / out projections, attention q / k / v / o, shared experts and lm_head int8 per channel, fp32 activations
declared, signatures `prefill_128`, `prefill_1024` and `decode`, a 4,096-token cache.

## Files

| file | what it does |
|---|---|
| `make_litertlm.py` | writes the `.litertlm`: `../nemotron3_nano_30b_a3b_work/nh_bundle.py` with three changes for this checkpoint: the expected sha256 of its `tokenizer.json`, the `thought` channel's markers `<think>` and `</think>` without the Nano's newlines, and the template below as the default. |
| `template/cascade3_guard.jinja` | the checkpoint's own `chat_template.jinja` with its `messages[0]` read guarded for an empty message list and a `format_content` macro, so that a message whose content is a list of text parts is read as text. |

## The runtime it needs

LiteRT-LM 0.19.1 or 0.21.0, the two versions the file was checked on. LiteRT-LM 0.18.0's GPU `moe` op only supports
activation 'gelu'; this file uses 'gelu_tanh', as the Nano file does. Keep the GPU cache off: `cache_dir=":nocache"` in
Python, `--disable_cache=true` in `litert_lm_advanced_main`.

## Steps

Python 3.13 with torch 2.14.1 (CPU build), numpy 2.5.4, safetensors 0.8.0, ai-edge-quantizer 0.10.1 and flatbuffers
25.12.19 for the pack (and `huggingface_hub` for `hf download`); Python 3.12 with litert-lm-builder 0.19.0 and
ai-edge-litert 2.3.0 for step 3; Bazel (bazelisk) for the writer. `N` below is `../nemotron3_nano_30b_a3b_work`.

```bash
N=../nemotron3_nano_30b_a3b_work

# 0. The checkpoint at the tested revision.
HF_HUB_DISABLE_XET=1 hf download nvidia/Nemotron-Labs-Cascade-3-30B-A3B \
  --revision 69f8b672dd1512d2c3025183798d2276ef400c52 --local-dir ckpt

# 1. Pack, then the scale scan (0 zero, tiny or non-finite scales).
python $N/nh_pack.py ckpt pack --experts xb4 --block 32 --fc int8 --lm-head int8 --embed int8 \
  --relu2 gelu_in --gelu-s 256
python $N/scale_scan.py pack

# 2. The writer, in a LiteRT checkout at dcb657e8.
git clone https://github.com/google-ai-edge/LiteRT.git
git -C LiteRT checkout dcb657e8a537b2dc944e53e14c7eb43bcd9ededa
bash $N/overlay.sh LiteRT
(cd LiteRT && bazelisk build -c opt //tensor/examples/nemotronh:nemotronh_writer)
LiteRT/bazel-bin/tensor/examples/nemotronh/nemotronh_writer --weights_dir=pack \
  --out=nemotronh.tflite --prefill=128,1024 --cache=4096

# 3. The .litertlm, and its check against its sources.
python make_litertlm.py --tflite nemotronh.tflite \
  --out nemotron_labs_cascade3_30b_a3b_mixed_int4_ekv4096.litertlm --tokenizer ckpt/tokenizer.json
python $N/bundle_section_check.py nemotron_labs_cascade3_30b_a3b_mixed_int4_ekv4096.litertlm \
  --tflite nemotronh.tflite --tokenizer ckpt/tokenizer.json
```

## Run end to end (2026-12-21)

The steps ran on an x86-64 Linux server (Ubuntu 24.04.5, Xeon E5-2620 v2 without AVX2, 24 CPUs, 188 GiB), from an
empty folder.
Steps 0 to 2 ran with `../nemotron3_nano_30b_a3b_work/` as it is here (its files have the sha256 of the files here).
Step 3 ran afterwards, the same day, from the `nemotronh.tflite` that step 2 wrote, with this directory's
`make_litertlm.py` (sha256 `4ad9dde8…`) and `template/cascade3_guard.jinja` (sha256 `636f56da…`):

| step | result |
|---|---|
| 0 | 31 files, 63,175,434,438 B |
| 1 | the scan: 0 problems (46 blockwise tensors, 118 per-channel int8 tensors, 283 fp32 tensors) |
| 2 | the writer built in 358 s; `nemotronh.tflite` with `prefill_128`, `prefill_1024` and `decode` |
| 3 | 20,625,860,800 B; the check passed (the tokenizer section unpacks to `tokenizer.json`, the TFLiteModel section equals `nemotronh.tflite`) |

The four sections have the sha256 of the published file's sections (`../REPRODUCE.md` lists them). The whole file's
sha256 is another, `12655ec9…`: `cmp -l` lists 41 differing bytes between bytes 453 and
578 (counted from 1), all in the uuid and the creation time that the container header gets at every build.

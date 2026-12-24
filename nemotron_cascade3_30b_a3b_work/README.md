# Nemotron-Labs-Cascade-3-30B-A3B on LiteRT-LM: from the checkpoint to an int4 `.tflite` and the `.litertlm`

This directory converts
[nvidia/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (revision
`69f8b672`) into `nemotron_labs_cascade3_30b_a3b_mixed_int4_ekv4096.litertlm`, the file in
[litert-community/Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/litert-community/Nemotron-Labs-Cascade-3-30B-A3B).
The weights are first quantized to int4 and int8, straight from the checkpoint. Then the
[LiteRT Tensor API](https://github.com/google-ai-edge/LiteRT/tree/main/tensor) writes them into the `.tflite` as they
are. No fp32 `.tflite` is made, and no quantizer runs on the `.tflite`.

The model has the architecture of Nemotron-3-Nano-30B-A3B: 52 layers, of which 23 are Mamba-2, 23 are
mixture-of-experts (128 routed experts, 6 used for each token, and one shared expert) and 6 are attention. So steps 1
and 2 and the check of the finished file use the scripts of
[`../nemotron3_nano_30b_a3b_work/`](../nemotron3_nano_30b_a3b_work/) unchanged. Only the script that writes the
`.litertlm` is this directory's own.

The file has the signatures `prefill_128`, `prefill_1024` and `decode` and a 4,096-token cache, and it declares fp32
activations.

## The flow

The step numbers are those of the commands under [Steps](#steps).

```
NVIDIA's checkpoint (63.2 GB)
  |  step 1, nh_pack.py: quantizes the weights, one tensor at a time
  v
pack/ (20.6 GB): the int4 and int8 values, their scales, the fp32 tensors, and an index of them all
  |  step 2, nemotronh_writer: builds the graph around these tensors with the Tensor API
  v
nemotronh.tflite (20.6 GB)
  |  step 3, make_litertlm.py: adds the tokenizer, the chat template and the runtime's metadata
  v
the .litertlm (20.6 GB)
```

### Step 1: quantize the weights

[`nh_pack.py`](../nemotron3_nano_30b_a3b_work/nh_pack.py) reads the checkpoint one tensor at a time and stores the
tensors like this:

| tensors | stored as | one scale per | option in step 1 |
|---|---|---|---|
| routed experts (`up` and `down`) | int4 | block of 32 values | `--experts xb4 --block 32` |
| Mamba-2 in / out projections, attention q / k / v / o, shared experts | int8 | output channel | `--fc int8` |
| token table | int8 | token | `--embed int8` |
| lm_head | int8 | output channel | `--lm-head int8` |
| router, norms, and the Mamba-2 convolution, A, D and dt bias | fp32 | no scale | none, always fp32 |

The quantization is post-training, min-max and symmetric. The scales come from the weights alone, so there is no
calibration data. The script calls LiteRT Quantizer's own functions on NumPy arrays (package `ai-edge-quantizer` 0.10.1,
since renamed to `litert-quantizer`).

The int4 experts are quantized one matrix at a time, with one row per output (`quant_bw4_rows` in the script):

- Each row is split into blocks of 32 values, and the min and max of each block are taken.
- `uniform_quantize_tensor.tensor_zp_scale_from_min_max(min, max, 4, True, QuantGranularity.BLOCKWISE_32)` gives one
  scale per block, for symmetric 4-bit values.
- Scales below 2^-14 are raised to 2^-14.
- `uniform_quantize_tensor.uniform_quantize(matrix, params, is_blockwise_quant=True)` gives the int4 values. `params`
  holds the scales, zero points of 0 and the block size.
- The 128 `up` matrices of a layer are stacked into one tensor, `[outputs, 128, 1, inputs]`, and so are the 128 `down`
  matrices. This is the layout of the `moe` op, which runs the experts (step 2).
- `transformation_utils.pack_data(4, values)` packs the values two to a byte.

The int8 tensors go through the same two `uniform_quantize_tensor` functions, with 8 bits,
`QuantGranularity.CHANNELWISE` and one min and max per row (`quant_c8_rows`).

`scale_scan.py` then checks that every block scale is at least 2^-14, every int8 scale is above 0 and every fp32 value
is finite.

### Step 2: write the quantized weights into the `.tflite`

[`nemotronh_writer.cc`](../nemotron3_nano_30b_a3b_work/graph/nemotronh_writer.cc) builds the whole graph in C++ with the
Tensor API; nothing is exported from PyTorch. Each quantized weight is a constant tensor. Its buffer is the bytes from
`pack/` as they are, and its `quantization` holds or names the scales. So this step quantizes nothing. The three
signatures share one copy of each quantized weight.

An int8 tensor is `Type::kI8` with a `PerChannelAffineQuantization` that holds its scales, zero points of 0 and
dimension 0. It goes into `FullyConnected`, or into `EmbeddingLookup` for the token table.

An int4 expert tensor is `Type::kI4` with a `BlockwiseQuantization` that holds no scales, only the name of the fp32
tensor that does:

```cpp
// From Weights::Get. e is the tensor's line in pack/index.tsv: for these experts, e.kind is "xb4" and e.block is 32.
auto q = std::make_shared<BlockwiseQuantization>(std::vector<float>{}, std::vector<int64_t>{}, e.block, 0);
q->block_shape = {1, 1, 1, e.block};
q->scales_tensor_name = name + "_scales";
t = T({.name = name,
       .type = e.kind == "xb4" ? Type::kI4 : Type::kI8,
       .shape = e.shape,
       .buffer = buffer,
       .quantization = q});
```

That scales tensor, `[outputs, 128, 1, inputs / 32]`, is an ordinary input of the `moe` op, right after the weight. In
the `.tflite`, the weight's quantization points to the same tensor. This is the form LiteRT Quantizer writes for
MoE experts.

**The one change to the Tensor API** is
[`blockwise_named_scales.diff`](../nemotron3_nano_30b_a3b_work/patches/blockwise_named_scales.diff), which adds the
fields `block_shape` and `scales_tensor_name` to `BlockwiseQuantization`. Without it, the serializer at LiteRT
`dcb657e8` writes an fp16 scales tensor of its own for a blockwise weight. With it and a name set, the serializer writes
none and points the weight to the tensor of that name, here the `moe` op's input. `overlay.sh` applies the patch in step 2.

This change has been in LiteRT's main branch since commit
[`058e8f16`](https://github.com/google-ai-edge/LiteRT/commit/058e8f165e1d1fbf2655f2027358a056c7716136) (2026-12-07). Use
`dcb657e8` for the steps below. Steps 1 to 3 also ran on `058e8f16` without the patch and gave a file with the
published file's four sections (same sha256). To do the same, check out `058e8f16` in step 2 and use
`ln -s "$(cd $N/graph && pwd)" LiteRT/tensor/examples/nemotronh` in place of the `overlay.sh` line, because
`overlay.sh`, which also makes this link, stops on that commit: the patch does not apply.

**The `moe` op and relu².** The routed experts of a layer are one custom op, `moe`, which LiteRT's XNNPACK and GPU
delegates run. It computes `act(x·Wg) ⊙ (x·W1) · W2` with a GELU activation. These experts compute
`relu(x·up)² · down`, and the op has no relu². So the writer passes `up` as both `Wg` and `W1` and `down` as `W2`,
multiplies `x` by 256, and has the op multiply each expert's output by 1/256². With `u = x·up` and the op's `gelu_tanh`,
that is `gelu(256u) · 256u / 256²`, within 2.6e-6 of `relu(u)²`. The options `--relu2 gelu_in --gelu-s 256` in step 1
choose this form. `(256u)²` overflows fp16 when `|u|` is above 1, so the file declares fp32 activations.

The [Nemotron-3-Nano README](../nemotron3_nano_30b_a3b_work/README.md) describes the rest of the graph (router, Mamba-2,
attention, cache states) and how the graph was checked against NVIDIA's code.

### Step 3: put the `.tflite` into the `.litertlm`

`make_litertlm.py` stores `nemotronh.tflite` unchanged and adds the checkpoint's tokenizer, the chat template, the stop
tokens and the list of the graph's cache states for the runtime.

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

Run the commands from this directory in a clone of this repository; `make_litertlm.py` also imports from `../scripts/`.
The checkpoint, `pack/`, the `.tflite` and the `.litertlm` take 125 GB together, and the LiteRT checkout and its build
come on top.

Python 3.13 with torch 2.14.1 (CPU build), numpy 2.5.4, safetensors 0.8.0, ai-edge-quantizer 0.10.1 and flatbuffers
25.12.19 for the pack (and `huggingface_hub` for `hf download`); Python 3.12 with litert-lm-builder 0.19.0 and
ai-edge-litert 2.3.0 for step 3; Bazel (bazelisk) for the writer.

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

# 3. The .litertlm, and its check against its sources (from here on, the Python 3.12 environment).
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

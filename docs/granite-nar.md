# Granite Speech 4.1 2B NAR

This [ASR route](asr-route.md) writes seven LiteRT graphs, the original tokenizer, a CPU runner,
the model card, an Apache 2.0 license, a lock and a conversion report. The host joins a CTC draft
and a single parallel edit pass. Neither the Parakeet nor the Whisper session in LiteRT-LM implements
that operation, so the output is a directory. Use the generated runner with the directory intact.

```sh
uv sync --frozen
model=ibm-granite/granite-speech-4.1-2b-nar
out=out/nar-int8
uv run --frozen python scripts/convert.py "$model" --task asr --out "$out"
uv run --frozen python "$out/granite_nar.py" "$out" my-clip.wav
uv run --frozen python scripts/verify_lock.py "$out/granite-speech-4.1-2b-nar.lock.json"
```

Use mono 16 kHz PCM16 WAV, 20 ms through 30 s per clip. Longer inputs are refused. The runner
does no segmentation or resampling. Use separate output directories for each recipe. The model
ID selects the route automatically. Omitting `--revision` selects
[`2a43cb08122f9ec35ecfa12f67dc7d8a242dae6d`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar/tree/2a43cb08122f9ec35ecfa12f67dc7d8a242dae6d).
Only this revision is accepted. Its card declares Apache 2.0 and links the license. This snapshot has
no separate LICENSE file. The converter includes the identical Apache text from this repository.
It fetches anonymously and checks SHA-256 digests. The converter never downloads or imports IBM Python.

- `--check` verifies the card and both configs without fetching weights.
- `--smoke` scores the first pinned LibriSpeech clip at a maximum WER of 20%. The default check
  scores all 73 at 10% and requires nonempty transcripts. The gate uses the human text.
  `asr_gate.json` also compares each result with the saved IBM CPU transcript.
- `--no-gate` writes the graphs and lock without running inference. Lock verification compares
  every artifact by size and SHA-256.
- `--recipe float32` promotes the BF16 checkpoint. The default `int8` uses symmetric per-output-row
  int8 for dense weights, including pointwise convolutions and the shared lookup/classifier.
  `--recipe int4` uses symmetric blocks of 32 for the 40 editor layers with FP16 scales floored at
  2⁻¹⁴, leaving the encoder, projector and vocabulary on the int8 recipe. Both use float32 graph
  activations and dynamic input quantization in hybrid dense kernels. Norms, biases, depthwise
  filters, positions and queries stay float32.

## Graph and host contract

One utterance per call. The host uses a centered 512-point STFT with reflection, a periodic
400-sample Hann window and a 160-sample hop. It maps squared magnitudes to 80 unnormalized HTK
mel bins. For `F = samples // 320` keep the first `2F` frames, take log10 with a 1e-10 floor,
clamp at the clip maximum minus 8, divide by 4, add 1 and stack pairs. The host uses PyTorch
for this transform and LiteRT for all learned inference.

| Graph and signature | Inputs | Outputs |
| --- | --- | --- |
| encoder | features [E,160], valid [E,1] | layers [E,4096], pooled [E/4,1024], logits [E/4,100352] |
| projector | layers [P,4096], valid [P,1] | projected [P/5,2048] |
| vocabulary / embed | ids [T] int32 | embeddings [T,2048] |
| edit0 through edit3 / edit | hidden [L,2048], cos and sin [L,1,64] | output [L,2048] |
| vocabulary / classify | hidden [T,2048] | logits [T,100352] |

All other ports are float32. The signatures resize on their leading dimension. Round F up to a
multiple of 200 for E and independently to a multiple of 15 for P. Valid is one for the first F
rows and zero elsewhere. Trim the encoder states back to F before padding for the projector.

1. The 16-layer Conformer masks padded keys within each 200-frame block and zeros padded GLU
   outputs before depthwise convolution. The Shaw relative term uses 399 dot products per query
   and a skew by reshape and strided slice. Layer 8 adds self-conditioning from its character
   softmax. Its nonblank probabilities weight groups of four final states with zero weight for
   padding. Keep the first `ceil(F/4)` BPE rows.
2. Greedy CTC takes argmax, merges consecutive identical IDs, then drops blank 100257.
   For N remaining IDs place them at odd indices in `T = max(8, 2*N+1)` blank slots.
   There is no learned length predictor.
3. The projector normalizes layers 4, 8 (after self-conditioning), 12 and 16 separately. After
   projection and GELU it zeros padding, adds window positions and uses three queries per
   15 frames in two cross-attention layers. Keep `A = F // 5` audio embeddings.
4. Concatenate audio and 12 times the slot embeddings. IBM's divide and multiply by 12 on the
   audio cancel. Use contiguous RoPE positions from zero through `L-1`, where `L = A+T`.
   Each edit file contains ten consecutive layers of one bidirectional pass. There is no
   padding, causal mask, KV cache or token loop. Only the last T rows go to the tied
   classifier, with logits divided by 8. Collapse again and decode with special tokens skipped.

## CPU results

2026-12-15, Linux x86-64, Xeon Platinum 8488C, four threads, one clip at a time.
LiteRT Interpreter 2.2.0 with XNNPACK. The [per-clip edit counts](../reports/granite-nar.csv)
use the word normalization and Levenshtein distance in `asr/smoke.py`. The 73 pinned
LibriSpeech dev-clean clips total 481.035 s. Both reference sets contain 1,150 normalized
words. This small sample does not establish an accuracy advantage for quantization.

| Recipe | Graph bytes | Edits vs IBM | Edits vs clip text | WER vs clip text | CPU RTF |
| --- | ---: | ---: | ---: | ---: | ---: |
| IBM eager float32 | — | — | 28 | 2.43% | 0.258 |
| float32 | 9,013,544,256 | 0 | 28 | 2.43% | 0.673 |
| int8 | 2,275,340,992 | 6 | 26 | 2.26% | 0.214 |
| mixed int4 | 1,644,102,592 | 8 | 27 | 2.35% | 0.439 |

RTF divides summed wall time for features through decoding by summed audio duration. It includes
the first invocation and excludes interpreter construction, WAV loading and saving or comparing
tensors. These runs shared the host with other work. Page faults and system load varied greatly.
The first mixed int4 call alone took 58.9 s. Excluding the first utterance the LiteRT ratios were
0.657, 0.208 and 0.321 respectively. Graph bytes exclude the common 7,153,802-byte tokenizer.

Maximum absolute differences from IBM over valid rows, with the full last projector window included.
All 73 float32 drafts and final token sequences matched. Both quantized recipes changed seven
drafts. Editor and final logits below compare only the 66 unchanged drafts for those recipes.
Transcript scoring includes all 73.

| Tensor | float32 | int8 | mixed int4 |
| --- | ---: | ---: | ---: |
| Host features | 0 | 0 | 0 |
| Layer 4 | 6.99e-6 | 0.475 | 0.475 |
| Layer 8 | 4.76e-5 | 1.73 | 1.73 |
| Layer 12 | 9.04e-5 | 1.11 | 1.11 |
| Layer 16 | 0.00255 | 18.43 | 18.43 |
| Posterior pool | 0.00238 | 11.94 | 11.94 |
| BPE logits | 0.00140 | 13.50 | 13.50 |
| Projector | 0.000497 | 3.25 | 3.25 |
| Final editor norm | 0.0411 | 212.30 | 642.47 |
| Edit logits | 0.000738 | 2.85 | 12.87 |

## Reproduce the IBM comparison from a clone

The optional oracle executes only the hash-checked source of this revision in a temporary package.
Use a separate Python 3.12 environment. IBM recommends FlashAttention 2 for packed sequences.
The CPU comparison uses IBM's own eager attention, batch one and no packing. It calls
`transcribe` once per example and saves raw tensors plus both transcripts. The main conversion
uses the recorded transcripts in `asr/granite_nar_reference.json` and needs no reference environment.

```sh
uv venv --python 3.12 out/nar-ref-env
py=out/nar-ref-env/bin/python
uv pip install --python "$py" torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$py" transformers==5.14.1 pyarrow==26.0.1 soundfile==0.14.0
parquet=$(uv run --frozen python -c 'from scripts.asr_route import clip_file; print(clip_file())')
"$py" asr/reference_granite_nar.py "$parquet" out/nar-ref
uv run --frozen --project asr python asr/check_granite_nar.py out/nar-clips --prepare "$parquet"
uv run --frozen python asr/check_granite_nar.py out/nar-clips --model "$out" --tensors out/nar-ref
```

The fixture is [LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via
[hf-internal-testing/librispeech_asr_dummy](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a).

## Linux WebGPU diagnostic

The Linux host exposed only a simple framebuffer. LiteRT 2.2.0 chose Mesa llvmpipe (LLVM 20.1.2,
Vulkan, CPU/software). The float32 probe below matched IBM's draft and final IDs on
`1272-128104-0000`. Maximum differences were 0.0004585 in draft logits, 0.0000287 in projected
audio and 0.0000611 in final logits. This is a compatibility check for one clip. There is no
hardware GPU timing or general GPU recipe.

```sh
LP_NUM_THREADS=2 uv run --frozen python asr/probe_granite_nar_webgpu.py \
    /path/to/model.safetensors out/nar-ref/1272-128104-0000.npz out/nar-gpu --software
```

The diagnostic uses the saved input features, specializes shapes per clip and requests only
WebGPU with FP32 enabled. Check stderr for validation errors and shape mismatches even if
`is_fully_accelerated()` returns true. The initial graphs reported full delegation despite errors.

- The 411,041,792-byte BPE projection and 822,083,584-byte vocabulary table exceeded the
  134,217,728-byte storage binding limit. Split each classifier into consecutive groups of
  at most 8,192 output rows, split the bias identically and concatenate the logits in order.
  Read the selected embedding rows on the host.
- The constant-right-hand Shaw batch matmul gave 16 width mismatches (399 versus 128).
  Express the same dot products as a bias-free fully connected layer.
- The editor ran with incorrect logits when broadcasting the KV head groups, even with
  clean logs. Explicitly concatenate four copies on the group axis and reshape to rank three
  for both batch matmuls. This reduced the maximum first-shard error against LiteRT CPU
  from 8,760 to 0.0147.
- The original mixed int4 editor aborted in WebGPU initialization. The diagnostic uses only
  float32. No MediaPipe, physical GPU or Android result is inferred from this probe.

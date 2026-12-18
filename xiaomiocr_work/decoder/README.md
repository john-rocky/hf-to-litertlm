# Rebuilding the Xiaomi-OCR-0 int8 GPU file

This recipe needs Linux x86-64 (glibc 2.28 or newer), CPython 3.12, uv, Bash,
curl, sha256sum, cmp and a network connection. Run it from the repository root
with a directory that does not exist yet, in one that does:

```sh
bash xiaomiocr_work/decoder/rebuild.sh OUTDIR
```

The result is `OUTDIR/Xiaomi-OCR-0_int8_gpu_composite_litert-lm-0.20.1.litertlm`.
The script creates separate environments for the exporter and LiteRT-LM 0.20.1.
Allow 24 GiB of RAM and 40 GiB of free disk space.

## Build inputs

* [xiaomi-research/Xiaomi-OCR-0](https://huggingface.co/xiaomi-research/Xiaomi-OCR-0/tree/bbd8cf8d21f256b3644b44cb860f3a7cecb93c30)
  supplies the source weights, config and tokenizer. The text checkpoint keeps
  `model.language_model.*` with a tied output head and drops `model.visual.*`
  and `mtp.*`. `records/text.json` summarizes the conversion.
* [Xiaomi-OCR-0_int8.litertlm](https://huggingface.co/litert-community/Xiaomi-OCR-0/blob/600eb75246eea99c23a4ff5e418a919b8f20332b/Xiaomi-OCR-0_int8.litertlm)
  supplies the tokenizer section, LlmMetadata, vision and embedding sections
  and the order of the decoder weights.
* [LiteRT's externalizer](../../tools/externalize/fetch_tools.sh) at
  `8761012bb42439f0ac1df55f144d6ace47c2b35c` moves the int8 weights.
  The threshold of 24,576 elements keeps the floating-point weights inline.

The decoder uses 4,096 cache positions and prefills of 1,024, 256, 64, 16,
4 and 1 tokens. The Qwen3.5 exporter in litert-torch 0.11.1 reads the short
convolution switch through `extra_kwargs`. Each linear attention layer keeps
`in_proj_a` and `in_proj_b` in float32. When stable softplus produces two
projections with identical operands and one has a fused ReLU, `quantize.py`
shares the projection and applies the ReLU separately.

`weights.py` compares the sets of fully connected weights and per-channel
scales, including multiplicities, of each signature with the original file's,
before and after moving
the weights. `layout.py` checks the bytes of all 151 external ranges before
redirecting offsets to reuse the original weight section. `pack.py` rebuilds
the bindings for 48 state buffers and verifies the eight unchanged sections.
It writes the UUID and creation time of the
[release header](https://huggingface.co/litert-community/Xiaomi-OCR-0/blob/fe314d4a11bdd15d458cb6776aca1393bfcaee54/Xiaomi-OCR-0_int8_gpu_composite_litert-lm-0.20.1.litertlm)
only when the decoder graph has the published graph's SHA-256; the two files
can be equal byte for byte only with those two values, which are constants in
`pack.py`.

## Checks

The `records/` folder is in `OUTDIR`. After packing, the script downloads the
release for comparison. See
`records/manifest.json` for the rebuilt SHA-256, `records/sections.json`
for the section tables of the original, released and rebuilt files, and `records/decoder-diff.json` for the
byte comparison of the two GPU decoder graphs. The final `cmp` also checks
the header, padding and every other section.

[make_set.py](../make_set.py) prepares 18 cases at 768 pixels wide by 1,344
high. Eleven use [generated pictures](../../minicpmocr_work/make_fixtures.py),
with Noto Sans CJK SC for Chinese on Linux. Five use the source checkpoint's
examples, including two prompts for the receipt. The last two use
[documentation-images](https://huggingface.co/datasets/huggingface/documentation-images/tree/8d04c5b37984c76e594293aab2d610490dae8ec4/transformers/model_doc)
(CC BY-NC-SA 4.0). `make_set.py` checks both photo hashes.

Each request runs in a fresh [rt_xocr.py](../rt_xocr.py) CPU process with
four decoder threads, top-k 1 and no cache directory. `records/ocr/answers.jsonl`
holds the complete replies. [score_xocr.py](../score_xocr.py) uses
[lev_fast.py](../lev_fast.py) for character error rates and reports table,
formula and field scores where applicable. Scores use the generated truth
or the author's examples. The two documentation photos have no reference.

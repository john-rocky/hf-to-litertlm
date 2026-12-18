# LFM3-Omni-2B: the decoder with GPU composites

Rebuilds the text decoder of `LFM3-Omni-2B_int8.litertlm` ([litert-community/LFM3-Omni-2B-LiteRT](https://huggingface.co/litert-community/LFM3-Omni-2B-LiteRT))
with GPU composites and the same int8 weights, and packs it with that file's other sections. The result is the page's
`LFM3-Omni-2B_int8_gpu.litertlm`. Below, "the published file" is `LFM3-Omni-2B_int8.litertlm`; the scripts call it `PUB`
and the rebuilt file `C`.

## Run

This needs x86-64 Linux with AVX2, 35 GB of free memory, 70 GB of free disk, Python 3.12 with `venv`, `curl`, `flock`,
`free` and GNU `/usr/bin/time`. Run the commands from an empty directory outside this repository:

```bash
bash /path/to/hf-to-litertlm/lfm3omni_work/speed/setup.sh   # environments, source model, published file, test prompts
bash launch.sh prepare
bash launch.sh export
bash launch.sh quant
bash launch.sh pack
bash launch.sh cpu       # optional: the test prompts on the CPU, published file and new file
cp out/LFM3-Omni-2B_int8_C.litertlm LFM3-Omni-2B_int8_gpu.litertlm
```

`setup.sh` has the pinned revisions and package versions. Each stage writes a log under `logs/` and the SHA-256 of its
outputs under `done/`; a stage that is done is only checked. A step is stopped when its resident memory plus swap reaches 29 GB.

## Stages

- `prepare` rescales the weights with `../smooth_weights.py`, takes the language model out of the checkpoint, and
  checks its float32 logits for a 32-token prompt against the source implementation loaded with the same rescaled weights
  (largest difference allowed: 0.001).
- `export` runs litert-torch's built-in `lfm3` exporter in float32 with GPU composites, a 4,096-token cache and a
  separate embedder.
- `quant` applies `dynamic_wi8_afp32` to every projection, then compares the precision of each weight with the
  published file. The exporter fuses the query / key / value and the gate / up projections; the audit compares them by logical weight.
- `pack` replaces the decoder graph, its weights and the executor metadata, and checks that every other section
  equals the published file's.
- `cpu` asks both files the 15 text-output prompts of the model page with a new engine per prompt, and runs one
  benchmark of each.

`records/*-graph.json` lists the signatures, operators and quantization of each file. `records/C.json` has the
SHA-256 of the built file and of each of its sections. The file should equal the page's, SHA-256
`ae42ea189a16962329a0d1573421f4f66fcd11d0ad71af8c8b111e752dacfa26`.

To compare the stored weights with the published file's, run `build/.venv/bin/python repo/lfm3omni_work/speed/values.py`
after `pack`. Read its output: each signature should report 154 of 154 for the int8 bytes and for the scale bytes, and
210 of 210 for the float32 vectors.

# Dexter-1-0.8B (Steelman Labs) → LiteRT: three .tflite graphs for a computer-use model

Published: [mlboydaisuke/Dexter-1-0.8B-LiteRT](https://huggingface.co/mlboydaisuke/Dexter-1-0.8B-LiteRT/tree/04bca04c2b948153e6475ff8067accd8d26ba7ad). This folder rebuilds its `backbone.tflite`, `vision_frame.tflite`, `vision_fovea.tflite` and `tables.safetensors` from the author's code and weights, on Linux x86-64:

```bash
bash dexter_work/convert.sh WORK
```

Run it from the root of a clone of this repository: the command names `dexter_work/convert.sh` from there, and `promote_rank4.py` loads `tools/gpu_graph/tfl_rank4.py` from the same clone. It needs network access, `bash`, `uv` (it provides Python 3.12), `git`, `curl`, `tar` and `sha256sum`, and disk for `WORK` (13 GiB at the end of the run below, with the answer check). `WORK` must be a new folder in an existing one. The author's code, the weights and litert-torch are fixed to revisions, and the author's files are checked against `SOURCES.sha256`; Torch, TorchVision and the packages in `requirements.txt` are fixed to versions. The last step checks the four files against the published SHA-256 in `SHA256SUMS`.

Run on 2026-12-17 on Linux x86-64 with AVX2 (an x86 CPU feature): all four files matched `SHA256SUMS`. Peak memory of the whole run, with the answer check below, was about 9 GiB. In one run on a CPU without AVX2, two files failed the checksum check (`vision_frame.tflite` and `tables.safetensors`) and the script stopped with exit status 1.

## Check the answers

`check_cpu.py` runs the published `run_dexter.py` on the rebuilt files and compares its predictions with the author's PyTorch answers that the conversion saved for its 12 synthetic test screenshots. A screenshot passes when the point is at most 2 px from the reference, every action and status logit is within 0.01, and both labels are the same. After the conversion, run this in `bash` from the root of this repository, with the variable `WORK` set to the folder you gave `convert.sh` (for example `WORK=../dexter-work`):

```bash
REPO=$PWD && cd "${WORK:?}" && mkdir pkg &&
R=https://huggingface.co/mlboydaisuke/Dexter-1-0.8B-LiteRT/resolve/04bca04c2b948153e6475ff8067accd8d26ba7ad &&
curl -fsSL -o pkg/run_dexter.py $R/run_dexter.py &&
curl -fsSL -o pkg/requirements.txt $R/requirements.txt &&
ln -s "$PWD"/{backbone,vision_frame,vision_fovea}.tflite "$PWD"/tables.safetensors "$PWD"/weights/processor pkg/ &&
uv venv -q --python 3.12 check-env &&
VIRTUAL_ENV=$PWD/check-env uv pip install -q -r pkg/requirements.txt &&
check-env/bin/python "$REPO"/dexter_work/check_cpu.py pkg
```

In the run of 2026-12-17, all 12 passed: the point was at most 0.013 px from the reference, every logit within 0.0014, and the labels were the same.

## What the model is

[`SteelmanLabs/Dexter-1-0.8B`](https://huggingface.co/SteelmanLabs/Dexter-1-0.8B) (revision `145b45ae6225c1623f0da38c93705b7cb0a6a4c6`, Apache-2.0) reads a short instruction, the newest screen frame and an earlier one, a zoomed crop around the cursor and the recent mouse states, and predicts the next mouse step: a point, an action and a task status. The test screenshots here use one image for both frames. It is fine-tuned from [Hcompany/Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B), which is built on Qwen3.5-0.8B. Dexter does not generate text: heads read the language model's output. The backbone graph takes a fixed input of 1,139 positions. The graphs are therefore plain `.tflite` files, not a `.litertlm` file.

## Steps of `convert.sh`

| Script | What it does |
|---|---|
| `make_screens.py` | Draws the 12 synthetic test screenshots, each with an instruction and a cursor history |
| `reference.py` | Runs the author's policy in PyTorch on these inputs, and saves its answers and the tables the graphs need |
| `export_graphs.py` | Writes the three graphs from the weights with the TFLite schema. The weight matrices of the fully connected layers are stored in fp16. The composite operators come from litert-torch's builders at a fixed commit (`upstream_builders.py`) |
| `expose_states.py` | Gives the backbone graph 36 pairs of state inputs and outputs, one pair per short-convolution and gated-delta layer state |
| `promote_rank4.py` | Gives selected operators four-dimensional operands (see "The trap" below) |
| `make_tables.py` | Writes `tables.safetensors` |

## The trap: a graph that runs entirely on the GPU and is wrong

Without the rewrite below, the graphs ran entirely on the GPU of a Pixel 11 Pro and returned wrong predictions. On the CPU the same graphs agreed with the author's PyTorch (the rewrite leaves the CPU output unchanged). LiteRT's GPU code works on four-dimensional tensors, and operators whose operands have fewer or mixed dimensions can give wrong results there without an error ([LiteRT #10445](https://github.com/google-ai-edge/LiteRT/issues/10445) is a similar case). `promote_rank4.py` rewrites three patterns (rank = number of dimensions):

- an elementwise operator whose operands differ in rank, or with two rank-2 operands of which exactly one is a constant
- a `BATCH_MATMUL` of two rank-3 runtime tensors
- a `SOFTMAX` of a rank-3 tensor

It only adds dimensions of size 1; no weight or constant value changes. Compare GPU predictions with the CPU's on the same input before you trust them.

## License

The model and the author's code are Apache-2.0, and so are the scripts in this folder.

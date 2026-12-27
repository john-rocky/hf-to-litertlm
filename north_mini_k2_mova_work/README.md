# North Mini Code 1.0 and K2 Horizon MoVA 36B-A4B on LiteRT-LM: two mixture-of-experts models written straight into a `.litertlm`

One script, `build.py`, reads the author's checkpoint shard by shard, quantizes the weights, writes them to their final place
in the `.litertlm`, and writes the graph around them. There is no PyTorch export and no second copy of the weights.

| | North Mini Code 1.0 (`nm`) | K2 Horizon MoVA 36B-A4B (`k2`) |
|---|---|---|
| source | [CohereLabs/North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) at `d11e61a8`, Apache 2.0 | [IFM/K2-Horizon-MoVA-36B-A4B](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B) at `920c221b`, Apache 2.0 |
| result | [litert-community/North-Mini-Code-1.0](https://huggingface.co/litert-community/North-Mini-Code-1.0) | [litert-community/K2-Horizon-MoVA-36B-A4B](https://huggingface.co/litert-community/K2-Horizon-MoVA-36B-A4B) |
| file | `North-Mini-Code-1.0_mixed_int4_ekv4096.litertlm`, 17.5 GB | `K2-Horizon-MoVA-36B-A4B_mixed_int4_ekv4096.litertlm`, 22.0 GB |

| form | experts, attention, dense and shared layers | token table and output head | routers, norms |
|---|---|---|---|
| `mixed_int4` | int4, one 16-bit scale per 32 weights | int8, one scale per row | fp32 |
| `int4` | the same | int4, one 16-bit scale per 32 weights | fp32 |

The published files have the form `mixed_int4`. The same script also makes the all-int4 form (17.3 and 21.5 GB).

An int4 block takes, of eleven clip ratios, the scale with the smallest squared error, and then three rounds of a
least-squares fit. An int8 row takes its scale from its largest absolute value. No calibration data is used and nothing is
trained. The signatures read 1,024 or 128 tokens and write 1; the cache holds 4,096 tokens.

## How the graph is written

- **Operations.** Rotary positions, the attention cache and the norms are the `odml.*` composites that LiteRT-LM's GPU backend
  knows. Each layer's experts are one `moe` custom op with SiLU. `graph.py` holds the decoder, `tfl.py` the flatbuffer writer.
- **North Mini Code.** Attention and experts run side by side from one norm. Only the sliding-window layers and layer 0 have
  rotary positions. The window is 4,096 tokens, as long as the cache, so it cuts nothing off. The author's code rotates
  neighbouring pairs of a head's values and `odml.rope` rotates the two halves, so the query and key rows are reordered to
  match. This changes no result. The output head is the token table.
- **K2 Horizon MoVA.** From layer 3 on, 64 "value experts", 4 per token, take the place of the value projection. They are a
  second `moe` op. Its input gets 32 more channels, and the first of them is the constant 1. "up" reads that constant and
  "down" is the identity, so the op returns the weighted sum of `silu(W x)`, which is what the author's code computes.
- **Decode.** `build.py` writes the plain graph. [`moe_form.py`](../tools/gpu_graph/moe_form.py) then changes `decode` in the
  finished file, so that the GPU runs fewer operations for each new token. The weights, the prompt graphs, the tokenizer and
  the metadata stay as they are.

## What the metadata says

- **Sampling.** Both authors recommend temperature 1.0 and top-p 0.95, and the files name these values. The authors name no top-k;
  the files take 64 for North Mini Code and 50 for K2.
- **K2's thinking efforts.** High and medium have a channel each. At low, the thought and its closing mark come in the text: a
  channel ends at one fixed mark, and in a test, one of 16 replies at low closed its thought with the mark of another effort. In
  a past answer, the chat template puts that thought back between its marks.

## Files

| file | what it does |
|---|---|
| `build.py` | the one pass: fetch a shard, check its sha256, quantize, write, delete the shard; then the graph and the container. A stopped run goes on at the first layer that is not done. |
| `common.py`, `plan.py` | the pinned checkpoints and the quantizers; the place of every tensor in the file. |
| `graph.py`, `tfl.py` | the decoder graph; a small TFLite writer. |
| `metadata.py` | the `.litertlm` container and what LiteRT-LM must know: stop tokens, sampling values, thinking channels, how a tool call is read. |
| `nm_template.py`, `k2_template.py` | make the chat template from the author's. Each lists what it changes, and stops if a passage it changes is not in the author's file exactly as expected. |
| `authors.py`, `texts.py` | the author's layer code on eight short texts, with the source weights and with the weights read back from the file. |
| `check_sections.py`, `check_logits.py` | every section's sha256 in the header against its bytes; the finished graph on the CPU against the author's code. |
| `tiny.py` | writes a small random checkpoint with the model's own config names, to try the steps without the real weights. |
| `mkl_warm.py` | small calls that keep PyTorch from stopping on a CPU without AVX2. |

## The runtime it needs

LiteRT-LM 0.21.0; the files say so (`min_runtime_version`). On a Linux CPU, 0.19.0 and 0.20.1 refused small test files of both
models: North Mini Code's for `{% break %}` in the author's chat template, K2's for SiLU in the `moe` op (0.19.0) and for the
experts' 16-bit scales (0.20.1).

## What you need

- Linux x86-64 with `git`, `curl` and `uv` (it brings Python 3.12).
- Disk for the finished file (17.5 GB for North Mini Code, 22.0 GB for K2) and for the shards on their way through, which are
  deleted after use. The two environments take 1.3 GB.
- Memory: for North Mini Code, `build.py --threads 4` took up to 13.5 GiB and `check_logits.py` up to 27.8 GiB. For K2 the two
  were not measured one by one; in the runs that made and checked both of its forms, the largest single process took 46.9 GiB.
  `check_logits.py` also copies the graph with its weights to `/dev/shm` (`--shm DIR` names another folder), so it needs the
  size of the file there.
- Time of `build.py` for `mixed_int4`, with the download: 1 h 13 min for North Mini Code, and 42 min for K2 on a memory disk. Both
  ran on servers with a Xeon E5-2620 v3. Take the times as a rough guide.

**For K2, `build.py` runs Python code from the model's repository** (`modeling_k2_horizon.py` at the pinned revision), to
compare the file with the author's model. North Mini Code uses the code in transformers 5.13.0.

## Setup

```bash
git clone https://github.com/john-rocky/hf-to-litertlm.git
cd hf-to-litertlm/north_mini_k2_mova_work     # everything below runs in this folder

# The builder's Python, and one with a newer ai-edge-litert for check_logits.py.
uv venv -p 3.12 venv
uv pip install --python venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
uv venv -p 3.12 venv_check
uv pip install --python venv_check/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu -r requirements_check.txt
```

## Steps

```bash
# North Mini Code 1.0. For K2: M=k2 NAME=K2-Horizon-MoVA-36B-A4B GRAPH=order,pick,dummies
M=nm NAME=North-Mini-Code-1.0 GRAPH=qkv,order
FORM=mixed_int4                           # or: FORM=int4
F=${NAME}_${FORM}_ekv4096.litertlm

# 1. The small files of the checkpoint, and the chat template.
venv/bin/python common.py $M ckpt_$M
mkdir -p template
venv/bin/python ${M}_template.py ckpt_$M/chat_template.jinja template/$M.jinja

# 2. The file. The comparison of its weights with the source is in $F.json.
venv/bin/python build.py $M $FORM --out $F --ckpt ckpt_$M --threads 8

# 3. Fewer GPU operations in the decode graph, same weights.
venv/bin/python ../tools/gpu_graph/moe_form.py $F --steps $GRAPH

# 4. The two checks. The first one prints the sha256 of every section and of the file.
venv/bin/python check_sections.py $F
venv_check/bin/python check_logits.py $F --threads 8
```

Compare the section hashes with the table in [`../REPRODUCE.md`](../REPRODUCE.md). The sha256 of the whole file differs at
every build, because the header holds a creation time and a uuid.

The CPU rounds the input of every int4 and int8 projection to 8 bits, so `check_logits.py` finds differences in `mixed_int4` and
`int4`. The form `float_fc` keeps those projections in fp32 and tests the graph alone.

`check_logits.py` also reads the same 128 tokens with both prompt graphs and prints how far the two caches are apart
(`prefill_1024_vs_128_cache_rel_gap`: the largest difference, as a share of the largest value in that part of the cache). The
small random models below give 0.0; the whole North Mini Code file gave 0.23. In another test of that file on the CPU, which
`check_logits.py` does not do, the two caches were almost equal in the first layers and differed in the later ones. After a text
of 1,024 tokens, read once in one piece and once in eight, the gap was 0.77, and the likeliest token was the same at each of the
next 16 positions.

### The int4 form from the mixed file

`FORM=int4` makes the all-int4 file in a pass of its own. When the mixed file and its `.work` folder are there, the command below is
enough. It copies the layers, which are the same in both forms, and quantizes only the token table (and K2's output head) anew:

```bash
MIXED=${NAME}_mixed_int4_ekv4096.litertlm
F=${NAME}_int4_ekv4096.litertlm
venv/bin/python build.py $M int4 --out $F --ckpt ckpt_$M --threads 8 --int4-from $MIXED
```

Then run steps 3 and 4 again. On the small random models below, both ways gave the same sections.

### The file for the GPU of a Mac

The page of North Mini Code has a second file, `North-Mini-Code-1.0_mixed_int4_ekv4096_mac_gpu.litertlm`. It is the finished
mixed file after one more step of `moe_form.py`, `products`: in `decode`, the attention of the new token becomes two matrix
products with the softmax between them. The weights, the prompt graphs, the tokenizer and the metadata stay the same. The script
changes a file in place, so the first command makes a copy (17.5 GB):

```bash
MIXED=${NAME}_mixed_int4_ekv4096.litertlm
MAC=${NAME}_mixed_int4_ekv4096_mac_gpu.litertlm
cp $MIXED $MAC
venv/bin/python ../tools/gpu_graph/moe_form.py $MAC --steps products
cp -r $MIXED.work $MAC.work     # only for check_logits.py, which reads this folder
```

From the published mixed file, this gives the published Mac file byte for byte. The step was not tried on K2.

### First without the real weights

A small random checkpoint goes through the same steps in a few minutes. Set `F=tiny_${M}.litertlm`, run step 1, and make the
checkpoint:

```bash
venv/bin/python tiny.py $M tiny_$M --ckpt ckpt_$M
```

In step 2, write `--local tiny_$M` in place of `--ckpt ckpt_$M`; steps 3 and 4 stay as they are. The metadata and tokenizer hashes should
match those in [`../REPRODUCE.md`](../REPRODUCE.md); the model section belongs to the small model.

## Another checkpoint of one of these architectures

- `common.py`: its repository and revision. The sha256 of every shard comes from the Hub's own file list.
- `nm_template.py`, `k2_template.py`: each stops when a passage it changes is not in the new template exactly as expected.
- `metadata.py`: the stop tokens, the sampling values, the marks around a thought and the form of a tool call are written there.
  Check them against the new model.
- `F`: your file's name.

## What ran

- **North Mini Code with its real weights** (Linux, 2026-12-24): the commands above for `mixed_int4`, from a new clone, with
  `--threads 4` and with step 3 keeping the plain graph as well. All three sections came out with the sha256 of the published
  file. In `check_logits.py`, the graph chose the same next token as the author's code at 227 of 256 positions when that code had
  the source weights (the model page names 229, from an earlier run), and at 253 when it had the file's own weights and the CPU's
  rounding.
- **Both models with a small random checkpoint** (Linux, 2026-12-24): `mixed_int4`, `int4`, `float_fc`, and `int4` from the mixed
  file. The metadata and the tokenizer came out as in the published files, and `float_fc` chose the same next token as the
  author's code with the file's own weights at all 256 positions. `tiny.py` itself ran on 2026-12-23.
- **The step `products`** (Linux, 2026-12-26): on the published `North-Mini-Code-1.0_mixed_int4_ekv4096.litertlm`, it wrote the
  published Mac file byte for byte, in 8 minutes. It also ran on the small random checkpoint, and `check_logits.py` gave the
  same numbers for the file before and after it.
- **On a GPU** (Apple M5 Max, LiteRT-LM 0.21.0, 2026-12-24): each of the two files named at the top gave back a 24-digit number from the
  beginning of the prompt in 12 of 12 prompts of up to about 3,900 tokens, and a 48-digit number from near the end in 12 of 12
  of up to about 3,600 tokens. Answers and speeds are on the model pages.
- **Not run from this page:** K2 with its real weights, and the `int4` form of either model with real weights.

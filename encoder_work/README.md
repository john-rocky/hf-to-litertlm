# Text encoders and sentence selectors

For paired image and text retrieval with Mistral Multimodal Embed 1B, see [the multimodal route](../docs/mmembed.md).

`scripts/convert_encoder.py` converts a Hugging Face text encoder or a LEAN sentence selector to LiteRT files: an fp32 form and, if fp32 passes, an attempted int8 form. A form passes only if it is built and its outputs match the source model's reference implementation on CPU. `verdict.json` records each form's verdict.

Run it from the repository root, in a Python environment with the packages below:

```sh
python3 scripts/convert_encoder.py minishlab/blink-8M --out out/blink
```

It was checked on Linux x86-64 (CPU only) with minishlab/blink-8M, BAAI/bge-small-en-v1.5, sentence-transformers/all-MiniLM-L6-v2 and nlpai-lab/LEAN-base. Those runs used Python 3.12.3, numpy 2.5.4, torch 2.13.0, transformers 5.14.1, tokenizers 0.22.2, huggingface-hub 1.33.0, litert-torch 0.9.4, ai-edge-litert 2.2.0, ai-edge-quantizer 0.9.0, and litert-lm, litert-lm-api and litert-lm-builder 0.18.0. Static models also need model2vec (0.12.1 in those runs) and dense models sentence-transformers (6.3.0). Encoders also need Bash and a litert-lm-builder version from 0.17.0 up to but not including 0.19.2 (the packing step refuses others), and selectors need Git.

The first argument is a Hub ID or a local model directory. `--out` must be a new or empty directory.

| Kind | Accepted when (key condition) |
| --- | --- |
| dense | `modules.json` is `Transformer`, `Pooling` (CLS, mean or last token) and an optional `Normalize` |
| wemm | The custom Python, configuration, tokenizer and single-module stack match the reviewed tencent/WeMM-Embedding-Omni-0.9B snapshot by SHA-256 |
| static | `config.json` has `model_type` `model2vec` |
| splade | `modeling_splade.py` and `custom_st.py` match, by SHA-256, the reviewed revisions of Linkup-Platform/linkup-sparseup-embed-v1 or Linkup-Platform/linkup-sparseup-embed-v2 |
| select | `classifier.pt` and `pooling_head.pt` match, by SHA-256, the reviewed revisions of nlpai-lab/LEAN-base or nlpai-lab/LEAN-large |

The script checks more than the key condition, so a model can meet it and still be refused.

## Reading the result

Read `verdict.json` after the process exits. Until the script writes the final verdict, the file is missing, empty or says `INCOMPLETE`, and a killed process leaves it that way.

- Exit code 0 means the final `verdict` starts with `PASS`.
- If fp32 passes and the script catches an int8 failure, `verdict` is fp32's, the exit code is 0, and `rejected_forms` lists `int8`.
- Any other failure that the script catches sets `verdict` to `FAIL` and the exit code to 1.
- After a caught failure, `error` holds its message.
- A nonzero exit code, `INCOMPLETE`, or a missing or empty `verdict.json` means the run failed.

Use a form only if `forms.<form>.verdict` starts with `PASS`. Its files are listed, with sizes and SHA-256, in `forms.<form>.files`. Load `<form>.litertlm` with LiteRT-LM's `EmbeddingEngine`, or `plain-<form>.tflite` with LiteRT. Selectors have only `plain-<form>.tflite`. The steps below also read `encoder.json` and the top-level `host_split` of `verdict.json`.

With `--phone-refs`, the converter skips texts that exceed the largest exported length, including the role prompt in the token count. The other limits still apply. Dense, static and sparse encoders replace line breaks with spaces for the checks. WeMM checks multiline inputs as supplied and omits them from the phone files. Once fp32 passes, the script writes `phone-texts.txt` (one eligible checked text per line, role prompt included, in check order) and `phone-reference.npy` (the source model's float32 vector for each line, before folding for sparse models). These files apply to every passing form. `phone-texts.skipped.json` lists the count, 1-based input numbers (`item`) and reasons for the skipped texts. `phone_refs` in `verdict.json` gives the two files' sizes and SHA-256, or says that a selector ignored the option.

## Embedding inputs

Format each text as the role prompt followed by the text. The role prompt is `prompts[role]` in `encoder.json`, else `prompts[default_prompt_name]`. If neither exists, the prompt is empty, unless the model has a non-empty prompt for another role; then the run fails. The table under Sparse models gives the exact form for the two Linkup models. The bundle tokenizes the formatted text itself, as in the example below.

`plain-<form>.tflite` has a signature `embed_<S>` for each S in `lengths` of `encoder.json`. It takes int32 `input_ids` and `attention_mask` of shape `[1,S]`: the IDs from position 0 and zeros after them, with the mask 1 on the IDs and 0 after. Make the IDs from the formatted text with the model's tokenizer, with special tokens (none for static models) and without truncation or padding. Use the smallest S that holds them. Their count must be at most `max_length` in `encoder.json` (`query_max_length` for sparse queries) and at most the largest S. For example, blink-8M declares 8,192 tokens but exports S up to 512.

### WeMM text embeddings

Run from the repository root with uv and the frozen converter environment.

```sh
OMP_NUM_THREADS=4 uv run --frozen --with sentence-transformers==6.3.0 python scripts/convert_encoder.py \
  tencent/WeMM-Embedding-Omni-0.9B --revision aa20360939990e711569a70294d68fe2ddef4094 \
  --out out/wemm --phone-refs
```

See [the pinned source trace](NOTES.md) for the author’s tokenization and pooling contract. The converter runs the author's CPU float32 reference in a separate uv process with Transformers 5.11.0, as required by the processor. Its static writer reads the text weights from safetensors. It writes the same plain, embedder, encoder and EmbeddingEngine bundle layouts as the dense recipe. The int8 candidate quantizes the embedding lookup per row and uses the fp32 encoder.

For an ordinary single-turn query or document, trim the input text. When supplying an instruction, use the instruction, a newline and the text as the body, then trim the combined body. Pass the body to the bundle with `insert_special_tokens=True` and `normalize=False`. The bundle's metadata adds the user-turn prefix and the two final tokens. For the plain graph, tokenize the body without special tokens, prepend `bos_ids` and append `eos_ids` from `encoder.json`. Choose the signature using the resulting total token count. The four capacities are 64, 128, 256 and 512. The output has 1,024 float32 coordinates and includes the checkpoint's bfloat16 rounding during L2 normalization. For arbitrary single-turn text, including an empty body or literal control tokens, call `wemm_input(text, tokenizer)` from `scripts/convert_encoder.py` with the unpadded, untruncated checkpoint tokenizer from `tokenizers.Tokenizer.from_file`. It returns the engine string, the plain graph IDs and the value of `insert_special_tokens` for that string. The converter checks these IDs against the author. Pass `preformatted=True` when supplying an already framed WeMM user turn. Inputs that need explicit framing remain in the host checks and are listed in `phone-texts.skipped.json`, since the one-line phone runner always adds framing.

Images, audio, video, multimodal conversations and reduced Matryoshka dimensions are out of scope.

### Sparse models

| Model | Query | Document | Token limit |
| --- | --- | --- | --- |
| Linkup-Platform/linkup-sparseup-embed-v1 | `[Q] ` + text | `[D] ` + text | 128 for queries, 512 for documents |
| Linkup-Platform/linkup-sparseup-embed-v2 | `[Q]` + text with a leading space | `[D]` + text with a leading space | 8,192 for both |

For both models a query therefore starts with `[Q] ` and a document with `[D] `. Without it, the sparse graph raises no error but leaves the first tokens of the text out of the pooling. Check each formatted text with `require_prefix(text, "[Q] ")` or `require_prefix(text, "[D] ")` from `scripts/encoder_split.py`. It raises `ValueError` if the text does not start with that string.

Before scoring, fold the output of the bundle or the plain graph with `fold_vocab` from `scripts/encoder_fold.py` and `fold-index.npy` from the output directory, as in the example. Folding maps case and leading-space variants of a token to one index and keeps the largest weight. To match the v2 card's `max_active_dims=N` (64 for queries and 256 for documents in its example), keep the N largest folded weights and zero the rest.

The SPLADE int8 form stores one signed int8 coefficient for every attention and MLP matrix entry. Each group of three adjacent coefficients shares a float32 scale and offset. The graph dequantizes the three columns with fixed scales of 1, √2 and √3, applies the group scale and offset, and runs the FC in float32. This stores 11 bytes per three body weights, including the affine parameters, compared with 12 bytes in fp32. The lookup table, MLM head transform, vocabulary projection, biases and normalization parameters retain fp32 precision. `quantization.json` counts the stored matrix coefficients once per distinct buffer in each graph.

### PASS-with-host-split

In a form with this verdict, the bundled tokenizer keeps at most `host_split.segment_limit` tokens of each string, counted without special tokens. That is fewer than the model's `max_length`. Give a longer text whose IDs, special tokens included, fit in `max_length` (`query_max_length` for sparse queries) and in the largest S to the bundle as the segment list that `engine_text_parts` from `scripts/encoder_split.py` returns, in one call. The plain graph takes IDs and needs no split. `engine_text_parts` returns the text itself when it has at most `segment_limit` tokens. Otherwise it returns segments whose tokens join to the whole text's IDs, or raises `ValueError` if it finds no such cut.

The example handles a `PASS` and a `PASS-with-host-split` bundle, and folds sparse output:

```python
import hashlib, json, sys, tempfile
from pathlib import Path

import numpy
from litert_lm import Backend
from litert_lm.embedding_engine import EmbeddingEngine, EmbeddingOptions, InputOverflowStrategy
from tokenizers import Tokenizer

sys.path.insert(0, "scripts")  # run from the repository root
from encoder_fold import fold_vocab
from encoder_split import engine_text_parts, require_prefix

out, form = Path("out/blink"), "fp32"
text = "Where did the tide turn?"  # the formatted text: role prompt + text
verdict = json.loads((out / "verdict.json").read_text())
if verdict["kind"] == "splade":
    text = require_prefix(text, "[Q] ")  # "[D] " for a document

assert verdict["forms"][form]["verdict"].startswith("PASS")
if verdict["forms"][form]["verdict"] == "PASS-with-host-split":
    split = verdict["host_split"]
    path = out / split["tokenizer"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == split["sha256"]
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    text = engine_text_parts(text, tokenizer, split["segment_limit"])

options = EmbeddingOptions(normalize=False, insert_special_tokens=True,
                           input_overflow_strategy=InputOverflowStrategy.ERROR)
with tempfile.TemporaryDirectory() as cache, EmbeddingEngine(
        str(out / f"{form}.litertlm"), backend=Backend.CPU(thread_count=1), cache_dir=cache) as engine:
    vector = engine.compute_embedding(text, options).embedding
if verdict["kind"] == "splade":
    vector = fold_vocab(vector, numpy.load(out / "fold-index.npy"))
```

## Selector inputs

Prepare each passage with the LEAN code from https://github.com/dltmddbs100/LEAN, checked out at the commit in `author_revision` of `encoder.json`, with the checkout root on `sys.path`. `sentences` is the passage's ordered list of 1 to 26 sentences. Import `prepend_title` from `src.utils.text` and `tokenize_passage` from `src.sft.dataset`. Set `sentences = prepend_title(sentences, title)`, then call `tokenize_passage(tokenizer, question, sentences, max_seq_len=512)` with `tokenizer = transformers.AutoTokenizer.from_pretrained(<the converted checkpoint>)`. Use the signature `select_256` of `plain-<form>.tflite` (S = 256) if `attention_mask` has at most 256 ones, otherwise `select_512` (S = 512). Pass the first S positions of `input_ids`, `attention_mask` and `sentence_ids` as int32 arrays of shape `[1,S]`. The signature's one output has shape `[1,26,2]`. For N sentences, its rows `[0, :N]` hold each sentence's scores for class 0 and class 1. A sentence whose index does not appear in `sentence_ids` got no tokens within the 512 positions, and its row does not reflect its text. In the reference's supervised training data, class 1 marks a sentence that supports the answer and class 0 the others.

## What PASS means

An embedding form passes only if every check input meets these bounds on both the plain graph and the bundle, the bundle gives exactly the reference token IDs, and every exported S is exercised. Sparse forms must also keep the reference's 20 largest folded entries, in order. Relative L2 is the L2 norm of the difference divided by the larger of the reference's L2 norm and float64 epsilon (about 2.2e-16).

| Form | Min cosine | Max absolute difference | Max relative L2 |
| --- | ---: | ---: | ---: |
| Dense, static or WeMM fp32 | 0.9999 | 0.001 | 0.001 |
| Sparse fp32 | 0.999 | 0.001 | 0.001 |
| Int8 | 0.999 | 0.05 | 0.045 |

A selector form passes only if every exported S is exercised, it picks the same class as the reference for every sentence (argmax; a tie counts as class 0), and no score differs from the reference's by more than 0.001 for fp32 or 0.1 for int8. Int8 forms store some weights as int8; which ones depends on the kind and, for dense models, on the pooling.

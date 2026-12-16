# One command, one lock: `<org>/<model>` on the Hub → a `.litertlm` whose bytes are pinned

Status: implemented 2026-10-19 in `scripts/convert.py`, `scripts/verify_lock.py`, `scripts/check_bundle.py`,
`scripts/chat_template_dual.py`, `scripts/failure_line.py` + `scripts/failure_hints.json`, `scripts/verify_refs.sh`,
`pyproject.toml` + `uv.lock`, `locks/refs/`. Three things the first draft of this page did not have: the export runs under a fixed
`PYTHONHASHSEED`, a template the runtime cannot render the way transformers does is edited (`.get` → indexing, the dual form) under a byte-for-byte proof, and the 8-question chat check runs on
the pinned litert-lm CLI (sections below).

## The command

```bash
uv sync                                              # pinned toolchain into .venv (uv.lock)
uv run python scripts/convert.py <org>/<model>       # -> out/<model>/<model>_<recipe>.litertlm + <model>.lock.json + convert_report.json
uv run python scripts/verify_lock.py out/<model>/<model>.lock.json   # rebuild into a temp dir, compare sha256: MATCH / DIFF (per section)
uv run python scripts/check_bundle.py out/<model>/*.litertlm           # litert-lm 0.20.1 CPU: load + one echo prompt -> PASS / FAIL
```

From PyPI: the package carries these scripts with this `pyproject.toml` and `uv.lock` from one commit.
`uvx hf-to-litertlm <org>/<model>`, `uvx hf-to-litertlm verify <lock>` and `uvx hf-to-litertlm check <bundle>` run
them with `uv run --frozen --project ~/.cache/hf-to-litertlm/<version>/` (`HF_TO_LITERTLM_HOME` moves that
directory); convert and verify write under `./out` of the current directory, check writes nothing unless given
`--json`. A lock the package wrote verifies in a clone, and a clone's lock verifies from the package, when both have
the same `uv.lock` and Python patch version (`verify_lock.py` compares both; the reference locks record 3.12.11).

`convert.py` keeps its shape (entry gate → stock `litert_torch` export → exit gate). New: `--revision <sha>`
(default: `main` resolved to its commit sha and recorded), `--recipe int8|int4` (`--int4` stays as the alias),
`--smoke` (one-prompt check instead of the default exit gate, `--max-minutes` cap, structured failure line), and the lock.
The source is downloaded at the pinned commit, top-level files only (config, tokenizer, template, the weights:
`model*.safetensors`), and every file's size and hash is checked against the Hub's tree before the export reads it
from that local snapshot. For chat models with a template the exit gate is `scripts/verify_quality.py` (8 questions, 6/8) on the pinned litert-lm
CLI, CPU, greedy (`scripts/litert_lm_cli_verifier.py` wraps the CLI for it: one engine per call, greedy).
For base checkpoints and models with no chat template, `scripts/verify_continuation.py` compares raw-text continuations on CPU with the
source model in float32. Its prompt ids, prefill counts and reply prefixes are in `gate.json`. This run
provides the lock’s engine check as well.

## Live chat check

After the exit gate and echo check pass, the converter opens one CPU conversation in a
separate LiteRT-LM Python process and sends three questions to the packed Jinja template.
This also runs after a passing `--gate-script`. Each turn must render its question and
return text or channel content. The report records the expected answer alongside the reply.
A reply can reach the output token cap and still pass. After a base model passes the
continuation check, the live conversation only checks for runtime errors.

`convert_report.json` records the exact prompt increments, reply text, channels, elapsed
time and errors under `chat_turns`. The text check is skipped with a reason for
`--smoke`, `--no-gate`, bundles without Jinja, and other tasks. Qwen3.5 image bundles run
the same three turns during packed prompt validation.

Run the check on an existing bundle.

```sh
uv run python scripts/chat_turns.py MODEL.litertlm --json chat-turns.json
```

The check defaults to 512 output tokens per turn. `--max-output-tokens` changes this cap.
When the bundle declares a context limit, the check reserves 96 tokens for the three
prompts and their wrappers, then divides the remaining budget among the three replies
with a minimum of one output token per turn. The report records both the requested and
effective caps. If LiteRT-LM still reports a full context, the report records where it
ran out of room. The converter gives the child process 900 seconds.

[Chat template prefix checks](../tools/chat_template_prefix/README.md) cover the
runtime error about a new render failing to start with the previous render.

## The lock (`<model>.lock.json`)

| key | what it pins | source |
|---|---|---|
| `source.repo`, `source.revision` | the Hub repo at one commit | `HfApi.model_info(revision=…)` |
| `source.files[]` | path, size, sha256 of every file the export read | `/api/models/<id>/tree/<rev>` (LFS oid); non-LFS files hashed after download |
| `recipe.id`, `recipe.export_kwargs`, `recipe.quantization_recipe_sha256` | the export call, fully resolved (prefill lengths, cache length, recipe file) | the call `convert.py` made |
| `toolchain.id` = `lt<litert-torch>-b<litert-lm-builder>-t<torch>` + the version of every installed package, `python`, `uv_lock_sha256` | the exporter stack | `importlib.metadata`, `uv.lock` |
| `bundle.sha256`, `bundle.size`, `bundle.sections[]` (name, sha256) | the output | `scripts/section_identity.py` |
| `bundle.system_metadata.uuid`, `.creation_timestamp` | the two header fields the builder would otherwise randomize | derived, see below |
| `process.PYTHONHASHSEED` | the hash seed of the export process | `convert.py` (`0` unless `HF_TO_LITERTLM_HASH_SEED` is set) |
| `template` | `form` (unchanged / get / dual / get+dual), `edits`, `original_sha256`, `final_sha256`, the per-case `classes`, `basis` and render hashes, the runtime check | `chat_template_dual.py`, see below |
| `check` | engine version, backend, the echo prompt, answer head, PASS/FAIL; `arithmetic` (17 + 25: expected 42, the answer) as information. For a base model, the continuation verdict, backend and elapsed seconds | `check_bundle.py` or `verify_continuation.py` |
| `command` | the command with the resolved revision, task and recipe (`uv run python scripts/convert.py <org>/<model> --revision <sha> --task text --recipe int8\|int4`, or `hf-to-litertlm …` from the package) | `convert.py` |
| `converter`, `built_at`, `host` | informational only — `convert.py`'s sha256 and the repo commit (`verify_lock.py` warns when it differs), date, platform; in a lock the package wrote, `repo_commit` is null and `package` = `hf-to-litertlm <version>` | `sha256`, `git` or the package version, `platform` |

**Same command, same bytes.** By default, `litertlm_builder.populate_system_metadata` in 0.20.1 writes a fresh
UUID and timestamp into each bundle header. Setting `SOURCE_DATE_EPOCH` fixes the timestamp but still leaves
the UUID random unless the caller supplies it.
`convert.py` replaces that function in its own process: `uuid` = `uuid5(NAMESPACE_URL, "<repo>@<revision>#<recipe.id>#<toolchain.id>")`,
`creation_timestamp` = the source revision's commit date (UTC ISO 8601). Everything else in the pipeline (torch export on CPU,
the converter, litert-quantizer, the tokenizer conversion) is expected to be deterministic; `verify_lock.py` is the test,
and a DIFF names the section that moved.

The first test moved one section. Two builds of Qwen3-1.7B with the uuid and timestamp pinned differed in LlmMetadata
only (4,449 B both times; the 1.74 GB TFLite section, the tokenizer and the executor metadata byte-identical): the same
stop tokens in two orders. litert-torch 0.9.4's `build_llm_metadata` collects them in a `set` of strings and writes them
in iteration order, which Python's per-process string-hash randomization changes. `convert.py` therefore re-executes
itself under `PYTHONHASHSEED=0` before anything else: seed 0 twice gave the same file, seed 1 changed LlmMetadata alone.

**The check.** `check_bundle.py` passes a bundle when the pinned CLI loads it and the answer to "Repeat this word
exactly and say nothing else: pineapple" (the thought removed) is non-empty and carries the word.
After the bundle passes the 8-question check, an answer that omits the word can also pass if
the float32 source gives a non-empty answer that omits it too. The conversion report records both
replies when a comparison is made. A looping answer passes only when the source also loops. For a stock conversion,
`convert.py` reads the echo from a matching `--reference` or runs the eligible source on CPU with the
bundle's context length. The eight-question score alone cannot establish a shared echo loop.
For a standalone check, pass the source run with `check_bundle.py --reference FILE`.
The earlier prompt "Reply with exactly one word: pineapple" reads two ways (gemma-4-E2B-it answered "Fruit"). Arithmetic measures the
model rather than the conversion (SmolLM2-1.7B-Instruct answers 32 to "What is 17 + 25? Answer with the number only."
in transformers fp32 too), so its answer is recorded and never decides; the echo catches the bundle whose template
drops the user's text on litert-lm 0.18, which answers fluently about an empty message.

## Advisory backend compatibility check

From the checkout, run `uv run --frozen --group compat python scripts/compat_check.py model.litertlm --out compat.json`.
The check reads the operators in every TFLite model section and compares them with the public edge-compat tables.
It downloads a pinned snapshot on first use and reuses it offline. To use a local copy, pass
`--tables /path/to/edge-compat/data`. The check runs separately from conversion and opens the bundle read-only.

Each line counts bundle nodes whose shape matches a fallback, crash or incorrect-result row.
It names the source model or probe that exhibited the behavior and the runtime used in that measurement.
The checker does not execute the bundle. Within each backend, `findings` holds matches measured in
LiteRT-LM. `other_runtime_matches` holds matches from other runtimes, including standalone LiteRT and
browser probes, or evidence that does not establish a LiteRT-LM measurement. Both lists retain the
original evidence and snapshot version. A measurement copied between snapshots counts once per node
in its summary. For example, the Metal mixed-rank ADD row requires a
runtime float32 `[N,C]` operand and a float32 constant `[1,N,C]`. A probe row uses its named fixture's operand
shapes, types and constant roles. The JSON quotes the evidence and the actual input and output tensors for
each finding. Rows that require runtime facts or lack a reproducible shape appear under
`measured on another shape: not checked`. A zero-match summary can include unknown nodes.

The Android OpenCL report also adds one advisory entry to `findings` when any operator has an INT64
input or output, including a constant shape. It records the first such operator in file order, its
public signature key when present, and `provenance: "prediction"`. In the LiteRT-LM 0.19.0 phone
sample this predicted failure to create a fully delegated engine. Other graph features can also
prevent delegation. The backend counts cover table matches and count each node once. Multiple matching failure rows retain their individual evidence.
Disagreeing failure statuses count as unknown. For other nodes, delegated, partial and unknown use the newest
row per signature, with numbered versions taking precedence over unnumbered builds. Transform IDs identify
published rewrites for the matched op. A device run is needed to confirm whole-bundle behavior.
The command exits zero and reports a `skipped` reason if the linter, bundle or tables cannot be read.

## Generic path and curated recipes

The default is the stock exporter with no per-architecture layer (measured on untouched finetunes across the
model_ext and generic paths; the stock export embeds the derivative's own chat template). `recipes/curated_index.json`
maps Hub ids that this repo ships with a hand-made recipe to their `scripts/reproduce_llm.sh` key; `convert.py` prints
that pointer and continues on the generic path unless `--curated` is given. Hybrid families without a released
exporter route to the pinned family recipe (the checkout command of the family recipe is printed when the installed exporter lacks the family). Family builds write replayable locks.
From the package, the family recipes (granite-4.0-h, Falcon-H1, Zamba2, Nemotron-H: `HYBRID_RECIPE` in `convert.py`)
and `--curated` require a clone.

For example, `uv run python scripts/convert.py Qwen/Qwen3-1.7B --curated --out run1` verifies the
source files at the resolved commit and runs the indexed shell case in a private directory. Each
bundle under `run1/curated/` has an adjacent `.lock.json`. Pass any one of them to
`uv run python scripts/verify_lock.py` to replay the case and compare that bundle. Later runs in the same
output directory publish to `curated-2/`, `curated-3/`, and so on. The lock command pins the case
key and every input revision, including the companion checkpoint for the two Qwen2.5-3B IDs. The case supplies the quantization settings.

## Chat template compatibility

The original checks used litert-lm 0.18.0, which renders the chat template with minijinja on native values: every message `content` is a list of text
parts, never a string ([tools/chat_template_parts/README.md](../tools/chat_template_parts/README.md)), and a map has no
Python methods. The stock export embeds the model's own template, written for transformers, and the checks on 0.18.0 found these problems.

- Qwen3-1.7B's sets `content = ''` when the content is not a string: the runtime's own render of a user turn
  (`Conversation.render_message_to_string`) came back as `<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n`, the
  same bundle answering on litert-lm 0.17.1;
- SmolLM2-1.7B-Instruct's concatenates `str + list` and raises;
- gemma-4-E2B-it's calls `.get(…)` 25 times (`message.get('reasoning')` at line 238 runs for every message): `Failed to apply template: unknown method: map has no method named
  get (in template:238)` on every message, with or without tools (the CLI answers "An error occurred").

`convert.py` renders the template before the export the runtime's way (`tools/chat_template_prefix/desk_render.py`:
minijinja 2.14.0, the runtime's rewrites of Python idioms, its `none` test, `bos_token` = `eos_token` = `""`, and the
messages handed in as minijinja literals so that no Python method leaks in) and compares it with transformers' own
render of the original (`render_jinja_template`, the same bos / eos) on four conversations — c1 user, c2 system + user,
c3 user / assistant / user, c4 user with `enable_thinking` true and false when the template reads it. Two edits, each
only when the template cannot render without it:

1. `X.get('k')` → `X['k']` (a missing key is undefined, which the runtime's `none` test reads as the None `.get`
   returns; before an `is none` test the form is `(X['k'] if X['k'] is defined else none)`);
2. the dual form: LiteRT-LM's `format_content` macro (`a8178d7d`, `models/qwen3/chat_template.jinja`) prepended and
   every direct content read (`message.content`, `message['content']`, `messages[0].content`) routed through it.

Each case is compared with transformers' string render, or — when the template renders parts itself and its parts
render keeps every text — with transformers' parts render (gemma-4's c2: its list branch writes `item['text'] | trim +
' '`, one space after the system text, which its string branch does not write; the per-message list branch adds no space). The edited template
goes into the export as `jinja_chat_template_override` (one build) only if every case is byte-identical; otherwise
`FAIL template: …` and no bundle. The lock's `template` records the form (unchanged / get / dual / get+dual), the
edit counts, the original runtime class of each case (equal / drop / raise / leak / differs), the basis and the
hashes. After the export, `convert.py` reads the runtime's render of c1–c3 (a separate process, compile cache in a
temporary dir) and requires it to equal transformers' render on the same basis (the bundle's start token in front
when it keeps one).

## When it fails

One line on stderr and the same fields in `convert_report.json["failure"]`:

```
FAIL <stage>: <op or first error line> -> next: <one hint>
```

Stages: `fetch` (404 / 401 / gated, revision not found, a file whose size or hash differs from the Hub's), `gate`
(remote-code, pre-quantized, an adapter that names no base), `template` (the runtime's render of the template, edited or
not, differs from transformers'), `load` (transformers), `trace` (torch.export), `convert` (the LiteRT converter: unsupported op, named),
`quantize`, `bundle`, `engine-load`, `generate` (empty or wrong output, a failed gate). The stage of an export failure is
the step the export was in (`convert.py` records it as the export moves through `load_model`, `torch.export.export`,
the flatbuffer conversion, `quantize_model` and the packaging). The op is taken from the traceback (`aten.*`,
`stablehlo.*`, `tfl.*`, "Unsupported op …"); `scripts/failure_hints.json` maps a regex on the stage and the text to the
hint, and a row is added only with a measured case (hybrid model_type without model_ext → the family recipe or
litert-torch main; a data-dependent guard in torch.export; a 429 from the Hub), else a refusal's own action, else a
model request on this repository with the failure line. `convert_report.json["failure"]` also carries the seconds and
the toolchain id.

| Exit code | Meaning |
| --- | --- |
| 0 | Conversion completed successfully |
| 1 | Gate or check failed |
| 2 | Refused or stopped before download |
| 3 | Conversion failed, including source checksum mismatches and timeouts |
| 75 | The Hub still returned HTTP 429 after two waits. The report status is `rate_limited`. Run the same command again later. |

On HTTP 429, the converter waits and resends the original read, including any redirects. This applies when the
original or final host is a Hub host, or the final host ends in `.hf.co` or `.huggingface.co`. The delay comes from
`Retry-After` (seconds or an HTTP date), then the Hub's `RateLimit` reset, or 300 seconds by default. Each wait is
between 1 and 330 seconds, with two waits per read even across the Hub client's own retries (for example, on HTTP
503). Those retries can add their own backoff. `--max-minutes` includes all waits. If the source-reference file
listing returns 429, a usable cached snapshot skips the waits for that listing.

## Raising the toolchain (the only direction)

```bash
# first raise the == pins of litert-torch, litert-lm-builder and litert-lm in pyproject.toml (torch moves in its own step)
uv lock
uv sync
bash scripts/verify_refs.sh        # the three reference models, twice each: new lock files land next to the old ones under locks/refs/
```

`locks/refs/CHANGELOG.md` gets one row per reference model and toolchain: same bytes / changed bytes against the previous
toolchain, the rebuild (MATCH / DIFF), check PASS / FAIL, 17 + 25 (information), the compat shims applied, seconds and
peak RSS of both builds. A new toolchain becomes the pinned one when all three references pass; old lock files are
never deleted (they are the record of what a toolchain produced).

The pinned pair is litert-torch 0.11.1 and litert-lm-builder 0.20.1. The Gemma 4 compatibility shim in
`convert.py` is inactive on this pair. The 0.9.4 exporter assigned `use_template_for_fc_format` to the
builder 0.18.0 `Gemma4` message, which lacked that field (google-ai-edge/litert-torch#1329).
`builder_compat` skips the assignment only when it finds both conditions. The 0.11.1 exporter has
removed the assignment (#1241), so this shim adds no entry to `recipe.compat`.

The separate transformers shim still applies to some checkpoints. Gemma 4
configs written by newer transformers (5.17.0 for rizhsh/gemma-4-E2B-patent-claim-revision) give the full-attention
layers' head size as `text_config.per_layer_config` and name the vision tower's rotary `axial`; 5.14.1 stops on the
first while it validates the config (`AmbiguousGlobalPerLayerAttributeError`) and has no rotary of the second name
(`KeyError: 'axial'`). `convert.py` reads both, in its own process, as the fields 5.14.1 has (`global_head_dim`, rotary
`default`: the same values), only when the config has exactly that newer form, and records each rewrite in
`recipe.compat`; the files the lock hashes stay the Hub's. The reference models do not have that form, so their locks
carry only the first shim. The reference models: `Qwen/Qwen3-1.7B`
(the qwen3 export path), `HuggingFaceTB/SmolLM2-1.7B-Instruct` (llama, the generic path) and `google/gemma-4-E2B-it`
(the gemma4 export path): one model per export path a new finetune of a small model takes.

A batch of models can be run the same way: `--smoke` exits non-zero with the failure line, and
`convert_report.json["failure"]` carries stage, op, seconds and toolchain for a table.

### litert-torch 0.11.1 / litert-lm-builder 0.20.1: what changed in the files

- The builder writes container version 1.9.0 instead of 1.7.0 and adds a SHA-256 checksum to every section. Older readers may need an update.
- When a repack already includes `TFLiteWeights`, builder 0.20.1 raises an unset or older `min_runtime_version` in LLM or embedding metadata to `0.19.0`. Newer versions stay unchanged. Even with `--weights-in-model-graph=true`, those external weights still need a runtime that can read them. The flag prevents moving additional weights.
- LFM2 GPU files store convolution history as `[batch, history, channels]`. The GPU operation needs that order for direct state access. CPU files keep `[batch, channels, history]`.
- For padded LFM2 CPU prefill, the converter selects the last valid convolution history by index. Version 0.9.4 used a one-hot matrix multiplication. A NaN in discarded history could propagate through a zero multiplier in the old graph.
- When the stock exporter builds metadata from the source, 0.11.1 sorts stop tokens before serialization (IDs first, then strings, each in lexical order). Version 0.9.4 used Python set order. The order can affect which overlapping stop matches and whether a reply keeps its final punctuation.
- The same source-metadata path strips `{% generation %}` and `{% endgeneration %}` markers from embedded Jinja and changes simple `.get("key")` calls to `["key"]` (also for single quotes). The template bytes can differ from the checkpoint.
- The LFM2 GPU fallback graph multiplies and adds each filter tap separately. Its floating-point results can differ slightly.
- The compiler can emit different operations and tensor bytes. The pinned toolchain also contributes to the bundle UUID, so expect different file hashes when comparing locks across versions.

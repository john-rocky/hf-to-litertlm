# litertlm_manifest.json — a deployment manifest for `.litertlm` model repos

**Status: v0.1 draft (2026-08-24; 0.1.6 as of 2026-12-24).** One `litertlm_manifest.json` at the root of a Hugging Face
model repo describes every `.litertlm` file the repo ships: which backends each file targets,
which file a given device should pick, what it needs (runtime version, RAM), and how fast it
actually runs — with measured numbers, not claims.

## Why this file exists

The `.litertlm` bundle already carries the **conversation contract** (templates, stop tokens,
thinking-channel declaration, sampler defaults, per-section `backend_constraint`) inside its
header, and the engine applies it. The manifest deliberately does **not** duplicate any of that —
fields derived from the bundle are generated mechanically by reading the bundle header, never
written by hand.

What the bundle cannot carry, and no wrapper (flutter_gemma, react-native-litert-lm, …) or
upstream file (`~/.litert-lm/config.json` is a user-side invocation preference file) provides
today:

- **variant selection** — repos ship several files (CPU-lineage vs GPU-optimized, int4 vs int8,
  per-SoC NPU builds); nothing machine-readable says which file fits which device;
- **backend recommendation** — `backend_constraint` says what *can* run; nothing says what is
  *fastest* on a device class, with evidence;
- **requirements** — minimum runtime version, peak RAM, platform caveats;
- **measured performance** — reproducible numbers with conditions and provenance;
- **file identity** — sha256/size before download;
- **capability flags readable before download** — vision/audio/thinking are inside the binary
  header; wrappers today hardcode or filename-sniff them.

## Layering rule

| Layer | Home | Examples |
|---|---|---|
| Conversation contract | bundle (`LlmMetadata`) | template, stop tokens, channels, sampler defaults |
| Runtime compatibility | bundle (section `backend_constraint`) | "this file loads on cpu,gpu" — engine-enforced |
| User preference | `~/.litert-lm/config.json` | "I run this model on gpu with temp 0.6" |
| **Deployment** | **manifest (this file)** | variant choice, recommendation, requirements, measured perf, identity |

Fields marked *(derived)* below are read out of the bundle header (two HTTP range requests per
file — no weight download) and are therefore safe mirrors, not hand-kept copies. Everything else
is curated and must carry evidence.

## Top level

```json
{
  "manifest_schema": "0.1.0",
  "repo": "litert-community/LFM2.5-1.2B-Instruct",
  "generated": "2026-08-24",
  "generator": "make_manifest.py",
  "model": { ... },
  "variants": [ { ... } ]
}
```

`repo` is required and identifies the repo described by the file. A reader with fetch context
uses the **repo and revision it fetched from** for download URLs: a fork may carry a copied
manifest that still names its origin. Without source context, use the file's `repo` and default
to revision `main`. An explicit resolution revision overrides the fetch revision. Fetch context
is reader state, not additional manifest fields; the required `repo` and variant `file` must
still be valid. Reference readers reject missing, empty or non-string values with a descriptive
parse error.

## `model`

| field | source | meaning |
|---|---|---|
| `display_name` | curated | human name |
| `base_model` | curated | HF id of the source model |
| `architecture` | curated | free text (e.g. `lfm2-hybrid-shortconv`, `qwen3-dense`) |
| `parameters_b` | curated | parameter count in billions |
| `license` | curated | SPDX id or pointer |
| `context_length` | *(derived)* | bundle `max_num_tokens` |
| `capabilities.vision` / `.audio` | *(derived)* | `true` when the bundle `llm_model_type` declares the input **and** a section of one of the manifest's `variants[]` files has a `model_type` containing `vision` / `audio`; see [below](#capabilitiesvision--audio--what-the-file-takes-as-input) |
| `capabilities.thinking` | *(derived)* | `{declared, channel:{start,end}}` from bundle `channels` |
| `capabilities.thinking.control` | *(derived, 0.1.3+)* | `switch`, `always`, `never` or `model` — what the bundle's template does about thinking; see [below](#capabilitiesthinkingcontrol--what-the-template-does-about-thinking) |
| `capabilities.channels` | *(derived, 0.1.1+)* | the bundle's **full** declared channel set, `[{name, start, end, is_reasoning?}]` — the header's `channels` block is a generic named list (a model may declare e.g. tool-call markers there, though nothing shipped today does); `thinking` keeps mirroring the first channel for 0.1.0 readers |
| `stateful` | curated *(0.1.4+)* | `true` when the model keeps recurrent state (short convolution, gated delta-net, Mamba / SSM layers) that a new conversation on the same engine can inherit from the previous one (LiteRT-LM #3165): start each conversation on a fresh engine. Evidence: the architecture, or a probe that reuses an engine. Absent = no statement |
| `session_defaults` | curated | knobs a wrapper should set that the engine cannot infer. An **open object**; declared keys (all optional): `max_output_tokens_min` (integer — a FLOOR on the output-token budget, e.g. `2048` for reasoning models, never a cap), `notes` (string — curated guidance worth surfacing), `temperature`/`top_k`/`top_p` (sampler hints), and since 0.1.4 `max_num_tokens` (integer — the token budget an app gives the engine, prompt and output together; at most the chosen variant's `context_length`) and `request_timeout_s` (integer — seconds one request may run before a server gives up, for slow devices and thinking models); since 0.1.5 `source` (one word for where the sampler hints came from: `generation_config`, `readme` or `code_example`; see [below](#session_defaults-sampler-hints--where-they-come-from)). Readers take keys by name and ignore what they don't consume |

## `session_defaults` sampler hints — where they come from

`temperature`, `top_k` and `top_p` are the source model's own advice, not ours. Since 0.1.5 the
generator looks them up in the source model (`model.base_model`) at its current commit and takes
the first of three places:

| `source` | where | example |
|---|---|---|
| `generation_config` | the source model's `generation_config.json` | `"temperature": 0.7, "top_k": 20, "top_p": 0.8` |
| `readme` | the text of the source model's card | "Generation parameters: `temperature: 0.1`, `top_k: 50`" |
| `code_example` | a code example in that card | `generate(..., temperature=0.8, top_p=0.8, top_k=20)` |

- Only the values written there are copied: a card that names `temperature` and `top_k` gives
  those two keys and no `top_p`. Values of other kinds (`repetition_penalty`, `min_p`) are not
  carried.
- Nothing found, or more than one value for one key in the place that has values (a card with
  one setting for thinking and another without), writes no sampler key and no `source`: an app
  keeps its own defaults. A person who picks a value puts it in the curated file with its
  `source`; curated sampler keys win over the lookup.
- A number outside the range a sampler takes (`top_k` 1 to 1000, `top_p` above 0 up to 1,
  `temperature` 0 to 2) is not a value: a card's `"temperature": 22` is a weather example.

## `capabilities.vision` / `.audio` — what the file takes as input

The model type declares vision through `start_of_image_token` (`gemma3`, `gemma3n`, `gemma4`), through
`generic_model`'s `image_enabled`, or by the type itself (`fast_vlm`, `lfm2`). An `lfm2` type may leave its
image tokens unset — the LFM2.5-VL files are packed with an empty `lfm2 {}` — because LiteRT-LM's lfm2
processor then uses `<|image_start|>` / `<|image_end|>`. Audio is declared through `start_of_audio_token`
(`gemma3n`, `gemma4`) or `generic_model`'s `audio_enabled`. A capability the model type declares is kept
only when a section of one of the manifest's files has a `model_type` containing `vision` / `audio`; the
sections never add one. A text-only file packed with a configuration that declares image tokens
(LiteRT-LM's `models/lfm2`, since 2026-09-28) has no vision encoder section and gets `false`. Two kinds of
file get `false` even with vision sections, because the generator does not count them yet: a `gemma3`,
`gemma3n` or `gemma4` type without `start_of_image_token` (LiteRT-LM's Gemma processors also have default
image tokens), and the `minicpmv4` type, which has no token fields.

## `capabilities.thinking.control` — what the template does about thinking

`thinking.declared` says the bundle declares a thought channel. It does not say whether an app can
turn thinking on or off. `control` *(derived, 0.1.3+, optional)* says that:

| value | the bundle's template | for an app |
|---|---|---|
| `switch` | reads `enable_thinking`, and renders a different prompt for `true` and `false`; `true` does not close the thought channel and `false` does not open it | set `enable_thinking` per turn to turn thinking on or off |
| `always` | has no switch; its generation prompt ends with the thought channel's start marker | the template ignores `enable_thinking`: every reply starts inside the thought channel |
| `never` | has no switch; the bundle declares no thought channel, or the generation prompt ends with the channel's end marker | the template ignores `enable_thinking`: no reply starts inside a thought channel |
| `model` | has no switch, and neither opens nor closes the declared thought channel | the template ignores `enable_thinking`: the model opens the channel or does not |

`enable_thinking` is a template input. A caller sets it through the runtime's `extra_context`, or
the runtime sets it from its thinking config. What a `switch` template does when nothing sets it
differs per model and is not recorded. `control` covers the template only; what the runtime's
decoder does with a thinking budget is outside it.

The generator reads the template the runtime renders. That is the bundle's
`jinja_prompt_template`. For a bundle without one, it is the template the runtime builds from the
`prompt_templates` affixes. The generator renders one user turn with a generation prompt in a
sandbox, with `enable_thinking` unset, `true` and `false`. It compares the end of the prompt with
the markers of the declared channel (the one `thinking.channel` mirrors), ignoring whitespace. The
runtime decides whether a prompt leaves a channel open by looking for the exact markers. The
generator writes a value only when that reading agrees — for `switch`, in both states.

- The source model's Hugging Face template is not consulted. A bundle carries its own template,
  and the runtime renders only that one.
- `control` describes the bundle, not the weights. A model whose bundle declares no thought
  channel can still print its reasoning as plain text.
- A switch that is not `enable_thinking` — a flag in the system message, for example — is not
  `switch`.
- The bundle's `supports_thinking` flag is not consulted. It says whether the model can think,
  not what the template does, and bundles built before the field existed leave it unset.
- One value per model. The generator stops when the files of a repo give different answers.

The key is absent when the generator cannot derive a value:

- the bundle has no jinja template, and the runtime builds none from its affixes;
- the template does not render one user turn;
- it reads `enable_thinking`, but the prompt does not change, or one state contradicts the switch;
- the runtime would read the prompt differently (a marker with other whitespace, an empty marker);
- the bundle declares more than one channel;
- a string and a list of parts as the message content give different answers.

Readers treat an absent or unknown value as no statement.

## `variants[]` — one entry per `.litertlm` file

Order: the curated file's `variants` as it lists them, then any other file of the repo by name. A reader does not pick by this order (see the resolution rule below).

| field | source | meaning |
|---|---|---|
| `file` | — | file name in the repo |
| `sha256`, `size_bytes` | *(derived)* | from HF LFS metadata — verify after download |
| `context_length` | *(derived)* | this file's own `max_num_tokens` from its LlmMetadata (files of one model can differ only in the KV length); `model.context_length` is the first variant's |
| `quantization` | curated | recipe, honestly stated (e.g. `int4 block-32 linears, fp32 activations`) |
| `backends` | curated (checked against bundle `backend_constraint` when present) | backends this file is *verified to generate* on — not merely load |
| `default_backend` | curated | what to pick with no device knowledge |
| `platforms` | curated *(0.1.6+)* | the platforms this file is made for, for example `["macos"]` (same names as `recommended[].platform`); absent = every platform — see the rule below |
| `min_runtime_version` | curated | earliest LiteRT-LM release the file is verified on |
| `recommended[]` | curated | `{platform, device_class?, soc?, backend, reason}` — the fastest *verified* choice per platform/device class; `soc` *(0.1.5+)* is the chip the row was measured on, see [below](#recommendedsoc--the-chip-a-row-was-measured-on-015) |
| `requirements` | curated | `{peak_ram_mb?, platform_notes[]}` |
| `measured[]` | curated | see below |
| `known_issues[]` | curated | short, factual, with upstream links where they exist |
| `checked[]` | curated *(0.1.4+)* | device checks with a named sampler — see below |
| `sections` | *(derived)* | bundle section table: type, size, `model_type`, `backend_constraint` |

**Resolution rule:** an explicitly requested backend is a *filter*, not a preference — a resolver
only considers variants listing it, and reports failure (`null`) rather than substituting a backend
the caller didn't ask for.
Variants with no listed backends cannot be candidates, even if a caller constructed or mutated
the manifest without parsing. Return `null` when no candidates remain; never invent a backend
from a default or recommendation.

**Files made for some platforms** *(0.1.6+)*: a variant with `platforms` competes only when the
caller names a platform in that list; when the caller names no platform, it does not compete.
This is decided first, before backends, recommendations and size. In a repo that has a file without
`platforms`, adding such a file therefore changes nothing for a caller that does not name one of its
platforms: a backend that only this file lists still gives that caller `null`. When every variant of
the repo is left out this way, the field is ignored and all of them compete. `platforms` says what
the file was made for, not where it was measured: a file made for every platform and measured on one
carries no list. Readers older than the field ignore it and can still pick such a file.

## `recommended[].soc` — the chip a row was measured on *(0.1.5+)*

`device_class` is text for people ("flagship (Galaxy S26, Adreno)"). `soc` is the same row's chip
as Android reports it in `Build.SOC_MODEL` on the phone the row's numbers come from, for example
`SM8850` on the Galaxy S26. It is optional; a row without it is not tied to a chip.

- An Android reader compares it with its own `Build.SOC_MODEL`, ignoring case, and does not parse
  `device_class`.
- When a variant has several `android` rows and none names the reader's chip, the rows are about
  other chips: take `default_backend`, not the first row.
- The reference readers in `readers/` do not read `soc` yet.

## `measured[]` rows — the honesty rules

Every row states its conditions and its provenance; a row without them does not go in.

```json
{
  "device": "Galaxy S26 (SM-S942Q, Qualcomm SM8850, Adreno)", "backend": "gpu",
  "runtime": "litert_lm_advanced_main v0.16.0, LiteRT CL delegate",
  "prompt_tokens": 205, "decode_tokens": 159,
  "prefill_tps": 1018.3, "decode_tps": 54.5, "ttft_s": 0.22, "load_s": 6.6, "peak_memory_mb": 618,
  "cache": "no", "runs": 2,
  "date": "2026-09-05", "source": "bench log; summarized in the model card"
}
```

- Speeds may be a number or a `"lo-hi"` range string; ranges are for run spread, and CPU rows on
  phones spread because of thermal throttling — say so in the card, keep the range here.
- `cache: "no"` matters: compiled-model caches mask load regressions and inflate disk cost.
- Rows come from real generation-verified backends only (a benchmark can report numbers on a
  backend that cannot generate text).
- `load_s` (optional, number, 0.1.2+) is the engine load time in seconds under the row's `cache`
  condition; `peak_memory_mb` (optional, number, 0.1.2+) is the peak resident memory during the
  run, in MB. Both are measured, never estimated.
- `evidence` (optional, string) points at the primary log; `--public` strips every `evidence` key
  under a variant (measured rows and any other curated block).

## `checked[]` rows — a device check, not a benchmark *(0.1.4+)*

A `checked` row says the file generated correct output on one device, with the sampler the row
names, `runs` times. The shape:

```json
{
  "device": "<device name>", "os": "android", "backend": "gpu", "runtime": "<LiteRT-LM version>",
  "top_k": 20, "top_p": 0.95, "temperature": 0.6, "runs": 3, "date": "<YYYY-MM-DD>"
}
```

- `os` takes the `recommended[].platform` values; `backend` is `cpu`, `gpu` or `npu`; `runs` is at
  least 1. `device`, `os`, `backend`, `runtime`, `runs` and `date` are required.
- `top_k`, `top_p` and `temperature` are the values the runs used. A row without them says nothing
  about a sampler (for example an NPU path whose sampler the app cannot set).
- A row whose sampler differs from `session_defaults` does not cover those defaults: a reader that
  lists files only after a check compares the two, so changing the defaults means checking again.
- `measured[]` rows are speed, not checks: they carry no sampler.

## The model card block *(0.1.5+)*

The same run of the generator writes a `litert_lm:` block for the repo's model card, to paste into
the YAML front matter of its `README.md`. The Hub returns the front matter in its model list
(`GET /api/models?author=…&expand=cardData`), so an app that lists many repos reads every repo's
defaults in one call instead of fetching each manifest. The block is a projection of the
manifest, with the manifest's names and nesting. One variant of `litert-community/MNN-Pocket-0.3B`:

```yaml
litert_lm:
  manifest_schema: "0.1.5"
  session_defaults:
    top_k: 20
    top_p: 0.8
    temperature: 0.8
    source: code_example
  stateful: false
  capabilities:
    vision: false
    audio: false
    thinking:
      declared: false
      control: never
  variants:
    - file: MNN-Pocket-0.3B_int8.litertlm
      backends: [cpu, gpu]
      default_backend: cpu
      recommended:
        - platform: android
          device_class: "flagship (Galaxy S26, Adreno)"
          soc: SM8850
          backend: gpu
      context_length: 4096
      min_runtime_version: "0.19.1"
      checked: []
```

- From `model`, at the top level of the block: `session_defaults` (the sampler hints and
  `source`, `max_num_tokens`, `request_timeout_s`, `max_output_tokens_min`), `stateful`, and
  `capabilities.vision`, `.audio`, `.thinking.declared` and `.thinking.control`.
- From each variant: `file`, `backends`, `default_backend`, `platforms` *(0.1.6+)*, `recommended[]`
  without `reason`, `context_length`, `min_runtime_version` and `checked[]` (an empty list = no
  check yet).
- Not in the block: `sha256` and `size_bytes` (the Hub's API gives them) and the curated prose
  (`reason`, `notes`, `requirements`, `measured[]`, `known_issues[]`). They stay in the manifest.
- Strings that YAML would read as something else are quoted (`"0.19.1"`, dates). The generator
  reads the block back with PyYAML and stops if it does not come back as written.

## Versioning

`manifest_schema` is semver-style; the current line is `0.1.x`. While the schema is 0.x, the
minor version is the compatibility line: a 0.1.x release may only add optional fields — nothing
is removed, renamed, or changed in meaning short of `0.2.0`. `0.1.1` adds
`model.capabilities.channels[]` (the full bundle channel mirror) and declares
`session_defaults`' in-the-wild keys; both are optional, so 0.1.0 manifests stay valid. `0.1.2` adds
`measured[].load_s` and `measured[].peak_memory_mb`, also optional. `0.1.3` adds
`model.capabilities.thinking.control`, optional as well. `0.1.4` adds `model.stateful` and
`variants[].checked[]`, and declares `session_defaults.max_num_tokens` and
`session_defaults.request_timeout_s`; all are optional, so 0.1.3 manifests stay valid.
`0.1.5` adds `variants[].recommended[].soc` and declares `session_defaults.source`; both are
optional, so 0.1.4 manifests stay valid. The model card block of the same release is written
next to the manifest, not inside it. `0.1.6` adds `variants[].platforms`, optional, so 0.1.5
manifests stay valid.
Readers should pin a supported range; the JSON Schema enforces the 0.1 line via the `manifest_schema` pattern, so a 0.2
manifest fails validation rather than half-parsing, and both reference readers refuse it at
parse time.

On 2026-11-01 the generator began to write `capabilities.vision` / `.audio` as `true` only when a
section of that kind is present (no field added; a value changes only for a file whose model type
declares image or audio input while the file has no such section). The same day `lfm2` joined the
types that declare vision by themselves: an `lfm2` file with vision sections now gets `true` even when its
type carries no image tokens.

## What deliberately stays OUT of v0.1

- Anything the bundle carries (templates, stop tokens, sampler params) — read the bundle.
- Quality/parity scores — they belong on the model card with their own methodology. A variant may
  carry a curated `quality[]` block today (`{task, score, reference, date}` rows); its format is
  not settled, so the schema leaves it unvalidated and readers must treat it as opaque.
- Download URLs — the manifest lives in the repo it describes; `repo` + `file` is the address.

# wav2vec 2.0 CTC transcription and forced alignment

From a checkout with Python 3.12 and uv, run

```sh
uv sync --frozen
uv run --frozen python scripts/convert.py <org>/<model> --revision <sha> --out <out>
uv run --frozen python scripts/verify_lock.py <out>/<model>.lock.json
uv run --frozen python <out>/run.py speech.wav
uv run --frozen python <out>/run.py speech.wav --transcript words.txt
```

The runner needs NumPy and ai-edge-litert. Supply a mono 16 kHz PCM16 WAV and optionally
UTF-8 text with `--transcript` or literal text with `--text`. The JSON contains the greedy
`text` and, when given a transcript, `words` with `word`, inclusive `start` and exclusive
`end` in seconds. These are emissions on the model's frame grid. Boundary agreement
measures fidelity to the original model. It does not establish accuracy against human timing.

## Source and graph

The route requires a pinned `config.json` with `model_type` equal to `wav2vec2`
and `architectures` equal to `["Wav2Vec2ForCTC"]`. Hub hints do not select it.
Other architectures and adapter-only repositories keep their usual dispatch.
The entry check reads the native config, tokenizer, feature extractor and bounded byte
ranges for each safetensors header. It checks every convolution, norm, projection,
encoder layer and CTC head against the declared dimensions before fetching parameter
data. Both legacy and parametrized weight-norm names work. A native checkpoint can
coexist with ONNX exports. Native CTC adapters, custom code, quantized
weights, converted-only releases and incompatible or missing tokenizer data stop here.
Use `--check` for this step alone.

The output includes the checkpoint's top-level `LICENSE*`, `LICENCE*`, `COPYING*`
and `NOTICE*` files, matched without regard to case. If none are supplied and the
card declares Apache-2.0, MIT or CC-BY-4.0, `LICENSE` names the source repository
and revision and includes the standard license text.

The exporter builds static LiteRT operations with the repository's VoxCPM graph writer.
It stores convolution and dense weights directly in fp16 by default and retains float32
biases, normalization parameters and arithmetic. `--recipe float32` preserves weight
precision. `--recipe int8` uses symmetric per-output-channel weight quantization and
publishes graphs only on a full pass. The lock records sizes and SHA-256 hashes for
all graphs, parameters, runner and vocabulary. Replay compares the digest of their
deterministic inventory, `artifacts.json`. A replay with the default recipe skips the
comparison and has status `built`.

Sixteen seconds follows the earlier on-device speech transcription window and keeps a
short sentence together. The frontend is separate and each subsequent graph contains at
most eight encoder layers to limit graph size. The frontend folds positional weight
normalization once, masks padded features before the position convolution and computes
group moments over valid positions in rank four. Encoder attention uses a host-supplied
additive key mask. The config selects pre- or post-norm. The feature extractor's
`do_normalize` applies before right padding within each window. The host discards invalid
frames, advances by an integer number of strides and splices at the midpoint of a
two-second overlap. The reference sees the same windows without padding.

The blank is the model's CTC loss blank, `pad_token_id`. The host uses the tokenizer's
word delimiter when present. With no delimiter the alignment still tracks each word
from the supplied text and greedy output has no inferred spaces. Alignment normalizes
to NFC and splits on whitespace. For each character it tries the literal, lower and
upper case, then the same rule on its canonical decomposition. It omits unrepresentable
characters and empty words. Romanize before calling the runner when the vocabulary
requires Latin text. CTC Viterbi allows stays, advances and skips between unequal
nonblank tokens. It retains only target and blank log probabilities across windows
and recomputes blocks during traceback to avoid a full frame-by-state matrix.

## Comparison

The command launches the frozen project in `w2v_ctc_work/reference` for the original
Transformers CPU model, float32, and TorchAudio 2.8's published `forced_align`.
The FLEURS test Parquets use the revision and SHA-256 digests in
`asr/fleurs_test.json`. Recordings are ordered by sentence ID with ties in file order.
Unknown declared language codes stop conversion by name. The `multilingual` tag
is a marker. The script filter records languages whose scripts have no letters in
the vocabulary. Any one script suffices, such as kanji, katakana or hiragana for
Japanese. Select up to six remaining declared languages, preferring English,
Swahili, Hungarian, Turkish, Vietnamese and Indonesian, then following card order.
Only cards without specific language tags use those six as the candidate list.
Divide sixty recordings equally among the selected languages. The decision checks
the planned set and requires at least ten speech recordings per language and a
positive total of original characters across those recordings. Three successive
joins exceed the window.
Three seconds of digital silence checks empty-output agreement.

`check/comparison.json` records every clip, original and LiteRT text, counts, word
boundaries, limits and totals. A pass requires at least 99.5% identical frame labels
overall and 98% per clip, character edit distance at most 0.5% of original characters,
at least 98% equal word boundaries and 99.5% within one frame. On at least ten English
recordings, the two aligners using the original log probabilities must agree on 99%
of token frames, counting the union of their nonblank frames. When English is absent
from the selected languages, ten English clips are used solely for this independent
alignment test. A vocabulary that cannot supply these targets cannot pass. Silence must agree on
emptiness. A missing recording, invalid comparison or crash cannot pass.

## Device check

Build against LiteRT 2.4.1 source headers and the matching shared libraries.
The wrapper instruments the raw signature runner from `irodori_tts_work/phone/dit.cc`.
For Linux use `linux` as the build target. For Android set `ANDROID_NDK_HOME` to
the NDK for Linux and use arm64 libraries.

```sh
w2v_ctc_work/build.sh android "$LITERT_SOURCE" "$W2V_CTC_RUNNER_LIBS" "$BUILD"
export W2V_CTC_RUNNER="$BUILD/w2v"
w2v_ctc_work/phone_check.sh "$SERIAL" "$OUT" gpu fp16
```

Use a new private directory for `W2V_CTC_REMOTE_DIR`. It is removed on exit.
The first windows of the first five speech recordings and their unpadded desk
references are in `check/`. See `check/NOTICE.txt` for FLEURS attribution and
preprocessing. The lock's `checks` field binds `comparison.json`, `clip0.input.npz`
through `clip4.input.npz` and their `.reference.npy` files by size and SHA-256.
The script checks local copies, clip identities, distinct waveforms, masks and
frame counts before transfer. Each clip needs
99% frame agreement and 98% exact word boundaries. The JSON records delegation
counts, invocation seconds and peak resident KiB by clip and graph. Missing
measurements fail the check and the report names the clip, graph and fields.
The transport accepts `cpu` and `gpu`, and the matching `fp16`, `f32` or `int8` variant.
The script clears `check/phone_<variant>_<backend>.json` before checking prerequisites.
A replacement verdict records `runner`, `transport` and `cleanup` separately.
Exit codes are 0 for a pass, 1 for a failed check and 2 for missing or invalid inputs.

## Linux x86-64 CPU results

On 2026-12-19 the Ryzen 7 5800X CPU comparison exposed a difference between
the full-set gate and the stricter per-clip device check. With fp16 weights and
the earlier tanh GELU expansion, all three full comparisons passed. The Linux
stand-in found two failures on the third fixture. Repeating the five-fixture
CPU comparison with only the GELU operation changed gave these results.

| Model | Third fixture, exact boundaries with tanh | Third fixture, native GELU | All five, native GELU frame agreement |
|---|---:|---:|---:|
| SajayR/omniasr-ctc-300m-forced-aligner | 38/38 | 38/38 | 100% |
| 13fragments/xls-r-300m-forced-aligner | 36/38 | 38/38 | 100% |
| facebook/wav2vec2-base-960h | 37/38 | 38/38 | 100% |

The route therefore preserves exact GELU for checkpoints declaring `gelu`.
LiteRT 2.4.1 includes an [OpenCL GELU implementation](https://github.com/google-ai-edge/LiteRT/blob/v2.4.1/tflite/delegates/gpu/common/tasks/elementwise.cc).
No phone or GPU measurement is claimed.

The first aligner's pinned Transformers preprocessor sets `do_normalize=true`.
The card's raw-input instructions describe ONNX. The second model has
`do_normalize=false`, no word delimiter and a separate blank at zero even
though its tokenizer pad is one.

# Parler-TTS speech synthesis

Parler-TTS Mini v1.1 takes the words to speak and a separate voice description. The checked conversion builds five fixed-shape float32 LiteRT graphs and two tokenizers. The default decoder has 896 generated positions. After the nine-codebook delay, it can synthesize 887 frames (454,144 samples, 10.30 s at 44.1 kHz). An earlier EOS can shorten the output. Both source checkpoints default to 2,610 positions with sampling enabled. The checked route uses greedy decoding. [Checked command and CPU measurements](../README.md#parler-tts-mini)

## Use a local Indic Parler-TTS checkpoint

For an existing local copy of `ai4bharat/indic-parler-tts`, pass the directory with `--task parler-tts` and the full revision. The converter checks the SHA-256 of each of the seven inputs against the pinned release before loading the model. These are `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json` and `special_tokens_map.json`. Extra files in the directory are ignored.

The checkpoint includes the encoder and audio codec. Only the public Flan-T5 tokenizer needs a separate download. To prepare both environments and cache its four files ahead of an offline run, use the following commands from the repository root.

```sh
uv sync --frozen
uv sync --frozen --project parler_work/source
uv run --frozen python -c 'from huggingface_hub import hf_hub_download
from scripts.parler_route import DESCRIPTION_FILES, DESCRIPTION_MODEL, DESCRIPTION_REV
for name in DESCRIPTION_FILES:
    hf_hub_download(DESCRIPTION_MODEL, name, revision=DESCRIPTION_REV, token=False)'
```

```sh
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
uv run --frozen python scripts/convert.py /path/to/ckpt --task parler-tts \
  --revision 660bc53c64ae83150613264111708a0465211237
uv run --frozen python scripts/verify_lock.py out/indic-parler-tts/indic-parler-tts.lock.json
```

The lock records the upstream ID, revision and input hashes. Replay uses the original absolute directory. The five Indic checks cover English, Hindi and Tamil with the same decoder and delay pattern as Mini.

## Speak with the graphs

```sh
uv run python parler_work/speak.py out/parler-tts-mini-v1.1 \
  'Good morning.' 'A woman speaks clearly at a moderate pace.' --out morning.wav
```

The host writes a 44,100 Hz mono PCM16 WAV. The Flan-T5 tokenizer accepts up to 32 voice-description tokens including EOS. The checkpoint tokenizer accepts up to 64 spoken-text tokens.

| Graph | Inputs and outputs |
| --- | --- |
| `encoder-f32.tflite` | Encodes 32 description IDs and a validity mask into 32 × 1,024 hidden states and 24 layers of cross-attention keys and values. |
| `prompt-f32.tflite` | Looks up one prompt token and adds its positional embedding to produce a 1 × 1,024 decoder input. |
| `audio-f32.tflite` | Sums the embeddings of nine delayed audio codes and adds their shared positional embedding to produce a 1 × 1,024 decoder input. |
| `step-f32.tflite` | Takes an embedded position, masks, cached history and cross-attention keys and values. Returns the new keys and values and nine sets of 1,088 logits. |
| `dac.tflite` | Decodes a window of 87 aligned frames to 44,544 samples. Five validity masks preserve the boundary of a partial window. Each emitted frame contributes 512 samples. |

The host processes the prompt prefix once, keeps the description keys and values in the interpreter, and appends one column of self-attention keys and values after each step. The 64-position prompt allowance is separate from the 896 generated positions. After applying ordered EOS and undoing the codebook delay, the host decodes overlapping DAC windows. At internal boundaries it discards 16 frames of context on each side. This covers the input convolution (radius 3), each upsampling convolution (at most one neighboring input), the three dilated convolutions per stage (combined radius 39 at that stage’s scale), and the final convolution (radius 3 at sample resolution). Samples at the two actual ends retain the source padding.

For the original one-second export, append `--parler-max-length 96` to either converter command and choose a separate `--out` directory if keeping both. The lock records the selected length. The host reads the cache capacity from the step graph, including for earlier seven-file kits. Use matching prompt, audio and step graphs from one export.

## Reproduce the checks

The reference uses Parler 0.2.2 at `d108732cd57788ec86bc857d99a6cabd66663d68`, Transformers 4.46.1 and CPU PyTorch 2.6.0. Its own `generate(do_sample=False, max_length=896)` (96 for the short export) supplies the expected tokens and waveform. The five `check/pair-*.npz` files also contain tokenized inputs, encoder outputs and the top two greedy candidates and their margin. [Parler source](https://github.com/huggingface/parler-tts/tree/d108732cd57788ec86bc857d99a6cabd66663d68) · [Description tokenizer](https://huggingface.co/google/flan-t5-large/tree/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a)

The CPU check requires encoder maximum absolute error ≤ 1e-4 and same-token DAC maximum absolute error ≤ 1e-3. Missing and extra frames count as token disagreements. The 896-position check requires exact token equality for each sentence. The historical 96-position check also accepts a single source runner-up when lengths match and the source top-two margin is below 1e-4. Each independently generated clip must have mean log-mel distance below 1e-4. The metric zero-extends the shorter waveform, takes a 1,024-sample periodic Hann window with hop 256, then averages absolute natural-log power differences across 80 triangular mel bands with power floor 1e-6.

`check/compare.json` holds the five per-pair measurements and static operator analysis for each graph. The lock records the pinned inputs, source environment, converter scripts, toolchain and SHA-256 of every shipped artifact. Rebuild and compare all seven files with the following command.

```sh
uv run python scripts/verify_lock.py out/parler-tts-mini-v1.1/parler-tts-mini-v1.1.lock.json
```

## Host measurements

Intel Xeon Platinum 8488C, Linux x86-64, four CPU threads, 2026-12-15. LiteRT used ai-edge-litert 2.2.0 with XNNPACK. The two source checkpoints and independent LiteRT rollouts used the five original text/description pairs for each model. Source and LiteRT PCM16 WAVs were separately resampled from 44.1 kHz to 16 kHz and transcribed on CPU with one beam, greedy decoding, and no text prompt. English used Whisper small.en at `e8727524f962ee844a7319d92be39ac1bd25655a`. Hindi and Tamil used Whisper large-v3-turbo at `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` with the known language. Error counts compare each transcript with the input sentence after case folding, NFC normalization, punctuation removal and whitespace normalization. The Hindi and Tamil CER counts Unicode code points including internal spaces and combining marks. [English recognizer](https://huggingface.co/openai/whisper-small.en/tree/e8727524f962ee844a7319d92be39ac1bd25655a) · [Multilingual recognizer](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9)

| Model | Prompt | Matching / compared codes | Source / LiteRT seconds | Metric | Source edits / units | LiteRT edits / units | LiteRT vs source transcript |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Mini | Good morning. | 7,983 / 7,983 | 10.298 / 10.298 | WER | 0 / 2 | 0 / 2 | 0 / 2 |
| Mini | The rain has stopped. | 7,983 / 7,983 | 10.298 / 10.298 | WER | 4 / 4 | 4 / 4 | 0 / 2 |
| Mini | Where is the station? | 7,983 / 7,983 | 10.298 / 10.298 | WER | 0 / 4 | 0 / 4 | 0 / 4 |
| Mini | Please take a seat. | 7,983 / 7,983 | 10.298 / 10.298 | WER | 3 / 4 | 3 / 4 | 0 / 1 |
| Mini | See you tomorrow. | 7,641 / 7,641 | 9.857 / 9.857 | WER | 3 / 3 | 3 / 3 | 0 / 1 |
| Indic | Good morning. | 7,983 / 7,983 | 10.298 / 10.298 | WER | 2 / 2 | 2 / 2 | 0 / 1 |
| Indic | आज मौसम अच्छा है। | 7,983 / 7,983 | 10.298 / 10.298 | CER | 15 / 16 | 15 / 16 | 0 / 3 |
| Indic | வணக்கம். | 7,983 / 7,983 | 10.298 / 10.298 | CER | 11 / 7 | 11 / 7 | 0 / 16 |
| Indic | फिर मिलेंगे। | 7,983 / 7,983 | 10.298 / 10.298 | CER | 10 / 11 | 10 / 11 | 0 / 3 |
| Indic | நாளை சந்திப்போம். | 7,983 / 7,983 | 10.298 / 10.298 | CER | 13 / 16 | 13 / 16 | 0 / 6 |

Nine utterances reached the 895-step generation limit. Mini’s “See you tomorrow.” stopped after 858 steps, yielding 849 aligned frames. Every code matched at each length, with no tie exception. All ten pairs passed the existing encoder, DAC and log-mel thresholds. Whisper recovered “Good morning.” and “Where is the station?” from Mini. Several other greedy source clips contain silence, held sounds, or incomplete words. The three quietest Indic source outputs (pairs 1–3) had RMS levels between −79.2 and −78.3 dBFS. Whisper transcripts on those clips are unreliable.

Each RTF is total synthesis wall time divided by total audio duration across the five pairs. The measurements include tokenization, description encoding, autoregressive generation and DAC decoding. Each engine ran separately on logical CPUs 0–3 after one untimed warm-up of the first pair. Peak RSS includes model initialization and warm-up.

| Model | Positions | Engine | RTF | Peak RSS (GiB) |
| --- | ---: | --- | ---: | ---: |
| Mini | 96 | LiteRT | 4.995 | 6.510 |
| Mini | 896 | Source | 4.845 | 5.376 |
| Mini | 896 | LiteRT | 5.527 | 6.676 |
| Indic | 896 | Source | 5.586 | 5.103 |
| Indic | 896 | LiteRT | 5.630 | 6.683 |

The seven Mini kit files total 3,703,213,956 bytes at 896 positions and 3,696,660,356 bytes at 96. The two embedding graphs each grow by 3.125 MiB. The step graph changes its input and attention shapes and retains the same serialized size. The DAC and encoder are byte-identical between profiles. All five 96-position graphs also match a rebuild with the original exporter at `ce53482`. The 48 self-attention K/V input arrays occupy 179.8125 MiB (959 history slots) or 29.8125 MiB (159 slots). The current token occupies the final attention column. Two cache-warm build-only converter runs took 19.94 s and 17.96 s respectively, including source hash verification, export and output hashing. Their peak process RSS was 6.089 GiB and 6.090 GiB on the shared host.

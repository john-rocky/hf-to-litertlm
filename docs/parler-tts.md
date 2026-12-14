# Parler-TTS speech synthesis

Parler-TTS Mini v1.1 takes the words to speak and a separate voice description. The checked conversion builds five fixed-shape float32 LiteRT graphs and two tokenizers. Its 96-position decoder produces up to 87 audio frames, about one second of speech. Longer utterances can end mid-word. [Checked command and CPU measurements](../README.md#parler-tts-mini)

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
| `dac.tflite` | Looks up nine vectors of 87 codebook IDs and synthesizes 44,544 waveform samples. Five validity masks preserve convolution boundaries after early EOS. The host keeps 512 samples per real frame. |

The host processes the prompt prefix, then feeds each greedy prediction into the next decoder step. It applies the source codebook delay pattern and ordered EOS rule before passing the aligned codes to DAC.

## Reproduce the checks

The reference uses Parler 0.2.2 at `d108732cd57788ec86bc857d99a6cabd66663d68`, Transformers 4.46.1 and CPU PyTorch 2.6.0. Its own `generate(do_sample=False, max_length=96)` supplies the expected tokens and waveform. The five `check/pair-*.npz` files also contain tokenized inputs, encoder outputs and the top two greedy candidates and their margin. [Parler source](https://github.com/huggingface/parler-tts/tree/d108732cd57788ec86bc857d99a6cabd66663d68) · [Description tokenizer](https://huggingface.co/google/flan-t5-large/tree/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a)

The CPU check requires encoder maximum absolute error ≤ 1e-4 and same-token DAC maximum absolute error ≤ 1e-3. Missing and extra frames count as token disagreements. One difference can pass only for equal lengths when the decoder picks the source runner-up with a top-two margin below 1e-4. Each independently generated clip must have mean log-mel distance below 1e-4. The metric zero-extends the shorter waveform, takes a 1,024-sample periodic Hann window with hop 256, then averages absolute natural-log power differences across 80 triangular mel bands with power floor 1e-6.

`check/compare.json` holds the five per-pair measurements and static operator analysis for each graph. The lock records the pinned inputs, source environment, converter scripts, toolchain and SHA-256 of every shipped artifact. Rebuild and compare all seven files with the following command.

```sh
uv run python scripts/verify_lock.py out/parler-tts-mini-v1.1/parler-tts-mini-v1.1.lock.json
```

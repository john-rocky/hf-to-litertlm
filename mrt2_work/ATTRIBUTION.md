# Magenta RealTime 2 credits

Magenta RealTime 2, Copyright 2026 Google LLC. The SpectroStream encoder, residual quantizer, decoder and Depthformer music generator have been converted to LiteRT. The generator uses explicit streaming state and greedy decoding. The float32 and float16-weight exports compute in float32. The MusicCoCa graphs and SentencePiece model are distributed as supplied. The model weights are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The pinned model card accompanies the weights as MODEL-CARD.md and includes Google's Terms of Use. [Original model and weights](https://huggingface.co/google/magenta-realtime-2/tree/696c73aabc7e667da01503ed99fa93be70a3b97e)

The source implementation is licensed under Apache License 2.0. [Pinned source](https://github.com/magenta/magenta-realtime/tree/2adbefaa4d312f8f795deb201d239560e58370eb)

The four audio excerpts cover seconds 1–5 of the recordings identified in fixture-sources.json. They have been cropped and resampled for comparison. Each decoded comparison WAV is a lossy SpectroStream reconstruction of its excerpt. Garth Comira narrates the LibriSpeech excerpt (CC BY 4.0). Kevin MacLeod recorded Vibe Ace and Dance of the Sugar Plum Fairy (CC BY 3.0). Chris Gabriele, National Park Service, recorded the Glacier Bay humpback song (public domain).

# INNO enrollment attribution

Remsky's [kokoro-inno-clone-tuner](https://huggingface.co/remsky/kokoro-inno-clone-tuner/tree/af949e191a0c714653fbc5ded51045aa4d83bf7a) supplies the enrollment weights. The LiteRT conversion changes graph layout, folds batch normalization into convolutions and represents the weights in float32.

`speaker.tflite` contains the converted `enc.*` speaker weights. They are licensed under [CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/). The encoder uses the [WeSpeaker ResNet34](https://github.com/wenet-e2e/wespeaker), initialized from the [VoxCeleb-trained ResNet34-LM weights](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) (CC BY 4.0), and distilled from Microsoft's [UniSpeech-SAT-sv](https://huggingface.co/microsoft/unispeech-sat-base-plus-sv). [Upstream licensing and credits](https://huggingface.co/remsky/kokoro-inno-clone-tuner/blob/af949e191a0c714653fbc5ded51045aa4d83bf7a/README.md#licenses-and-credits)

`style_head.tflite` and the enrollment tables contain the Apache-2.0 adapter weights. The [INNO host code](https://github.com/remsky/inno-kokoro/tree/099eb0460438bbb31ad547758723333942b88b6f) is Apache-2.0. [Adapter license](https://huggingface.co/remsky/kokoro-inno-clone-tuner/blob/af949e191a0c714653fbc5ded51045aa4d83bf7a/LICENSE)

"""Fixed graph sizes and source comparison inputs."""
DESCRIPTION_LENGTH = 32
PROMPT_LIMIT = 64
SHORT_LENGTH = 96
MAX_LENGTH = 896
CODEBOOKS = 9
CODEBOOK_SIZE = 1024
EOS = CODEBOOK_SIZE
BOS = EOS + 1
WIDTH = 1024
LAYERS = 24
DAC_FRAMES = SHORT_LENGTH - CODEBOOKS
# Each window carries both convolution boundaries. Only its interior is emitted.
DAC_CONTEXT = 16
HOP = 512
SAMPLE_RATE = 44100
PINS = {
    "ai4bharat/indic-parler-tts": "660bc53c64ae83150613264111708a0465211237",
    "parler-tts/parler-tts-mini-v1.1": "fbb2dd281092c5b414ef29cf9d8895f386f1feef",
}
DESCRIPTION_MODEL = "google/flan-t5-large"
DESCRIPTION_REV = "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"
SOURCE_COMMIT = "d108732cd57788ec86bc857d99a6cabd66663d68"
DESCRIPTIONS = (
    "A woman speaks clearly at a moderate pace.",
    "A man speaks slowly in a quiet room.",
    "A woman reads aloud in a bright, expressive voice.",
    "A man with a low voice speaks close to the microphone.",
    "A woman speaks softly with little background noise.",
)
PROMPTS = {
    "parler-tts-mini-v1.1": ("Good morning.", "The rain has stopped.", "Where is the station?",
                             "Please take a seat.", "See you tomorrow."),
    "indic-parler-tts": ("Good morning.", "आज मौसम अच्छा है।", "வணக்கம்.",
                         "फिर मिलेंगे।", "நாளை சந்திப்போம்."),
}


def pairs(model):
    return list(zip(PROMPTS[model.split("/")[-1]], DESCRIPTIONS, strict=True))

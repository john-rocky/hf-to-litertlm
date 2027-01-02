"""Both tokenizers pass ordinary spans straight to SentencePiece. Their first-space options affect decoding."""
import re

from .errors import Refused

SECOND = "InternLM2Tokenizer"
THIRD = "InternLM3Tokenizer"
FAST = "tokenization_internlm2_fast.InternLM2TokenizerFast"
CLASSES = SECOND, THIRD, SECOND + "Fast"
RESERVED = re.compile(r"\[UNUSED_TOKEN_\d+\]")


def add_bos(settings):
    """InternVL often leaves this at the tokenizer class default."""
    return settings.get("add_bos_token", True if settings.get("tokenizer_class") in CLASSES else None)


def fast_second(settings):
    pair = (settings.get("auto_map") or {}).get("AutoTokenizer", [None, None])
    return settings["tokenizer_class"] == SECOND + "Fast" or pair[1] == FAST


def check(settings):
    name = settings["tokenizer_class"]
    slow = "tokenization_internlm3." + THIRD if name == THIRD else "tokenization_internlm2." + SECOND
    mapping = settings.get("auto_map")
    if mapping is not None and mapping != {"AutoTokenizer": [slow, None]} and not (
            name != THIRD and mapping == {"AutoTokenizer": [slow, FAST]}):
        raise Refused(f"Check auto_map for {name} in tokenizer_config.json.")
    allowed = """tokenizer_class auto_map model_max_length padding_side truncation_side chat_template
                 add_bos_token add_eos_token added_tokens_decoder additional_special_tokens
                 unk_token bos_token eos_token pad_token sp_model_kwargs clean_up_tokenization_spaces
                 spaces_between_special_tokens spaces_for_interleaved_special_tokens extra_special_tokens
                 split_special_tokens decode_with_prefix_space use_default_system_prompt add_prefix_space""".split()
    if extra := settings.keys() - set(allowed):
        raise Refused(f"The InternLM tokenizer cannot reproduce {min(extra)}.")
    for key in ("spaces_for_interleaved_special_tokens", "use_default_system_prompt", "decode_with_prefix_space"):
        if settings.get(key, False) is not False:
            raise Refused(f"Turn off {key} for the InternLM tokenizer.")
    if name != THIRD and "add_prefix_space" in settings:
        raise Refused("Leave add_prefix_space to tokenizer.model for InternLM2.")
    if settings.get("add_eos_token") is True:
        raise Refused("Turn off add_eos_token for InternLM prompts.")


def prepare(settings, pieces, trainer, normal, notes=None):
    """Use the tokenizer's names for reserved rows before building the BPE merges."""
    fast = fast_second(settings)
    if fast:
        if trainer.get(3, 1) != 2:
            raise Refused("InternLM2TokenizerFast needs a BPE tokenizer.model.")
        # The fast normalizer only prepends the model's dummy and replaces literal spaces.
        normal = {3: normal.get(3, True), 4: False}
    for index, entry in (settings.get("added_tokens_decoder") or {}).items():
        i = int(index)
        if 3 <= i < len(pieces) and entry["content"] != pieces[i][0]:
            # The slow classes still encode ordinary pieces under their original names.
            kind = pieces[i][2]
            reserved = kind == 3 or kind == 4 and RESERVED.fullmatch(pieces[i][0])
            if not entry.get("special") or kind in (2, 6) or not fast and not reserved:
                raise Refused(f"Check added_tokens_decoder against SentencePiece row {i}.")
            if not fast and kind == 4 and notes is not None:
                notes.append(f"Token {i} now reads {entry['content']!r}. The file cannot also read {pieces[i][0]!r} as that token.")
            pieces[i] = entry["content"], pieces[i][1], 3
    if len(set(word for word, _, _ in pieces)) != len(pieces):
        raise Refused("The added_tokens_decoder gives two SentencePiece rows the same name.")
    return normal


def decoder(settings, steps):
    if settings["tokenizer_class"] == THIRD and settings.get("add_prefix_space", True):
        # A space from a byte must survive. Metaspace drops every ▁ in the first piece, so leave it only the leading one.
        if any(step["type"] == "ByteFallback" for step in steps):
            steps[:1] = [dict(type="Replace", pattern=dict(Regex="(?!^)▁"), content=" "),
                         dict(type="Metaspace", replacement="▁", prepend_scheme="first", split=False)]
        else:
            steps.append(dict(type="Strip", content=" ", start=1, stop=0))
    if settings["tokenizer_class"] == SECOND and not fast_second(settings):
        # The slow class calls clean_up_tokenization even with clean_up_tokenization_spaces off.
        for word in (".", "?", "!", ",", "' ", "n't", "'m", "'s", "'ve", "'re"):
            steps.append(dict(type="Replace", pattern=dict(String=" " + word), content=word.rstrip()))

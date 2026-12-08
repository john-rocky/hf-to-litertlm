"""Host-side text preparation for fixed-length embedding engines."""


def require_prefix(text, prefix):
    if not text.startswith(prefix):
        raise ValueError(f"missing required prefix {prefix!r}")
    return text


def engine_text_parts(text, tokenizer, limit):
    """Text segments for one engine invocation when tokenizer.json caps each segment.

    tokenizer is a tokenizers.Tokenizer with truncation disabled for the boundary
    check. The engine still tokenizes every string and inserts BOS/EOS once.
    """
    if tokenizer.truncation is not None:
        raise ValueError("call no_truncation() before splitting text")
    if tokenizer.padding is not None:
        raise ValueError("call no_padding() before splitting text")
    if limit is not None and limit <= 0:
        raise ValueError("tokenizer segment limit must be positive")
    if limit is None:
        return text
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if len(encoded.ids) <= limit:
        return text
    # A character boundary can split a byte-level token or change its leading
    # space. Accept only cuts that preserve the entire untruncated ID stream.
    for cut in sorted({p for span in encoded.offsets[:limit + 1] for p in span}, reverse=True):
        if cut <= 0 or cut >= len(text):
            continue
        left, right = text[:cut], text[cut:]
        ids = tokenizer.encode(left, add_special_tokens=False).ids
        if 0 < len(ids) <= limit and ids == encoded.ids[:len(ids)]:
            if tokenizer.encode(right, add_special_tokens=False).ids == encoded.ids[len(ids):]:
                tail = engine_text_parts(right, tokenizer, limit)
                return [left, tail] if isinstance(tail, str) else [left, *tail]
    raise ValueError("no lossless text boundary within the bundled tokenizer limit")

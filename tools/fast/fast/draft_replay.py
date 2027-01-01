"""Replay the accepted text with the plain decoder to resolve close calls."""
import json

import numpy as np

from . import draft_experts
from .check_file import File
from .check_stopped import NotFinished
from .container import Container
from .passes import needs_ynnpack


def scores_behind(old, tokens, first, threads):
    """What the plain decoder expects behind tokens[first] and behind each token after it, a row of scores for each. It takes the verified language weights and expands only
    strips of each matrix."""
    from concurrent.futures import ThreadPoolExecutor

    from .draft_range import Product
    from .pass_file import Language
    from .read_lm import read
    from .reading import numbers_of
    from .reference import before_a_text, decoder
    from .stored import StoredFilter, StoredRow

    description = next((s.items["inkling2_loop"] for s in Container(old).sections if "inkling2_loop" in s.items), None)
    if description is not None:
        from .inkling_stored import decoder as inkling
        from .record import Config
        c = Config.from_dict(json.loads(description))
        if any(not 0 <= t < c.vocab for t in tokens):
            raise NotFinished("The trace contains a token outside the vocabulary. Check the tokenizer.")
        return inkling(old, c).run(tokens)[first:]
    language = Language(File(old)) if needs_ynnpack(old) else read(old, for_draft=True)
    c, n = language.config, len(tokens)
    if "embed" not in language.matrices:
        from .embedder import table_of
        language.matrices["embed"] = table_of(language.container, c)
    if any(not 0 <= t < c.vocab for t in tokens):
        raise NotFinished("The trace contains a token outside the vocabulary. Check the tokenizer.")
    places = np.arange(n)
    empty = lambda *_: np.zeros((c.kv_heads, n, c.head_dim), "f4")
    with ThreadPoolExecutor(threads) as pool, np.errstate(over="ignore"):
        def weight(name):
            m = language.matrices[name]
            if isinstance(m, StoredFilter):
                channels = np.frombuffer(m.scales(0, 1), "<f4")
                return (np.frombuffer(m.codes(0, 1), "i1").reshape(4, -1) * channels).ravel()
            if isinstance(m, StoredRow) or name.endswith(".fade"):
                return numbers_of(m, 0, 1)[0]
            if name in ("cos", "sin"):
                return numbers_of(m, 0, n)
            return Product(m, pool=pool)

        weight = draft_experts.reader(language, weight, pool)
        steps = decoder(c, weight, weight("embed").take(tokens), places, places, np.tri(n, dtype="?"), empty, empty,
                        history=before_a_text(c), last_only=n - first, between_norm="between_norm" if "between_norm" in language.matrices else "norm")
        for last in steps:
            pass
        return last

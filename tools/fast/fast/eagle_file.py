"""Recognize an EAGLE 3 file and repeat its graph proof without a download."""
import json
import sys

import numpy as np

from .drafted import CHECKS
from .errors import Refused
from .given import opened


def details(d):
    more = dict(norm_before_fc="over all three states" if d.even == "whole" else "over each state") if d.even else {}
    if d.windows[0]:
        more["window"] = d.windows[0]
    return dict(bits=d.bits, norm_before_residual=d.norm_before_residual, norm_output=d.norm_output,
                first_position=d.position, embedding="own" if d.has_table else "target") | more


def note(d):
    c = d.config
    settings = dict(architectures=["LlamaForCausalLMEagle3"], num_hidden_layers=1, hidden_size=c.hidden, head_dim=c.head_dim,
                    num_attention_heads=c.heads, num_key_value_heads=c.kv_heads, vocab_size=c.vocab, intermediate_size=c.ffn,
                    rope_theta=c.theta, rms_norm_eps=c.norm_eps, target_layer_ids=d.taps, draft_vocab_size=d.short,
                    norm_before_residual=d.norm_before_residual, norm_output=d.norm_output, has_embed_tokens=d.has_table,
                    draft_bits=d.bits, eagle_position="token" if d.position else "state")
    if d.even:
        settings["norm_before_fc" if d.even == "whole" else "fc_norm"] = True
    if d.windows[0]:
        settings |= dict(layer_types=["sliding_attention"], sliding_window=d.windows[0], use_sliding_window=True)
    if d.rope:
        settings["rope_parameters"] = dict(d.rope)
    return json.dumps([settings, d.table_scale, d.back, d.state, d.inner], separators=(",", ":"))


def read(model, language=None):
    from dataclasses import replace
    from . import draft_settings, drafter

    try:
        text = next(s.items["eagle3"] for s in model.sections if "eagle3" in s.items)
        raw, scale, back, state, inner = draft_settings.parse(text)
        if (not isinstance(raw, dict) or type(back) is not bool or not draft_settings.positive_float(scale)
                or type(state) is not int or type(inner) is not int or raw["draft_bits"] not in (4, 8)):
            raise ValueError
        d = drafter.configured(draft_settings.read(raw, language), language)
        d = replace(d, table_scale=scale, back=back, state=state, inner=inner)
        if note(d) != text:
            raise ValueError
        return d
    except (StopIteration, KeyError, TypeError, ValueError, RecursionError):
        raise Refused("The EAGLE 3 layer settings are missing or invalid. Rebuild the file from its base.") from None


def description(model, file, n, words):
    d = read(model)
    if not 1 <= n <= d.most or words not in [f"eagle3 {n} {check}" for check in CHECKS]:
        raise Refused("The EAGLE 3 note disagrees with verify.")
    graph = file.decoder.subgraph("verify")
    if not any(t.name == b"d0.hidden_norm" for t in graph.tensors):
        raise Refused("The EAGLE 3 file lacks the draft hidden norm.")
    return dict(taken=True, changed=False, drafts=dict(kind=d.kind, for_each_pass=n, check=words.split()[-1],
                reads_layers=list(d.taps), tokens_known=d.short, **details(d)), context=opened(file.decoder.slots()), gpu_only=file.only_on_a_gpu)


def packed(new, d):
    from .check_conditions import _open
    from .reading import numbers_of
    from .rotation import OF_DRAFTS
    from .stored import StoredMatrix, StoredRow

    graph = _open(new).signature("verify").graph
    matrices = {}
    for t in graph.tensors:
        if t.name.startswith(("draft.", "d0.")) and t.name != OF_DRAFTS and t.place and not t.name.endswith("_scales"):
            row = t.name.endswith("_norm")
            m = matrices[t.name] = (StoredRow if row else StoredMatrix)(graph, t)
            if not row and m.bits != (8 if t.name in ("draft.names", "draft.unturn") else d.bits):
                raise Refused(f"The precision of {t.name} disagrees with the EAGLE 3 settings.")
    if "draft.names" not in matrices:
        raise Refused("Missing EAGLE 3 token table.")
    names = numbers_of(matrices["draft.names"], 0, d.short)
    ids = names @ [16384, 32, 512, 1]
    if (not np.array_equal(names, names.astype(int)) or (names < 0).any() or (names[:, 2:] >= 32).any()
            or (names[:, 1] >= 16).any() or (ids >= d.config.vocab).any() or len(np.unique(ids)) != d.short):
        raise Refused("The EAGLE 3 draft tokens must be distinct target IDs.")
    return matrices


def lines(new, args, box):
    from . import check_drafts, drafting, draft_samples, small_table
    from .check_file import Line

    box.check_hashes()
    both = drafting.Both(args, None, packed=box, out=sys.stderr)
    language = both.plan.old
    both.matrices = language.matrices | packed(new, both.drafter)
    both.prove()
    yield "proof", Line(True, f"EAGLE 3 passed the decoder and draft proof, largest difference {both.worst:.1e}. The draft numbers and its token list are those of this file: only draft compares them with the checkpoint")
    both.range = dict(state=both.drafter.state, norms=both.drafter.norms)
    both.tokens = dict(zip(draft_samples.TEXTS, small_table.tokenize(language, list(draft_samples.TEXTS.values())), strict=True))
    yield from check_drafts.lines(both, str(new.path), args)

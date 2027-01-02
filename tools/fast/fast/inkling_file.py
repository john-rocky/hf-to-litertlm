"""Plan the text file and describe each visit's six state buffers."""
import json

import numpy as np

from .condition import Row
from .errors import Refused
from .given import opened
from .inkling_graph import query_scale, tap_order


def options(a):
    from .forms import version, wanted
    if a.runtime and version(wanted(a.runtime)) < version("0.21.0"):
        raise Refused("Inkling needs LiteRT-LM 0.21.0 or later.")
    if getattr(a, "pictures", False) or a.media:
        raise Refused("Inkling writes text only. Omit --pictures and --media.")
    if a.form or a.layers_from or a.long_outputs or getattr(a, "kv_cache", None):
        raise Refused("Inkling uses a fixed graph and floating point caches. Omit --form, --layers-from, --long-outputs and --kv-cache.")
    if a.rounding != "plain" or a.scales != "32" or a.output_scales or a.spread:
        raise Refused("Use plain rounding with the default scales for Inkling.")


def plan(own, a, names):
    from . import open_length
    from .decoder import write_graph
    from .prompt_lengths import COUNTED, check, of_a_new_file

    options(a)
    if names:
        raise Refused("Use the original graph for Inkling.")
    own.oldest_runtime = "0.21.0"
    c = own.config
    own.form = {part: {"decoder": "inkling"} for part in ("decode", "prompt")}
    own.reasons = ["Each visit has its own keys, values and convolution histories."]
    own.notes.append(f"The {c.passes} passes through layers {c.first} to {c.end-1} give {len(c.order)} visits in all.")
    if c.output < c.vocab:
        own.notes.append(f"The input table has {c.vocab:,} rows. Only the first {c.output:,} tokens have output scores.")
    if c.window < opened(c.cache):
        size = len(c.order) * 2 * opened(c.cache) * c.kv_heads * c.head_dim * 4
        own.notes.append(f"Keys and values take {size / 2**20:,.1f} MiB. Sliding layers mask the older slots of a full cache.")
    if a.bits == 4 and not a.no_test and not a.no_sums:
        own.notes.append("The short sums check does not support Inkling. The runtime still checks prompts and answers.")
        a.no_sums = True
    own.lengths = a.prompt_lengths or of_a_new_file(c, (128, 16))
    check(own.lengths, c)
    if max(own.lengths) > COUNTED:
        raise Refused(f"Use at most {COUNTED} tokens per graph so the convolution counts are exact.")
    own.config, own.graph = open_length.written(c, lambda c: write_graph(c, lengths=own.lengths))


def states(c):
    from .metadata import ExecutorMetadata, StateBuffer, cache_of

    meta = ExecutorMetadata()
    meta.llm_executor_metadata.max_history_size = 0
    for j in range(len(c.order)):
        cache_of(meta, j, c)
        for k in range(4):
            port = f"kv_cache_c_{j}_{k}"
            meta.llm_executor_metadata.state_buffers.add(
                prefill_input_name=port, prefill_output_name=port, decode_input_name=port, decode_output_name=port,
                type=StateBuffer.TYPE_LINEAR_ATTENTION)
    return meta


class Constant(Row):
    """The graph may distribute a vector over several axes."""
    inkling = True


def constants(original):
    c = original.config
    return {name: Constant(tap_order(name, np.frombuffer(w.codes(0, 1), "<f4")) * query_scale(c, name))
            for name, w in original.vectors.items()}


def settings(c):
    return json.dumps(c.as_dict(), separators=(",", ":"), sort_keys=True)

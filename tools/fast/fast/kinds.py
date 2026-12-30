"""Models of another kind, told by the parts of the file and the ports of the decoder, before anything is read from the graph.

Each gets one sentence that says what the file is, so that nobody looks for a fault where there is none."""
import re

from .errors import Refused

DECODER = "decode"
PLAIN = re.compile(r"(tokens|embeddings|input_pos|mask|param_tensor|kv_cache_([kv]|[lm]?[cr])_\d+)$")
RESULTS = re.compile(r"(logits|kv_cache_([kv]|[lm]?[cr])_\d+)$")
OTHERS = (  # what a port of this name says about the model
    (r"kv_cache_(?![kv]_)", "keeps other states than keys and values from token to token ({}), so not every layer is a plain attention layer"),
    (r"per_layer_embeddings$", "reads vectors of the token in every layer ({}), not only in front of the first one"),
    (r"(local_mask|mask_local)$", "has layers that see only a window of the last tokens ({})"),
    (r"(pos_emb_|mask_global)", "gets its rotation and its masks from another graph of the file ({}), as files for an NPU do"),
    (r"(activations|hidden)$", "hands out its last hidden state ({}) for another graph of the file"),
    (r"(args|output)_\d+$", "is not one that this runtime drives token by token ({})"),
)


def section_names(sections):
    return ", ".join(dict.fromkeys(s.model_type.removeprefix("tf_lite_") or "one without a name" for s in sections))


def no_decoder(sections):
    """The refusal for a file in which no model can be called as `decode`."""
    models = [s for s in sections if s.kind == "TFLiteModel"]
    if any("artisan" in s.model_type for s in models):
        return Refused("The decoder of this file is a list of weights without a graph (tf_lite_artisan_text_decoder): the runtime brings a graph of its own for it, so there is none to rewrite.")
    if not models:
        return Refused("The file holds no model.")
    if any(s.model_type.endswith("prefill_decode") for s in models):
        return Refused("The decoder of this file has no graph of the name `decode`.")
    return Refused(f"The file has no decoder that litert-lm would open: its models are {section_names(models)}, for another program, such as one for speech.")


def check_notes(sections):
    """Raises Refused where the runtime has no notes about the model: it does not open such a file, so a new one could not be tested."""
    if not any(s.kind == "LlmMetadataProto" for s in sections):
        raise Refused("The file has no notes about the model (LlmMetadata), without which litert-lm does not open it. It is made for another program.")


def compiled(model):
    """The refusal for a graph that was compiled for a chip, else None."""
    if "custom operator DISPATCH_OP" in model.codes:
        return Refused("The decoder of this file is compiled for one kind of chip (its graph is a DISPATCH_OP), so nothing in it can be rewritten. Take a file of the same model that is not made for a chip.")
    return None


def check_signatures(names):
    """The lengths of the prompt graphs, in the order of the file."""
    lengths = []
    for name in names:
        if m := re.match(r"prefill_(\d+)$", name):
            lengths.append(int(m[1]))
        elif name == "verify":
            raise Refused("The decoder can also check several guessed tokens at once (verify), for the drafter in this file; the new graph would not have this. "
                          "If this tool put the drafter in, work on the file from before.")
        elif name != DECODER:
            raise Refused(f"The decoder can also be called as {name}, which the new graph would not have.")
    if not lengths:
        raise Refused("The decoder has no graph that reads a prompt.")
    return lengths


def check_ports(signature):
    """Raises Refused where a graph has other inputs or results than a plain decoder."""
    for ports, known, word in ((signature.inputs, PLAIN, "takes the input"), (signature.outputs, RESULTS, "gives the result")):
        strange = [name for name in ports if not known.match(name)]
        for pattern, text in OTHERS:  # the first kind that fits any of them says the most
            if found := [name for name in strange if re.match(pattern, name)]:
                raise Refused(f"The decoder {text.format(sorted(found)[0])}; this tool writes only plain decoders.")
        if strange:
            raise Refused(f"The decoder {word} {strange[0]}, which this tool does not know.")
    inputs = set(signature.inputs)
    if ("tokens" in inputs) == ("embeddings" in inputs) or not {"input_pos", "mask"} <= inputs:
        raise Refused("The decoder does not take tokens or their vectors, positions and a mask.")

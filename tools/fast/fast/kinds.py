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


def unrolled(ports, tensors):
    """Recognize the separate recurrent layouts by both state ports and projections."""
    if not any(name.startswith("kv_cache_r_") for name in ports):
        return None
    names = set(tensors)
    if {"bigram", "trigram"} <= names:
        return "Kestrel" if "factor0" in names else "KLM"
    for name in names:
        layer, _, role = name.partition(".")
        if f"kv_cache_r_{layer}" in ports:
            if role == "beta_bias":
                return "TinyNX"
            if role == "forget" and f"{layer}.output_gate" in names:
                return "Bailing"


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
        if "kv_cache_r_seen" in strange:
            raise Refused("The decoder carries a position counter (kv_cache_r_seen) between calls. Keep the original file or use a decoder that takes positions as input.")
        if "hidden" in strange and ports is signature.outputs:
            raise Refused("The decoder hands out its last hidden state (hidden) for another graph. Keep the original file or use a text decoder with logits and caches alone.")
        for pattern, text in OTHERS:  # the first kind that fits any of them says the most
            if found := [name for name in strange if re.match(pattern, name)]:
                raise Refused(f"The decoder {text.format(sorted(found)[0])}; this tool writes only plain decoders.")
        if strange:
            raise Refused(f"The decoder {word} {strange[0]}, which this tool does not know.")
    inputs = set(signature.inputs)
    if ("tokens" in inputs) == ("embeddings" in inputs) or not {"input_pos", "mask"} <= inputs:
        raise Refused("The decoder does not take tokens or their vectors, positions and a mask.")


def decoder_ports(model, container):
    """The runtime binds every declared result but takes only logits and named states from a plain decoder."""
    if len([s for s in container.sections if s.kind == "TFLiteModel"]) == 1:
        model.router_scores = not any(b"unnamed_output_" in bytes(container.data(s))
                                      for s in container.sections if s.kind == "ExecutorMetadataProto")
    return model.signature("decode")


def omit_scores(call):
    """Drop only unused TOPK values. The chosen indices and the entire router stay in the proof."""
    graph = call.graph
    extra = {n: t for n, t in call.outputs.items() if re.fullmatch(r"unnamed_output_[0-9]+", n)}
    if not extra or not any(o.kind == "custom operator moe" for o in graph.operators):
        return
    used = {x for o in graph.operators for x in o.inputs} | set(graph.inputs)
    scores = {o.outputs[0] for o in graph.operators if o.kind == "TOPK_V2" and len(o.outputs) == 2
              and o.outputs[1] in used and o.outputs[0] not in used and o.outputs[0].type == "FLOAT32"}
    # A model can open the same signature again during the proof.
    if not hasattr(graph, "score_results"):
        graph.score_results = {t for t in scores if graph.outputs.count(t) == 1 and not t.place}
    for name, result in extra.items():
        if result in graph.score_results and list(call.outputs.values()).count(result) == 1:
            del call.outputs[name]
            if result in graph.outputs:
                graph.outputs.remove(result)

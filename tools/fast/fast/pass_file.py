"""Read a looped file for draft. The writer's names suggest the sizes. Rebuild the
whole old graph to check them, including all visits and the CPU bodies."""
from . import passes, precision, progress
from .check_conditions import _open
from .check_file import File
from .condition import Row
from .container import Container
from .errors import Refused
from .given import opened
from .kinds import check_signatures
from .line_ends import LineEnds
from .old_graph import GraphNotes
from .passes import FF, FULL, LINEAR, Looped
from .prove import Weights
from .rewrite import COUNTED, Rewrite
from .stored import StoredFade, StoredMatrix, StoredRow


def config(call, count):
    tensors = {x.name: x for x in call.graph.tensors}
    layers = sum(key.endswith(".in_norm") for key in tensors)
    kinds = tuple(LINEAR if f"{i}.vkq" in tensors else FULL if f"{i}.qkv" in tensors else FF for i in range(layers))
    first = next(i for i in range(layers) if f"{i}.reduce" in tensors)
    middle = 1 + next(i for i in range(layers) if f"{i}.update" in tensors) - first
    stop = first + count * middle
    parts = kinds[:first + middle] + kinds[stop:]
    attrs = next(o.attributes for o in call.graph.operators if o.kind == "odml.qkv_norm_rope")
    delta = next(o for o in call.graph.operators if o.kind == "gated_delta_update")
    _, heads, width, value = delta.inputs[5].shape
    keys = delta.inputs[0].shape[1]
    vocab, hidden = tensors["embed"].shape
    cache = call.inputs["mask"].shape[-1]
    if opened(cache) != cache:
        raise Refused("A draft model needs a dory2 file with a fixed cache length.")
    if middle <= 0 or stop > layers or not 0 < keys <= heads or heads % keys or any(n < 16 or n & (n-1) for n in (width, value)):
        raise Refused("Check the loop length and linear head widths in the dory2 file.")
    return Looped(
        layers=layers, hidden=hidden, vocab=vocab, cache=cache,
        first=first, middle=middle, last=layers-stop, passes=count, parts=parts,
        rank=tensors[f"{first}.reduce"].shape[0], ffn=tensors[f"{kinds.index(FF)}.up"].shape[0],
        heads=attrs["num_heads"], kv_heads=attrs["num_kv_heads"], head_dim=attrs["head_dim"],
        unrotated=tuple(i for i, part in enumerate(kinds) if part == FULL),
        linear_heads=heads, linear_keys=keys, linear_width=width, linear_value=value,
        norm_eps=next(o.attributes["epsilon"] for o in call.graph.operators if o.kind == "odml.rms_norm"),
        theta=10000., split="width", prefill_input="tokens", activation="relu2", activation_note="fp16",
    )


LEGACY = "A prompt graph treats token 0 as padding. A real token 0 can change the reply. Rebuild the decoder from its checkpoint."


def by_token(model):
    from .empty_places import known_by
    from .skim import Skim

    return known_by(Skim(model)) == 0


def warning(container):
    from .weight_map import opened

    for s in container.sections:
        if "model_passes" in s.items and by_token(opened(container, s)):
            return LEGACY


class Language:
    def __init__(self, file):
        self.container, self.model = Container(file.path), _open(file)
        self.section = next(s for s in self.container.sections if s.begin == file.decoder.begin)
        self.legacy = by_token(self.model)
        self.lengths = check_signatures(self.model.signature_names)
        if max(self.lengths) > COUNTED:
            raise Refused(f"A dory2 prompt graph can count at most {COUNTED:,} tokens in 16 bits.")
        if file.spread:
            raise Refused("The dory2 decoder cannot use a spread hidden state. Each pass has its own gains.")
        call = self.model.signature("decode")
        try:
            self.config = config(call, file.passes)
            if self.config.cache % 4:
                raise Refused("A dory2 cache needs a multiple of 4 slots.")
            self.matrices = {}
            for x in call.graph.tensors:
                if not x.place or x.name.endswith("_scales") or not (x.name in ("embed", "head", "norm") or x.name.partition(".")[0].isdigit()):
                    continue
                if x.name.endswith(".fade"):
                    if x.shape != (1, self.config.linear_heads, 3):
                        raise Refused(f"{x.name} needs one fade triple per head.")
                    weight = Row(StoredFade(call.graph, x).floats())
                else:
                    weight = (StoredMatrix if len(x.shape) == 2 else StoredRow)(call.graph, x)
                    if weight.bits > 8 and weight.shape[0] > 1:
                        raise Refused(f"The draft graph cannot use a matrix of 16 or 32 bits for {x.name}.")
                self.matrices[x.name] = weight
        except (ValueError, IndexError, KeyError, StopIteration, TypeError) as why:
            raise Refused("The dory2 decoder lacks the expected parts or weights.") from why

    def stand_ins(self):
        return Weights({name: m.shape for name, m in self.matrices.items()}), None


class Plan(Rewrite):
    """Only the packaging part of Rewrite applies. There is one graph form."""
    low_scores = False

    def __init__(self, a, check):
        passes.options(a, a.form)
        progress.step("checking the old dory2 graph and weights")
        file = File(a.old)
        if file.kv_scales:
            raise Refused("This tool has no form for the file with a draft model: it keeps the conversation's keys and values in 8 bits.")
        self.old = Language(file)
        check(file, self.old)
        self.graph_notes = GraphNotes(self.old.model, {"CONVERSION_METADATA"})
        self.lines = LineEnds(self.old.container)
        self.lengths = self.old.lengths
        self.oldest_runtime = passes.RUNTIME
        self.gpu_only = precision.gpu_only(self.old.section.items.get("backend_constraint"))
        self.automatic_table, self.notes, self.biases = None, {}, {}
        self.form = {kind: {"decoder": "looped"} for kind in ("prompt", "decode")}
        self.reasons = ["Each visit to a dory2 layer has its own caches and queues."]

    def _graph_form(self):
        return "published"

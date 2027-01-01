"""The parts of a graph, and the ways in which each of them can be written.

All ways compute the same in 32 bits, and all but two in 16 bits, as most GPUs work: see `rotation`. They differ in speed, from GPU to GPU and
from one version of the runtime to the next, so a caller chooses.
"""
from dataclasses import dataclass, fields, replace

CHOICES = {
    "steps": ("usual", "short"),
    "mamba_input": ("apart", "joined"),
    "input": ("as_is", "tokens", "embeddings"),
    "projection": ("joined", "apart"),
    "rotation": ("fused", "computed", "operator", "written"),
    "cache": ("operator", "written"),
    "attention": ("one_operator", "two_products", "rows", "written"),
    "feed_forward": ("joined", "apart"),
    "products": ("fp32", "fp16"),
    "choice": ("topk", "by_rank"),
    "router": ("apart", "with_gate"),
    "experts": ("apart", "with_dense"),
    "awake": ("off", "awake"),
    "gate": ("one_row", "four_rows"),
    "end": ("cache", "logits"),
    "mask": ("bool", "float"),
}
# Prompt and decode use the same matrices and the same mask. They also use the same cache, which a GPU keeps in another order where its operator writes it.
SHARED = "projection", "feed_forward", "mask", "cache", "experts", "products", "mamba_input", "router", "gate"


@dataclass(frozen=True)
class Form:
    """How the parts of a graph are written. A prompt can not have the form `rows`, which is made for a single token.

    steps         short       align the router and transpose Mamba steps in scheduled decode
    mamba_input   apart       the gate, the input of the convolution and the time steps of a Nemotron-H layer from three matrices
                  joined      from one, whose row three slices cut
    input         as_is       what the old file takes, as the Config says
                  tokens      the numbers of the tokens; the graph looks their vectors up in the matrix "embed"
                  embeddings  the vectors, which another model of the file looks up
    projection    joined    q, k and v from one matrix
                  apart     from three
    rotation      fused     `odml.qkv_norm_rope` cuts the joined row, turns q and k, and scales q; a layer whose frequencies do not follow
                            from theta, which the operator can not turn, turns the joined row in front of it and lets it cut and scale;
                            its cosine and sine come from a table
                  computed  the same, but such a layer gets cosine and sine from COS and SIN in the graph, as most published graphs do: the
                            same last digits as theirs where the same library of a CPU computes both, and the same coarse angles in 16 bits
                  operator  `odml.rope` on q and on k
                  written   ordinary operators, with one table of angles for all layers. They take the positions as floating
                            point numbers, and 16 bits can not tell all positions beyond 2,048 apart
    cache         operator  `odml.cache_update`
                  written   two slice updates
    attention     one_operator  `odml.sdpa_transposed`
                  two_products  two `odml.runtime_bmm`, which stop at the last used slot, with the mask and the softmax between them
                  rows          one_operator, with the query heads that share a key head as rows of one head
                  written       ordinary operators over the whole cache
    feed_forward  joined    gate and up from one matrix, then `odml.swiglu`; that operator knows SiLU, so another activation is written `apart`
                  apart     from two, then ordinary operators
    experts       apart       a separate dense branch
                  with_dense  the dense part in the last places of the expert tables
    choice        by_rank     count larger scores in decode (experts.by_rank)
    router        with_gate   put the dense gate after the routed rows
    gate          one_row     write only the first row of the dense gate
                  four_rows   add three zero rows and take the first score
    awake         awake       keep earlier expert tables in use during long prompts (experts.awake)
    end           cache     a prompt ends where the last layer has written the cache
                  logits    it returns the scores of its last token as well
    mask          bool      true where a slot may be read
                  float     0 where a slot may be read, a large negative number elsewhere
    """

    input: str = "as_is"
    projection: str = "joined"
    rotation: str = "operator"
    cache: str = "operator"
    attention: str | tuple[str, ...] = "one_operator"
    feed_forward: str = "joined"
    end: str = "cache"
    mask: str = "bool"
    experts: str = "apart"
    products: str = "fp32"
    steps: str = "usual"
    mamba_input: str = "apart"
    choice: str = "topk"
    router: str = "apart"
    awake: str = "off"
    gate: str = "one_row"

    def __post_init__(self):
        if self.experts == "by_rank":
            object.__setattr__(self, "choice", "by_rank")
            object.__setattr__(self, "experts", "apart")
        for part, known in CHOICES.items():
            if part == "attention" and isinstance(self.attention, tuple) and set(self.attention) == {"one_operator", "two_products"}:
                continue
            if getattr(self, part) not in known:
                raise ValueError(f"{part}: {getattr(self, part)!r} is not one of {', '.join(known)}")
        if (self.cache == "written") != (self.attention == "written"):
            raise ValueError("cache and attention are written out together or not at all")
        if self.attention == "written" and self.mask != "float":
            raise ValueError("an attention that is written out adds a float mask")
        if self.rotation in ("fused", "computed") and (self.projection, self.cache) != ("joined", "operator"):
            raise ValueError("a fused rotation takes q, k and v from one matrix and hands v to the operator of the cache")


@dataclass(frozen=True)
class LingForm(Form):
    kimi: str = "rows"
    kimi_prompt: str = "short"
    kimi_step: str = "separate"
    kimi_groups: str = "usual"
    kimi_norm: str = "apart"
    kimi_products: str = "fp32"
    kimi_cache: str = "double"
    kimi_read: str = "usual"
    kimi_unit: str = "written"
    kimi_router: str = "usual"
    kimi_decay: str = "pairs"
    kimi_state: str = "diagonal"
    kimi_scan: str = "whole"
    kimi_values: str = "whole"
    kimi_heads: str = "written"


LING = {"kimi": "block", "kimi_prompt": "long", "kimi_step": "pair",
        "kimi_decay": "factored", "kimi_state": "scale", "kimi_scan": "tiles", "kimi_values": "latent", "kimi_heads": "rms",
        "kimi_cache": "split", "kimi_read": "direct", "kimi_unit": "rms", "kimi_router": "reuse",
        "kimi_groups": "compact", "kimi_norm": "joined", "kimi_products": "fp16"}


@dataclass(frozen=True)
class FlintForm(Form):
    flint_sink: str = "usual"
    flint_mask: str = "usual"
    flint_router: str = "usual"


FLINT = {"flint_sink": "column", "flint_mask": "broadcast", "flint_router": "unit"}


PLAIN = Form("as_is", "apart", "written", "written", "written", "apart", mask="float")
FORMS = {  # the form of the prompt signatures, and that of decode
    "plain": (PLAIN, PLAIN),
    "published": (Form(), Form()),
    "max": (Form(rotation="fused"), Form(rotation="fused")),
    "products": (Form(rotation="fused"), Form(rotation="fused", attention="two_products")),
    "rows": (Form(rotation="fused"), Form(rotation="fused", attention="rows")),
}


def forms_of(form):
    """The forms of prompt and decode. `form` is a name from FORMS, or a dictionary that changes parts of a named form:
    {"form": "max", "prompt": {"end": "logits"}, "decode": {"attention": "rows"}}. "published" is the name if none is given. A prompt can
    have one part more, "prompt": which prompt graphs there are (prompt_lengths.py). It says nothing about how one is written and is passed over."""
    given = {"form": form} if isinstance(form, str) else dict(form)
    name = given.pop("form", "published")
    if name not in FORMS:
        raise ValueError(f"form: {name!r} is not one of {', '.join(FORMS)}")
    parts = {part: name for part, name in given.pop("prompt", {}).items() if part != "prompt"}, given.pop("decode", {})
    if parts[0].get("experts") == "awake":
        parts[0]["awake"] = parts[0].pop("experts")
    if given:
        raise ValueError(f"a form has no entry {', '.join(sorted(given))}")
    if unknown := {*parts[0], *parts[1]} - {f.name for f in fields(LingForm)} - FLINT.keys():
        raise ValueError(f"a form has no part {', '.join(sorted(unknown))}")
    if parts[0].keys() & {"flint_sink", "flint_mask"}:
        raise ValueError("The single mask row and sink column are for decode only.")

    def select(base, changes):
        if isinstance(changes.get("attention"), list):
            changes = changes | {"attention": tuple(changes["attention"])}
        options = LING | FLINT
        for part in changes.keys() & options.keys():
            if changes[part] != options[part]:
                raise ValueError(f"Unknown form {part}.{changes[part]}.")
        if changes.keys() & FLINT.keys():
            if changes.keys() & LING.keys():
                raise ValueError("Choose forms for one kind of decoder.")
            base = FlintForm(**vars(base))
        if changes.keys() & LING.keys():
            base = LingForm(**vars(base))
        return replace(base, **changes)

    prompt, decode = (select(f, p) for f, p in zip(FORMS[name], parts))
    if getattr(prompt, "kimi_cache", "double") != getattr(decode, "kimi_cache", "double"):
        raise ValueError("Use the same Ling cache in prompt and decode.")
    if prompt.choice == "by_rank":
        raise ValueError("experts.by_rank is for decode only")
    if isinstance(prompt.attention, tuple):
        raise ValueError("Choose one attention form for the prompt.")
    if prompt.attention == "rows":
        raise ValueError("attention: rows is for decode only")
    if any(getattr(prompt, part) != getattr(decode, part) for part in SHARED):
        raise ValueError(f"prompt and decode are written in the same way in these parts: {', '.join(SHARED)}")
    return prompt, decode

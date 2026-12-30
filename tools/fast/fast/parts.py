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
    "experts": ("apart", "with_dense"),
    "end": ("cache", "logits"),
    "mask": ("bool", "float"),
}
# Prompt and decode use the same matrices and the same mask. They also use the same cache, which a GPU keeps in another order where its operator writes it.
SHARED = "projection", "feed_forward", "mask", "cache", "experts", "products", "mamba_input"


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
    end           cache     a prompt ends where the last layer has written the cache
                  logits    it returns the scores of its last token as well
    mask          bool      true where a slot may be read
                  float     0 where a slot may be read, a large negative number elsewhere
    """

    input: str = "as_is"
    projection: str = "joined"
    rotation: str = "operator"
    cache: str = "operator"
    attention: str = "one_operator"
    feed_forward: str = "joined"
    end: str = "cache"
    mask: str = "bool"
    experts: str = "apart"
    products: str = "fp32"
    steps: str = "usual"
    mamba_input: str = "apart"

    def __post_init__(self):
        for part, known in CHOICES.items():
            if getattr(self, part) not in known:
                raise ValueError(f"{part}: {getattr(self, part)!r} is not one of {', '.join(known)}")
        if (self.cache == "written") != (self.attention == "written"):
            raise ValueError("cache and attention are written out together or not at all")
        if self.attention == "written" and self.mask != "float":
            raise ValueError("an attention that is written out adds a float mask")
        if self.rotation in ("fused", "computed") and (self.projection, self.cache) != ("joined", "operator"):
            raise ValueError("a fused rotation takes q, k and v from one matrix and hands v to the operator of the cache")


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
    if given:
        raise ValueError(f"a form has no entry {', '.join(sorted(given))}")
    if unknown := {*parts[0], *parts[1]} - {f.name for f in fields(Form)}:
        raise ValueError(f"a form has no part {', '.join(sorted(unknown))}")
    prompt, decode = (replace(f, **p) for f, p in zip(FORMS[name], parts))
    if prompt.attention == "rows":
        raise ValueError("attention: rows is for decode only")
    if any(getattr(prompt, part) != getattr(decode, part) for part in SHARED):
        raise ValueError(f"prompt and decode are written in the same way in these parts: {', '.join(SHARED)}")
    return prompt, decode

"""Which sizes of a decoder can be written, and the widths of the queries from the matrices of the attention."""
from . import places
from .errors import Refused
from .operators import turned_width
from .record import Latent


def known(config, lengths, decode, front=None):
    """Raises a ValueError where it is not known how such a decoder is written."""
    if not lengths or min(lengths) < 1 or len(set(lengths)) < len(lengths):
        raise ValueError(f"lengths must hold every prompt length once, and none below 1, but it is {list(lengths)}")
    if max(lengths) > config.cache:
        raise ValueError(f"a prompt of {max(lengths)} tokens does not fit into a cache of {config.cache}")
    if config.parts:
        return
    if config.norms_behind and config.norm_groups > 1:
        raise ValueError("no model with norms behind its layers and norms over groups of channels is known, so it is not known how they work together")
    if config.centered_norms and (config.norm_groups > 1 or config.mean_by_sum):
        raise ValueError("no model whose norms take the mean away and run over groups of channels, or add up their squares without a mean, is known")
    if config.side_by_side and config.norms_behind:
        raise ValueError("no model with norms behind its layers whose attention and feed-forward part work side by side is known")
    if config.tables and config.frequency_layers:
        raise ValueError("the file holds one table of the rotation, but not all layers turn alike")
    if config.tables and config.cache % 2:  # see waves_of_slots
        raise ValueError("the file holds a table of the rotation with a row for every slot of its cache, so its length cannot be left open to the app")
    if decode.attention == "rows" and config.kv_heads == 1:
        raise ValueError("attention: rows needs more than one key head: only a mask with a part for each of them tells a GPU that the rows are no tokens")
    places.known(config)
    if (config.input_width or config.given_rotation or config.vectors_between and not config.places) and front is None:
        raise ValueError("the layers of this model take what operators in front of them make, and those have to come from an old graph")
    if len(set(config.unrotated)) == config.layers:
        return
    turn = {turned_width(config), turned_width(config, stretched=True)}
    if any(n % 8 for n in (config.head_dim, *turn)):
        raise ValueError(f"a GPU turns the numbers of a head in groups of eight, and a head of this model has {config.head_dim}, "
                         f"of which {' or '.join(map(str, sorted(turn)))} turn")


def attention_widths(roles, matrices, shared):
    """Infer query widths independently, then check Q and its gate against the local O."""
    if roles.first + "kv" in matrices:
        # Q sees the whole cache head. O sees only the part before the rotary tail.
        first = matrices[roles.first + "q"].shape[0]
        rank = roles.head_dim - shared.get("turned", 0)
        qa = matrices.get(roles.first + "qa")
        if not (0 < rank < roles.head_dim and first and first % roles.head_dim == 0 and roles.kv_heads == 1):
            raise Refused("The compressed cache needs one head with a rotary tail and whole query heads.")
        for i in roles.attentions:
            if f"{i}.kv" not in matrices or (f"{i}.qa" in matrices) != bool(qa):
                raise Refused("Use the same compressed projections in each layer.")
        # Folding removed the original plain and value widths and the pair order.
        shared.update(latent=Latent(qa.shape[0] if qa else None, rank, None, None, None), qk_norm="none")
        return {str(i): first for i in roles.attentions}

    first = matrices[roles.first + "o"].shape[1]
    widths = {str(i): matrices[f"{i}.o"].shape[1] for i in roles.attentions}
    if any(w <= 0 or w % (roles.head_dim * roles.kv_heads) for w in widths.values()):
        raise Refused("Each attention output needs a whole group of query heads per key head.")
    if len(set(widths.values())) > 1:
        shared["heads_per_layer"] = tuple(widths.get(str(i), first) // roles.head_dim for i in range(roles.layers))
    return widths

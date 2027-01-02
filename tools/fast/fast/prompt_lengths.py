"""How many tokens of a prompt the graphs of a file read at once.

The runtime cuts a prompt into pieces, and each piece goes to a graph that is made for so many tokens. A graph computes all of its places, filled or
not, and each call costs something beside them. Where the shortest graph takes 128 tokens, a question of 20 costs as much as one of 128; where there
is no other, 1,024 tokens take eight calls.

An explicit list replaces the defaults. Otherwise the form `prompt.lengths` stands for the lengths in LENGTHS.
A file that is written from an original model gets all of them. A file that has prompt
graphs keeps them, and gets each of these lengths where none of its own lies in the range that stands beside it, but LONGEST_ADDED in place of a
longer one:

    - Short ones, for 16 to 64 tokens, are only written when --prompt-lengths names them. With them the first word of a short question comes sooner on
      a computer, but the file opens more slowly, most of all on a processor. And on a GPU where a call costs the same whatever it holds, two calls
      of a graph for 16 take longer than one of a graph for 128.
    - A file that ends at 128 gets one for 512 and none for 1,024. On a GPU the runtime takes a graph as soon as half of it is filled, and with one
      for 1,024 a prompt of 512 tokens took longer than its four calls of 128 did (1,063 against 806 ms for Nanbeige 4.3 3B on a Mac). With one for
      512 it took 572, and 1,024 tokens take nearly as long with either (1,162 and 1,119, against 1,630).
    - A file that ends at 256 gets no longer one: with one for 1,024 its prompts of 512 to about 850 tokens would take longer, and the mean over all
      lengths would be no better (reckoned).

A file that also looks at pictures gets one for 512 beside the others. A picture has some hundred tokens (331 in MiniCPM-o 5.5, and a short question
behind it makes 350): too few for half of 1,024, so that they would take three calls of 128.

All graphs of a file read the same matrices, so the file hardly grows."""
import argparse
import os

from .errors import Refused, Unusable
from .given import largest_room, opened
from .record import ExpertMixedConfig

FORM = "prompt.lengths"
LENGTHS = {1024: range(129, 1 << 31), 128: range(65, 129)}  # the default, from the longest to the shortest
SMALL = 64, 16  # of a new file whose cache has no room for a default length
LONGEST_ADDED = 512  # beside the graphs that a file has
PICTURES = 512  # beside the default, in a new file whose prompts bring pictures
COUNTED = 2048  # above this a sum of ones in 16 bits is no longer exact
MAX_ELEMENTS = (1 << 31) - 1  # the runtime indexes a tensor with signed 32-bit numbers
DORY_DRAFT = (
    "Run model --prompt-lengths N on the original checkpoint, then run draft on the new base. "
    "Keep the same --bits and --passes. Give each output a new name."
)
TRADEOFF = (
    "With graphs for 32 and 64 tokens the first word of a short question can come sooner on a computer, and the file opens more slowly. "
    "Fewer graphs can save memory on a phone. With one long graph a short question costs as much as a full one. "
    "With one short graph a long prompt takes many calls. The last call needs room for a whole graph in the cache. "
    "Phone memory savings were not measured."
)


class BadLengths(Unusable):
    """The requested lengths cannot be written for this decoder."""


class Lengths(argparse.Action):
    def __call__(self, parser, args, text, option_string=None):
        if getattr(args, self.dest) is not None:
            raise argparse.ArgumentError(self, "Give all lengths in one comma-separated list.")
        lengths = set()
        for word in text.split(","):
            word = word.strip()
            if not word.isascii() or not word.isdecimal():
                raise argparse.ArgumentError(self, f"Expected a positive whole number in place of {word!r}.")
            digits = word.lstrip("0")
            if not digits:
                raise argparse.ArgumentError(self, "A prompt graph needs at least one token.")
            if len(digits) > 10 or int(digits) > MAX_ELEMENTS:
                raise argparse.ArgumentError(self, f"The runtime takes at most {MAX_ELEMENTS:,} elements per tensor.")
            n = int(digits)
            if n in lengths:
                raise argparse.ArgumentError(self, f"The length {n} occurs twice.")
            if opened(n) != n:
                raise argparse.ArgumentError(self, f"The runtime treats the prime {n} as a placeholder for {opened(n)} tokens.")
            lengths.add(n)
        setattr(args, self.dest, sorted(lengths, reverse=True))


def add_to(parser):
    parser.add_argument("--prompt-lengths", action=Lengths, metavar="N[,N...]",
                        help="Write exactly these prompt graphs in tokens per call, for example 256 or 1024,128. "
                             "Use distinct positive lengths that fit the cache. Primes from 11 on are runtime placeholders. " + TRADEOFF)


def attention_size(lengths, c, slots):
    """Both products and the body of the joined operator form a score for every head and slot."""
    longest = max(map(opened, lengths))
    # A regular prompt stops at the last cache. Dory computes every full attention layer.
    if blocks := getattr(c, "blocks", ()):
        states = [block for block in blocks if block in "M*"]
        if "*" not in states[:-1]:
            return
    elif parts := getattr(c, "parts", ()):
        if "full_attention" not in parts:
            return
    elif hasattr(c, "layers") and not any(c.parallel_attention or i not in c.conv_layers for i in range(c.layers - 1)):
        return
    maximum = MAX_ELEMENTS // (c.heads * slots)
    if not maximum:
        raise BadLengths("The attention scores for one token exceed the runtime limit. Choose a smaller context.")
    if longest > maximum:
        if opened(maximum) != maximum:
            maximum -= 1
        raise BadLengths(f"The attention scores for {longest:,} tokens, {c.heads} heads and {slots:,} slots exceed the runtime limit. "
                         f"The largest prompt length that fits is {maximum:,}.")


def minimum_context(lengths, room):
    """The shortest prompt graph must fit, and a GPU takes four slots at a time."""
    least = (min(map(opened, lengths)) + 3) // 4 * 4
    if room < least:
        raise Refused(f"The shortest prompt graph needs at least {least:,} slots, and the context has {room:,}.")


def check(lengths, c, old=None):
    longest, slots = max(lengths), largest_room(c.cache) if old else opened(c.cache)
    if longest > slots:
        raise BadLengths(f"--prompt-lengths asks for {longest:,} tokens in a cache of {slots:,} slots.")
    if longest * slots > MAX_ELEMENTS:
        raise BadLengths(f"The mask for {longest:,} tokens and {slots:,} slots exceeds the runtime limit of {MAX_ELEMENTS:,} elements.")
    if isinstance(c, ExpertMixedConfig) and c.conv_length == 3 and longest > max(LENGTHS):
        raise BadLengths(f"Use at most {max(LENGTHS)} tokens per prompt graph for LFM experts.")
    if c.conv_layers and not c.blocks and longest > COUNTED:
        kind = "linear attention" if c.linear_heads else "Mamba" if c.mamba_heads else "a short convolution"
        raise BadLengths(f"The state of {kind} needs an exact token count, which 16 bits can give only up to {COUNTED:,}.")
    attention_size(lengths, c, slots)
    if old and getattr(c, "layer_width", 0) and set(lengths) - old.embedder_lengths:
        raise BadLengths("Use only lengths with both embedder graphs in the old file.")
    if old and (old.experts or old.front):
        what = "expert routers" if old.experts else "operators in front of the layers"
        for n in lengths:
            if n not in old.lengths:
                have = ",".join(f"{opened(m)}" for m in sorted(old.lengths, key=opened, reverse=True))
                raise BadLengths(f"The old file has no prompt graph of {n} tokens to copy the {what} from. "
                                 f"Choose from {have}, or write a new file from the original with model --prompt-lengths.")


def fits(length, c):
    """Whether the runtime can index the mask and the scores of such a prompt graph. A length that nobody asked for is left out when it can not."""
    try:
        check((length,), c)
    except BadLengths:
        return False
    return True


def explain(reasons, lengths):
    """The ledger compares particular sets of graphs. Its times do not predict the cost of an arbitrary set."""
    sizes = ",".join(map(str, lengths))
    return [r for r in reasons if not r.startswith(FORM + ":")] + [
        f"--prompt-lengths {sizes} selects the graphs for this file. {TRADEOFF}",
        "With a 5-token prompt, 4-bit MiniCPM5-2B took 61 ms to the first reply token with 1024,128 and 20 ms "
        "with 1024,128,64,16 on a Mac M4 Max with WebGPU.",
        "For a 512-token prompt, 4-bit Nanbeige 4.3 3B took 806 ms with 128 alone and 572 ms with 512,128,64,32 "
        "on a Mac M5 Max with WebGPU. These prompt times exclude the reply. Other sets can give different times."
    ]


def signatures(model, lengths):
    names = [*(f"prefill_{n}" for n in lengths), "decode"]
    if model.signature_names != names:
        raise Refused("The new decoder does not have the planned prompt graphs.")
    return names


def pairs(old, new):
    """Compare every input on both sides, including graphs without a namesake."""
    yield "decode", "decode"
    for n in old:
        yield f"prefill_{n}", f"prefill_{n if n in new else min(new)}"
    for n in new:
        if n not in old:
            yield f"prefill_{min(old)}", f"prefill_{n}"


def resized(port, shape, before, after):
    """Only the token axis of a prompt input may change."""
    axes = {"tokens": 1, "embeddings": 1, "per_layer_embeddings": 1, "input_pos": 0, "mask": 2}
    if before == after or port not in axes:
        return shape
    axis = axes[port]
    if len(shape) <= axis or shape[axis] != int(before[8:]):
        return None
    return (*shape[:axis], int(after[8:]), *shape[axis + 1:])


def of_a_new_file(config, lengths=LENGTHS):
    """The prompt graphs of a file that is written from the original model, from the longest to the shortest."""
    more = [PICTURES] if config.prefill_input == "embeddings" else []
    return sorted((n for n in {*lengths, *more} if n < opened(config.cache) and fits(n, config)), reverse=True) or [n for n in SMALL if n < opened(config.cache)] or [min(SMALL)]


def lacking(old, cache):
    """What a file gets beside its own prompt graphs, from the longest to the shortest. `old`: the lengths of those. Where the cache has no room for a
    length of the default, nothing is written in its place."""
    return [min(n, LONGEST_ADDED) for n, near in LENGTHS.items() if n < opened(cache) and not any(opened(m) in near for m in old)]


def lengths_for(old, cache):
    """The lengths of the new file: those of the old one as they stand there, or, where some are added, all of them from the longest to the shortest."""
    added = lacking(old, cache)
    return sorted([*old, *added], key=opened, reverse=True) if added else old


def defaults(old, form, reasons, counted):
    lengths = lengths_for(old.lengths, old.config.cache) if "prompt" in form["prompt"] and not os.getenv("FAST_KEEP_PROMPTS") else old.lengths
    if lengths != old.lengths:
        lengths = [n for n in lengths if n in old.lengths or fits(n, old.config)]
        lengths = old.lengths if len(lengths) == len(old.lengths) else lengths
    reasons += why_no_longer(old.lengths, lengths)
    if old.config.conv_layers and not old.config.blocks and max(lengths) > counted:
        raise Refused(f"The state of a convolution goes by the number of real tokens in a prompt, and a GPU that computes in 16 bits only counts up to {counted:,} of them. This file has a prompt graph of {max(lengths):,}.")
    if old.experts and lengths != old.lengths:
        raise Refused("Each prompt graph needs its original expert router. Omit --form prompt.lengths to keep the original prompt graphs.")
    if old.front and lengths != old.lengths:
        raise Refused("Operators in front of the layers of this model are copied from each prompt graph of the old file, so this tool can not write one for another number of tokens.")
    return lengths


def why_no_longer(old, new):
    """For `--why`: the reason, when a file gets LONGEST_ADDED and not the longest of the default."""
    if LONGEST_ADDED in old or LONGEST_ADDED not in new:
        return []
    return [
        f"{FORM}: the longest prompt graph of this file takes {max(map(opened, old))} tokens, so it gets one for 512 and none for 1,024. On a GPU the runtime takes a graph as soon as half of it is filled, "
        "and a half-filled one for 1,024 is slower than calls of 128: 512 tokens took 806 ms with 128 alone, 1,063 with 1,024 and 572 with 512 "
        "(Nanbeige 4.3 3B, 4 bits, Mac M5 Max, webgpu with 0.21.0; measured, 2026-12-24)"
    ]


def named(switches):
    """Whether somebody asked for the form. A file that can not have it is refused only then; the default is left out."""
    return any(name.rpartition(":")[2] == FORM for name in switches)


def in_words(old, new, explicit=False):
    """What a file and the new one read at once. Without an added length, why a user who asked for more gets none."""
    listed = lambda lengths: ", ".join(f"{n:,}" for n in sorted(map(opened, lengths), reverse=True))
    if explicit or set(old) - set(new):
        if old == new:
            return f"the file already has the requested prompt graphs for {listed(new)} tokens at once"
        return f"the old file has prompt graphs for {listed(old)} tokens at once. The new file has exactly {listed(new)}."
    if added := [n for n in new if n not in old]:
        return f"the old file has prompt graphs for {listed(old)} tokens at once, the new one for {listed(added)} too"
    return f"the file has prompt graphs for {listed(old)} tokens at once, so {FORM} adds none"

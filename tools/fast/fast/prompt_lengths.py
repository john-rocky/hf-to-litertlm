"""How many tokens of a prompt the graphs of a file read at once.

The runtime cuts a prompt into pieces, and each piece goes to a graph that is made for so many tokens. A graph computes all of its places, filled or
not, and each call costs something beside them. Where the shortest graph takes 128 tokens, a question of 20 costs as much as one of 128; where there
is no other, 1,024 tokens take eight calls.

The form `prompt.lengths` stands for the lengths in LENGTHS. A file that is written from an original model gets all of them. A file that has prompt
graphs keeps them, and gets each of these lengths where none of its own lies in the range that stands beside it, but LONGEST_ADDED in place of a
longer one:

    - One for 32 does in place of 16. A question of up to 16 tokens takes longer with it (35 against 20 ms for MiniCPM5-2B on a Mac), and that
      alone is no reason for one graph more.
    - A file that ends at 128 gets one for 512 and none for 1,024. On a GPU the runtime takes a graph as soon as half of it is filled, and with one
      for 1,024 a prompt of 512 tokens took longer than its four calls of 128 did (1,063 against 806 ms for Nanbeige 4.3 3B on a Mac). With one for
      512 it took 572, and 1,024 tokens take nearly as long with either (1,162 and 1,119, against 1,630).
    - A file that ends at 256 gets no longer one: with one for 1,024 its prompts of 512 to about 850 tokens would take longer, and the mean over all
      lengths would be no better (reckoned).

All graphs of a file read the same matrices, so the file hardly grows."""
from .given import opened

FORM = "prompt.lengths"
LENGTHS = {1024: range(129, 1 << 31), 128: range(65, 129), 64: range(33, 65), 16: range(9, 33)}  # the default, from the longest to the shortest
LONGEST_ADDED = 512  # beside the graphs that a file has


def lacking(old, cache):
    """What a file gets beside its own prompt graphs, from the longest to the shortest. `old`: the lengths of those. Where the cache has no room for a
    length of the default, nothing is written in its place."""
    return [min(n, LONGEST_ADDED) for n, near in LENGTHS.items() if n < opened(cache) and not any(opened(m) in near for m in old)]


def lengths_for(old, cache):
    """The lengths of the new file: those of the old one as they stand there, or, where some are added, all of them from the longest to the shortest."""
    added = lacking(old, cache)
    return sorted([*old, *added], key=opened, reverse=True) if added else old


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


def in_words(old, new):
    """What a file and the new one read at once. Without an added length, why a user who asked for more gets none."""
    listed = lambda lengths: ", ".join(f"{n:,}" for n in sorted(map(opened, lengths), reverse=True))
    if added := [n for n in new if n not in old]:
        return f"the old file has prompt graphs for {listed(old)} tokens at once, the new one for {listed(added)} too"
    return f"the file has prompt graphs for {listed(old)} tokens at once, so {FORM} adds none"

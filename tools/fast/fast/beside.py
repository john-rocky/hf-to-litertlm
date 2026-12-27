"""The command `compare` lays readings of the command `read` side by side. Has the new file lost a language, or the thread in a text?

    python fast.py compare REFERENCE NEW                     one set of pieces
    python fast.py compare REFERENCE NEW REFERENCE_2 NEW_2   the same two files on a second set, and so on

REFERENCE is the reading of a file of the same model that is known to be good, such as the file that NEW shall replace. Both have to be read by the
same version of the runtime, on GPUs of one name or both on a CPU, and both with --fp32 or both without. Say --stronger when you took a reference that
should score higher, such as the original, or a file of 8 bits beside one of 4: then the kinds of text are told, and only lost pieces are judged.

A difference is that of the logarithms of a token's chance, NEW minus REFERENCE. They count to five decimals, as `read` writes them.

  LOST    in a piece, from some token on, 10 or more tokens lie more than 3 lower, a fifth or more of all up to the end, and in the whole piece more than
          four times as many lie more than 3 lower as lie more than 3 higher; or a piece lies more than 1 a token lower in the mean. One such piece is
          enough: do not publish the file as it was read. Where this tool can take both files apart, read them again with --plain: is the piece lost
          there as well?
  BELOW   in two sets the same kind (20 pieces or more) lies more than 0.03 a token lower in the mean, with a two-sided chance below 5 percent by the signs
          of its pieces, most of them lower, or by turning those signs around at random (for more than 30 pieces that differ this chance is drawn,
          and three standard errors are taken off).
  OPEN    a kind looked lower in the last set that judged it. Among many kinds one can do so by chance. The last line says what both files read next: the
          next set of the command pieces, or more text of your own behind set 4 and behind a list of your own. Give all readings to this command.
          OPEN too when no kind was judged, because none has 20 pieces or all stand behind --told, and in place of CLEAR when the files were read with
          --fp32: then read every set again without it.
  CLEAR   no piece is lost, and no kind that is judged is below or open.
  VOID    the readings can not be compared, for example because the files read other tokens. The reason is given, and nothing else.

Two lines change no word. A line "piece" without LOST: a stretch like that in a piece where for every token far higher there are no more than four far
lower. The line "heavy": how many pieces of all sets lie more than 0.3 a token lower in the mean, and how many higher. It speaks of a heavy tail when
chance seldom gives so many more lower ones: then look for the reason.

The sets of the command pieces are taken in their order, from the first on, so that none is left out because of what it says; text of your own comes
behind them. These bounds are a choice, fitted to readings of files that were known to be broken and of files that were known to be good. CLEAR holds
for one file, one version of the runtime and one kind of machine. It says nothing about speed, and right answers have to be counted as well.

Exit code: 0 CLEAR · 1 LOST or BELOW · 2 VOID, or a file that can not be read · 3 OPEN
"""
import json
import math
import statistics
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from .errors import Unusable
from .pieces import PIECES, SETS
from .reading import ASKED

LOWER, BY_CHANCE, ENOUGH = 0.03, 0.05, PIECES           # of a kind: in the mean, a chance, and pieces
FAR, MANY, SHARE, ONE_SIDED, GONE = 3.0, 10, 5, 4, 1.0  # of a piece
HEAVY = 0.3                                             # a piece that is told
UNIT = 100_000                                          # the last place of a score. In whole numbers of it a sum is exact, and a bound is a bound
OTHER = 2.0                                             # so far apart in the middle piece: these are not readings of one model
EXIT = {"CLEAR": 0, "LOST": 1, "BELOW": 1, "VOID": 2, "OPEN": 3}
SAID = "file", "sha256", "runtime", "backend", "floats", "pieces_sha256"  # what each reading has to say of itself


class Void(Exception):
    """Why a pair of readings can not be compared."""


def by_signs(gaps):
    """How often as many of the differences or more point one way when each points up or down like a coin; two-sided."""
    n, low = sum(g != 0 for g in gaps), sum(g < 0 for g in gaps)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(low, n - low) + 1)) / 2**n) if n else 1.0


def by_size(gaps):
    """How often the sum of the differences is as far from 0 as here or farther when each keeps its size and draws its sign; two-sided. All signs, in
    whole numbers, for up to 30 pieces that differ. For more, 100,000 draws that are the same every time, whatever the order of the pieces; three
    standard errors are taken off, so that a case too near to call looks lower."""
    size = sorted(abs(Fraction(g)) for g in gaps if g)
    far = abs(sum(map(Fraction, gaps)))
    if not far:
        return 1.0
    if len(size) > 30:
        draw, size = np.random.Generator(np.random.PCG64(1)), np.array([float(s / far) for s in size])
        signs = (draw.integers(0, 2, (1000, len(size))) * 2.0 - 1 for _ in range(100))
        share = sum(int((np.abs(s @ size) >= 1 - 1e-12).sum()) for s in signs) / 100_000
        return max(0.0, share - 3 * math.sqrt(share * (1 - share) / 100_000))
    whole = math.lcm(*(s.denominator for s in size))

    def sums(values):
        out = [0]
        for v in values:
            out = [x + y for x in out for y in (-int(v * whole), int(v * whole))]
        return sorted(out)

    one, other = sums(size[::2]), sums(size[1::2])
    return min(1.0, 2 * sum(len(one) - bisect_left(one, int(far * whole) - x) for x in other) / 2 ** len(size))


def farther(total, count, bound):
    """Is the mean of `count` differences beyond a bound? `total` is their sum in units."""
    return total > round(bound * UNIT) * count


def piece(new, reference):
    """What one piece says."""
    gaps = [round(a * UNIT) - round(b * UNIT) for a, b in zip(new, reference, strict=True)]
    low = [i for i, g in enumerate(gaps) if g < -round(FAR * UNIT)]
    left = lambda n: len(low) - n  # how many lie so low from the one with the number n on
    begins = next((i for n, i in enumerate(low) if left(n) >= MANY and SHARE * left(n) >= len(gaps) - i), None)
    high, total = sum(g > round(FAR * UNIT) for g in gaps), sum(gaps)
    return {
        "mean": total / (UNIT * len(gaps)), "units": total, "tokens": len(gaps), "low": len(low), "high": high, "from": begins,
        "apart": sum(map(abs, gaps)) / (UNIT * len(gaps)), "lost": farther(-total, len(gaps), GONE) or begins is not None and len(low) > ONE_SIDED * high,
    }


def comparable(reference, new):
    """The pieces of both, {id: (new, reference)}. Everything that has to agree is looked at before anything is computed."""
    if silent := [key for key in SAID if not (reference.get(key) and new.get(key))]:
        raise Void(f"one of them does not say its {', '.join(silent)}")
    if reference["runtime"] != new["runtime"] or reference["backend"] != new["backend"]:
        raise Void(f"the reference was read by {computed(reference)}, the new file by {computed(new)}")
    if new["backend"] == "gpu":
        ours, theirs = ((r.get("gpu") or {}).get("name") for r in (new, reference))
        if not ours or ours != theirs:
            raise Void(f"they were read on other GPUs: {theirs or 'one without a name'} and {ours or 'one without a name'}")
    if (reference["floats"] == ASKED) != (new["floats"] == ASKED):
        raise Void("one of them was read with --fp32 and the other without")
    if reference["pieces_sha256"] != new["pieces_sha256"]:
        raise Void("they read other pieces")
    ours, theirs = ({p["id"]: p for p in r["pieces"]} for r in (new, reference))
    if set(ours) != set(theirs):
        raise Void("they hold other pieces")
    for i, mine in ours.items():
        other = theirs[i]
        if mine["kind"] != other["kind"]:
            raise Void(f"the piece {i} is {mine['kind']} in one of them and {other['kind']} in the other")
        for part, words in (("front", "the text that is given"), ("rest", "the text that is scored")):
            if mine[part] != other[part]:
                raise Void(f"{words} in the piece {i} is {mine[part][0]} tokens in the new file and {other[part][0]} in the reference"
                           + (", and they are other tokens" if mine[part][0] == other[part][0] else ""))
        for name, p in (("new file", mine), ("reference", other)):
            if len(p["scores"]) != p["rest"][0] or not all(-1e39 < x <= 0 for x in p["scores"]):
                raise Void(f"the {name} gives the piece {i} a score that is no logarithm of a chance")
    return {i: (mine, theirs[i]) for i, mine in ours.items()}


def side_by_side(reference, new, told=(), stronger=False):
    """One pair of readings."""
    found = {i: piece(mine["scores"], other["scores"]) | {"kind": mine["kind"]} for i, (mine, other) in comparable(reference, new).items()}
    if (apart := statistics.median(x["apart"] for x in found.values())) > OTHER:
        raise Void(f"their scores lie {apart:.1f} a token apart in the middle piece, as if they were of two models; do both files answer questions?")
    kinds = {}
    for kind in dict.fromkeys(x["kind"] for x in found.values()):
        gaps = [Fraction(x["units"], x["tokens"]) for x in found.values() if x["kind"] == kind]
        signs, size = by_signs(gaps), by_size(gaps)
        low, high = sum(g < 0 for g in gaps), sum(g > 0 for g in gaps)
        not_judged = "--stronger" if stronger else "--told" if kind in told else f"{len(gaps)} of {ENOUGH} pieces" if len(gaps) < ENOUGH else None
        kinds[kind] = {"pieces": len(gaps), "mean": float(sum(gaps) / len(gaps) / UNIT), "low": low, "by_signs": signs, "by_size": size, "not_judged": not_judged,
                       "lower": not not_judged and farther(-sum(gaps), len(gaps), LOWER) and (signs < BY_CHANCE and low > high or size < BY_CHANCE)}
    return {"pieces_sha256": new["pieces_sha256"], "pieces": found, "kinds": kinds}


def in_order(pairs):
    """[(number of the set, reference, new)], the sets of the command pieces from the first on. Text of one's own has no number; it comes behind them,
    in the order that it is given in."""
    if any(reference["set"] != new["set"] for reference, new in pairs):
        raise Void("the readings of a pair do not name the same set: let both files read one file of pieces")
    found = [(new["set"], reference, new) for reference, new in pairs]
    numbered = sorted((x for x in found if x[0]), key=lambda x: x[0])
    for wanted, (n, *_) in enumerate(numbered, 1):
        if n != wanted:
            raise Void(f"set {n} is there twice" if n < wanted else f"set {wanted} is missing: the sets are read from the first on")
    return numbered + [x for x in found if not x[0]]


def verdict(pairs, told=(), stronger=False):
    """`pairs`: (reference, new) of each set."""
    try:
        ordered = in_order(pairs)
        for _, *this in ordered[1:]:
            for which, first, second in zip(("reference", "new file"), ordered[0][1:], this):
                for key in ("sha256", "floats", "runtime", "backend", "gpu", "in_front"):
                    if first.get(key) != second.get(key):
                        raise Void(f"the readings of the {which} differ in their {key}")
        sets = [{"number": n} | side_by_side(reference, new, told, stronger) for n, reference, new in ordered]
        every = [(p["id"], (p["front"][1], p["rest"][1])) for _, _, new in ordered for p in new["pieces"]]
        count = Counter(tokens for _, tokens in every)
        if again := [i for i, tokens in every if count[tokens] > 1]:
            raise Void(f"the same tokens stand in more than one piece ({', '.join(again[:4])}{', ...' if len(again) > 4 else ''}), and a text counts once")
    except Void as why:
        return {"word": "VOID", "why": str(why), "sets": []}
    lost = [i for s in sets for i, x in s["pieces"].items() if x["lost"]]
    seen, not_judged = {}, {}  # of every kind, set by set: (does it look lower, the number of the set). Why was it never judged?
    for s in sets:
        for kind, x in s["kinds"].items():
            if x["not_judged"]:
                not_judged.setdefault(kind, x["not_judged"])
            else:
                seen.setdefault(kind, []).append((x["lower"], s["number"]))
    not_judged = {kind: why for kind, why in not_judged.items() if kind not in seen}
    twice = [kind for kind, x in seen.items() if sum(lower for lower, _ in x) > 1]
    once = [kind for kind, x in seen.items() if sum(lower for lower, _ in x) == 1 and x[-1][0]]
    numbered = sum(s["number"] is not None for s in sets)
    own = numbered == SETS or any(seen[kind][-1][1] is None for kind in once)  # a set comes before a list of one's own, and can not answer it
    kinds = "that kind" if len(once) == 1 else "those kinds"
    asks = f"{', '.join(once)} looked lower in the last set: read {f'more text of your own of {kinds}' if own else f'set {numbered + 1}'} with both files" if once else ""
    asked = pairs[0][1]["floats"] == ASKED
    if lost:
        word, why = "LOST", f"the new file loses the thread in {', '.join(lost)}"
    elif twice:
        word, why = "BELOW", f"the new file reads {', '.join(twice)} worse than the reference, in two sets"
    elif once:
        word, why = "OPEN", asks
    elif not seen and not stronger:
        word, why = "OPEN", f"no piece is lost, and no kind was judged: read {ENOUGH} pieces or more of a kind that is not behind --told"
    else:
        word, why = "OPEN" if asked else "CLEAR", "no piece is lost; the kinds are only told" if stronger else "no piece is lost, and no kind that was judged is below or open"
    if once and word != "OPEN":
        why += f"; besides, {asks}"
    if asked and word == "OPEN":
        why += "; these are 32-bit floats, which --fp32 asked for: read every set again without it, with both files"
    if not_judged and not stronger:
        why += f"; not judged: {', '.join(f'{kind} ({x})' for kind, x in not_judged.items())}"
    pieces = sorted(((i, x) for s in sets for i, x in s["pieces"].items()), key=lambda p: (p[1]["mean"], p[0]))
    lower, higher = ([i for i, x in pieces if farther(sign * x["units"], x["tokens"], HEAVY)] for sign in (-1, 1))
    chance = by_signs([-1] * len(lower) + [1] * len(higher))
    heavy = {"lower": lower, "higher": higher, "chance": chance, "tail": len(lower) > len(higher) and chance < BY_CHANCE}
    return {"word": word, "why": why, "sets": sets, "heavy": heavy}


def computed(reading):
    """By what and where a file was read, in words."""
    if reading["backend"] == "plain":
        return f"{reading['runtime']} in 32-bit floats"
    where = (reading.get("gpu") or {}).get("name") or {"cpu": "a CPU", "gpu": "a GPU"}.get(reading["backend"], reading["backend"])
    return f"{reading['runtime']} on {where}, floats: {reading['floats']}"


def in_words(found, pairs):
    if not found["sets"]:
        return [f"{found['word']:<9} {found['why']}."]
    (reference, new), lines = pairs[0], []
    lines += [f"reference {reference['file']}, read by {computed(reference)}", f"new       {new['file']}, read by {computed(new)}"]
    for s in found["sets"]:
        name = f"set {s['number']}" if s["number"] else "your own"
        lines.append(f"{name:<9} {len(s['pieces'])} pieces, {sum(x['tokens'] for x in s['pieces'].values()):,} tokens; new minus reference:")
        lines.append("kind       pieces   a token   lower in   chance by signs, by size")
        for kind, x in s["kinds"].items():
            word = "  LOWER" if x["lower"] else f"  not judged: {x['not_judged']}" if x["not_judged"] else ""
            lines.append(f"{kind:<10} {x['pieces']:>6} {x['mean']:>+9.3f} {x['low']:>5} of {x['pieces']:<3} {x['by_signs']:>8.2g} {x['by_size']:>10.2g}{word}")
        for i, x in s["pieces"].items():
            if x["from"] is not None or x["lost"]:
                word = "LOST" if x["lost"] else f"not lost: no more than {ONE_SIDED} far lower for each far higher"
                lines.append(f"piece     {i}: {x['mean']:+.2f} a token, {x['low']} of {x['tokens']} tokens far lower and {x['high']} far higher  {word}")
    heavy = found["heavy"]
    worst = f" ({', '.join(heavy['lower'][:3])}{', ...' if len(heavy['lower']) > 3 else ''})" if heavy["lower"] else ""
    lines.append(f"heavy     {len(heavy['lower'])} pieces more than {HEAVY} a token lower{worst}, {len(heavy['higher'])} more than {HEAVY} higher"
                 + (f": a heavy tail, by chance in {heavy['chance']:.1g} of all cases; look for the reason" if heavy["tail"] else ""))
    lines.append(f"bounds    a kind more than {LOWER} a token lower in the mean; a lost piece more than {GONE:g} a token lower in the mean, or {MANY} tokens more than {FAR:g} lower,")
    lines.append(f"          one in {SHARE} from there on, and in the whole piece more than {ONE_SIDED} for each as far higher: choices, fitted to the files read so far")
    lines.append(f"{found['word']:<9} {found['why']}.")
    if found["word"] == "CLEAR":
        plain = " It speaks for the numbers of the file; a GPU that computes in 16 bits is another reading." if new["backend"] == "plain" else ""
        lines.append(f"          This holds for {new['file']}, read by {computed(new)}.{plain}")
    return lines


def add_compare_command(parsers):
    import argparse

    from .pieces import names

    p = parsers.add_parser("compare", help="lays readings side by side: has a file lost something?", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("readings", metavar="READING", nargs="+", help="REFERENCE NEW, and behind them the same for every further set")
    p.add_argument("--stronger", action="store_true", help="you expect REFERENCE to score higher, such as the original, or a file of 8 bits beside one of 4: only lost pieces are judged")
    p.add_argument("--told", type=names, default=[], metavar="KINDS", help="kinds that are printed and not judged, such as a language that the model is not made for; a lost piece counts in them too. Choose them before you read")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file: the word, the SHA-256 of the files and of the pieces, and every number when the readings can be compared")
    p.set_defaults(run=_run)


def _good(p):
    count = lambda x: isinstance(x, list) and len(x) == 2 and type(x[0]) is int and x[0] > 0 and isinstance(x[1], str) and x[1]
    return isinstance(p, dict) and all(isinstance(p.get(k), str) and p[k] for k in ("id", "kind")) and count(p.get("front")) and count(p.get("rest")) and isinstance(p.get("scores"), list)


def _load(path):
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise Unusable(f"{path} can not be read: {error.strerror}") from error
    except ValueError:
        found = None
    if not isinstance(found, dict) or found.get("format") != 1 or not isinstance(found.get("pieces"), list) or not found["pieces"]:
        raise Unusable(f"{path} is no reading of the command read")
    if "set" not in found:
        raise Unusable(f"{path} does not say from which set its pieces are: let the file read them again with this version of the command read")
    for n, p in enumerate(found["pieces"], 1):
        if not _good(p) or not all(type(x) in (int, float) for x in p["scores"]):
            raise Unusable(f"{path}: piece number {n} is not whole: it needs an id, a kind, the counts and sums of its tokens, and a number for every token")
    if found["set"] is not None and (type(found["set"]) is not int or not 1 <= found["set"] <= SETS):
        raise Unusable(f"{path} names a set that the command pieces does not have")
    if len({p["id"] for p in found["pieces"]}) < len(found["pieces"]):
        raise Unusable(f"{path} holds two pieces with one id")
    return found


def _run(a):
    from .new_file import whole_or_none

    if len(a.readings) % 2:
        raise Unusable("compare takes a pair of readings for every set, REFERENCE and NEW")
    readings = [_load(path) for path in a.readings]
    pairs = list(zip(readings[::2], readings[1::2]))
    found = verdict(pairs, a.told, a.stronger)
    if a.json:
        about = {name: {key: reading.get(key) for key in (*SAID[:-1], "bytes", "bits", "gpu", "in_front")} for name, reading in zip(("reference", "new"), pairs[0])}
        bounds = {"lower": LOWER, "by_chance": BY_CHANCE, "enough": ENOUGH, "far": FAR, "many": MANY, "share": 1 / SHARE, "one_sided": ONE_SIDED, "gone": GONE, "heavy": HEAVY}
        read = [{name: x.get("pieces_sha256") for name, x in zip(("reference", "new"), pair)} for pair in pairs]
        with whole_or_none(a.json) as out:
            json.dump({"exit": EXIT[found["word"]], **found, **about, "pieces_sha256": read, "told": a.told, "stronger": a.stronger, "bounds": bounds}, out, indent=1)
    print("\n".join(in_words(found, pairs)))
    return EXIT[found["word"]]

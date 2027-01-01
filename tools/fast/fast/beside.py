"""Compare pairs of replies from ask or readings from read.

    uv run fast.py compare REFERENCE NEW
    uv run fast.py compare REFERENCE NEW REFERENCE2 NEW2

Sums and only
  BELOW   In either wording NEW loses more than it wins with two-sided sign test p < 0.05.
  CLEAR   Ask each set in full. The paired 95% interval must start above -2 points in both wordings.
  OPEN    Finish --sets sums,only first. If still OPEN, add --sets sums2,only2 and compare both pairs.
  After 2,000 calculations keep the reference if still OPEN.
  Both wordings together give one sign per calculation for information only.
  Judge at most three files of one model by these questions. The best of many scores too well.

Conversations
  Facts and names score the last answer in each chat. A cut final answer counts as wrong.
  Both use the same sign test for BELOW. Otherwise facts reports the change without OPEN.
  Names also tests each frame. A net loss in any frame with Holm-adjusted p < 0.05 gives BELOW.
  The correction covers all frames asked. Only changed scores get an example. JSON lists every frame.
  CLEAR needs the full names set and a paired 95% lower end above -2 points.
  For OPEN add --sets names2 and compare both pairs. If still OPEN, keep the reference.

All replies
  Use each set once. Match settings and model hashes or pinned revisions across pairs.
  The worst judged set decides. Extra cuts and broken replies are advisory for calculations and conversations.

Cut and broken replies
  For problems and copies, more cuts or broken replies with paired sign p < 0.05 give BELOW.
  At 300 questions or more, a rise over 1 point in cut or 0.5 points in broken replies also counts.
  For example, a rise from 0.5% to 3% is 2.5 points. For copies use 57 questions.
  For problems, an accuracy loss over 3 percentage points at 300 questions gives BELOW.
  For copies the limit is 5 points at 57 questions. Both sets also use the sign test above.
  Shorter runs of these two sets stay OPEN unless BELOW. Otherwise they are CLEAR.
  VOID means incompatible runs or no complete visible reply on one side in a set.
  Read the notes on prompts and machines.

Readings only
  Use the same runtime, backend, GPU and --fp32 setting. Supply sets in order, then any
  extra text. Differences are NEW minus REFERENCE in log probability to five decimals.
  LOST    A piece drops over 1 per token on average. Or a suffix has at least 10 drops
          over 3 covering at least a fifth of it, and such drops outnumber rises over 3
          by more than four to one in the piece. Check again with --plain if available.
  BELOW   In two sets a kind with at least 20 pieces drops over .03 per token on average
          with two-sided p below .05 by signs (mostly lower) or sign flips. Above 30
          differences the flip test samples and subtracts three standard errors.
  OPEN    Gather more evidence. With --stronger, unjudged kinds alone allow CLEAR.
          --fp32 turns CLEAR into OPEN. LOST and BELOW take precedence.
  CLEAR   No lost piece or judged kind below or open. Check speed and right answers too.
  VOID    The readings cannot be paired, for example because the tokens differ.
  Other piece and heavy-tail notes are advisory. Heavy counts mean changes over .3.

Exit codes are 0 for CLEAR, 1 for LOST or BELOW, 2 for VOID or unreadable input and 3 for OPEN.
"""
import json
import math
import statistics
from bisect import bisect_left
from collections import Counter
from decimal import Decimal, InvalidOperation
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
    result = {"word": word, "why": why, "sets": sets, "heavy": heavy}
    if word == "OPEN" and once and not own and not asked:
        result["next_set"] = numbered + 1
    return result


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


def _loss_points(text):
    from argparse import ArgumentTypeError

    try:
        points = Decimal(text)
        if points.is_finite() and 0 <= points <= 100:
            return points
    except InvalidOperation:
        pass
    raise ArgumentTypeError("give --most-lost a number from 0 to 100 in percentage points")


def add_compare_command(parsers):
    import argparse

    from .arguments import above_zero
    from .pieces import names

    p = parsers.add_parser("compare", help="lay readings or replies side by side", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("readings", metavar="FILE", nargs="+", help="REFERENCE NEW for each pair of files")
    p.add_argument("--stronger", action="store_true", help="read only, expect a stronger reference and judge only lost pieces")
    p.add_argument("--told", type=names, metavar="KINDS", help="read only, choose descriptive kinds in advance. Lost pieces still count")
    p.add_argument("--json", metavar="REPORT", help="new report with verdict and run details. For replies it includes totals, tests, bounds and notes. Original model hashes may be null")
    p.add_argument("--show", type=above_zero, metavar="N", help=(
        "replies only, up to N ids per set and direction with expected answer and first 80 characters of each reply. "
        "Names always shows one example per changed frame."))
    p.add_argument("--most-lost", type=_loss_points, metavar="POINTS", help="replies only, set the sums interval margin (default 2 points). Also cap observed loss on problems and copies. Use 0 to 100 percentage points")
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
    from . import right
    from .new_file import whole_or_none
    from .reply_fields import is_replies

    if len(a.readings) % 2:
        raise Unusable("Give compare two reply files per pair or a pair of readings for every set.")
    show = getattr(a, "show", None)
    most_lost = getattr(a, "most_lost", None)
    replies = [is_replies(path) for path in a.readings]
    if any(replies):
        if not all(replies):
            raise Unusable("Compare replies separately from readings.")
        if a.stronger or a.told is not None:
            raise Unusable("Leave out --stronger and --told when comparing replies.")
        return right.compare(a.readings, a.json, show, most_lost)
    if show is not None:
        raise Unusable("Leave out --show when comparing readings.")
    if most_lost is not None:
        raise Unusable("Leave out --most-lost when comparing readings.")
    a.told = a.told or []
    readings = [_load(path) for path in a.readings]
    pairs = list(zip(readings[::2], readings[1::2]))
    found = verdict(pairs, a.told, a.stronger)
    if found["sets"]:
        from .coverage import readings as summary
        found["coverage"] = summary(pairs[0], sum(len(s["pieces"]) for s in found["sets"]), found["word"])
        print(*found["coverage"]["lines"], sep="\n")
    if a.json:
        about = {name: {key: reading.get(key) for key in (*SAID[:-1], "bytes", "bits", "gpu", "in_front")} for name, reading in zip(("reference", "new"), pairs[0])}
        bounds = {"lower": LOWER, "by_chance": BY_CHANCE, "enough": ENOUGH, "far": FAR, "many": MANY, "share": 1 / SHARE, "one_sided": ONE_SIDED, "gone": GONE, "heavy": HEAVY}
        read = [{name: x.get("pieces_sha256") for name, x in zip(("reference", "new"), pair)} for pair in pairs]
        with whole_or_none(a.json) as out:
            json.dump({"exit": EXIT[found["word"]], **found, **about, "pieces_sha256": read, "told": a.told, "stronger": a.stronger, "bounds": bounds}, out, indent=1)
    print("\n".join(in_words(found, pairs)))
    return EXIT[found["word"]]

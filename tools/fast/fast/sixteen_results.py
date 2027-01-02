"""Summarize differences in the three precision modes and recommend a width."""
from . import precision
from .check_file import Line
from .inplace import find_decoder
from .kinds import unrolled

LIMITS = dict(mean_kl=0.001, worst_kl=0.05, changed_share=0.05)
MODES = ("fp32", "fp16", "fp16_fp32_accum")


def location(place):
    return f"{place['operator']} in layer {place['layer']}"


def failure(fault):
    if "rows" in fault:
        return (f"{fault['reason']}, which a GPU raises, in {fault['rows']:,} of {fault['of']:,} rows of the weights "
                f"at {location(fault)} (row {fault['row']:,}: {fault['value']:.3g})")
    return f"{fault['reason']} at {location(fault)} ({fault['value']})"


def numbers(logs, kl, changed, s):
    return dict(tokens=len(kl[s]), logp32=float(logs[0, s].mean()), logp16=float(logs[1, s].mean()),
                mean_kl=float(kl[s].mean()), worst_kl=float(kl[s].max()), changed=int(changed[s].sum()), changed_share=float(changed[s].mean()))


def column(walk, logs, kl, changed, i):
    d = walk.reports[i]
    if d.get("invalid"):
        return Line(False, failure(d["failure"]), d)
    logs, kl, changed = logs[[0, i]], kl[i-1], changed[i-1]
    d.update(numbers(logs, kl, changed, slice(None)))
    d["pieces"] = {name: numbers(logs, kl, changed, s) | {"ids": walk.pieces[name]} for name, s in walk.ranges.items()}
    d["windows"] = {name: [numbers(logs, kl, changed, slice(i, min(s.stop, i + 512))) for i in range(s.start, s.stop, 512)]
                    for name, s in walk.ranges.items() if s.stop - s.start > 512}
    p = d["largest"]
    worst = int(kl.argmax())
    piece = next(name for name, s in walk.ranges.items() if s.start <= worst < s.stop)
    d["worst_at"] = dict(piece=piece, position=int(walk.pos[worst]))
    text = (f"{p['value']:.6g} ({p['share']:.2%} of 65,504) after {location(p)}, "
            f"mean KL {d['mean_kl']:.3g}, worst {d['worst_kl']:.3g}, {d['changed']} of {d['tokens']} likeliest tokens change")
    if "failure" in d:
        return Line(False, failure(d["failure"]) + ", " + text, d)
    if any(d[k] > v for k, v in LIMITS.items()):
        return Line(False, f"next-token chances differ too much, worst KL at {piece} position {walk.pos[worst]}, " + text, d)
    return Line(True, text, d)


def allowed_modes(walk):
    # A short sample cannot establish that a long conversation is safe with half sums.
    note = find_decoder(walk.container).items.get(precision.NOTE) if walk.container else None
    wide = precision.for_slots(walk.slots) or note == precision.NOTES[precision.ACCUM]
    return MODES[2:] if wide else MODES[1:]


def judge(walk, logs, kl, changed, wanted=None):
    lines = {MODES[i]: column(walk, logs, kl, changed, i) for i in (1, 2)}
    allowed = allowed_modes(walk)
    best = next((name for name in allowed if lines[name].passed), "fp32")
    # A sample can miss small decays and the norm epsilon that rounds to zero.
    if unrolled(walk.call.inputs, (t.name for t in walk.call.graph.tensors)) == "Olmicro":
        best = "fp32"
    key = wanted or (best if best != "fp32" else allowed[0])
    line = lines[key]
    details = line.details | dict(recommended=best, columns={k: v._asdict() for k, v in lines.items()}, product_seconds=walk.elapsed)
    label = best if key == best else f"{best} recommended, {key} checked"
    if key not in allowed:
        return Line(False, "This file needs sums in 32 bits.", details)
    return Line(line.passed, f"{label}, {line.sentence}", details)

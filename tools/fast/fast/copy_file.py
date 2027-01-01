"""Preview draft files and repeat a copy file's checks from OLD without writing it."""
import sys
from types import SimpleNamespace

from .container import Container
from .errors import Refused


def description(path, *, preview=False):
    model = Container(path)
    note = next((s.items["model_drafts"] for s in model.sections if isinstance(s.items.get("model_drafts"), str)), "")
    info = {"taken": True, "changed": False}
    if preview:
        from . import lift
        from .check_lift import draft_source
        from .old_graph import Model

        for s in model.sections:
            if s.kind != "TFLiteModel" or not s.model_type.endswith("prefill_decode"):
                continue
            if draft_source(model, s, Model(model.source, s.begin)):
                info["scales"] = lift.draft_fact(s)
                if not note:
                    info["scales"] = "The small scales of this decoder are raised for 16-bit activations, with matching factors. Draft takes this file. File cannot rewrite it."
                    return info
    if not note.startswith("copy ") and "scales" not in info:
        return None
    from .check_file import File
    from .hand_out import DRAFTER

    file = File(path)
    decoder = file.decoder
    kind = note.partition(" ")[0]
    if "verify" not in decoder.signatures or not any(g.model_type == DRAFTER for g in file.helpers):
        raise Refused(f"The {kind} file lacks a verifier or the model that hands out drafts.")
    decoder.cache_layout
    inputs = decoder.ports("verify")[0]
    n = int(decoder.subgraph("verify").tensors[inputs["tokens"]].shape[-1]) - 1
    if (kind not in ("copy", "look_ahead", "dspark", "dflash", "dflash2") or
            note not in (f"{kind} {n} one_operator", f"{kind} {n} pairs") or not 1 <= n <= (15 if kind == "copy" else 8)):
        raise Refused(f"The {kind} note disagrees with the number of drafts in verify.")
    return info | {"drafts": {"kind": kind, "for_each_pass": n, "check": note.split()[-1]},
                   "context": decoder.slots(), "gpu_only": file.only_on_a_gpu}


def lines(old, new, gpu, threads, *, no_gpu=False):
    from . import check_drafts, drafting, origin
    from .check_file import Line

    report = description(new.path)
    words = origin.graph_words(Container(new.path).system)
    options = dict(zip(words.split(), words.split()[1:]))
    path = options.get("--path")
    if path not in (None, "cpu", "metal", "webgpu", "opencl"):
        raise Refused("The copy file names an unknown backend.")
    args = SimpleNamespace(old=str(old.path), drafter="copy", drafts=report["drafts"]["for_each_pass"],
                           path=path, runtime=options.get("--runtime"), form=drafting.named_in(words),
                           threads=threads, no_test=False, gpu=gpu, no_gpu=no_gpu)
    both = drafting.Both(args, None, out=sys.stderr)
    both.read_weights(None)
    both.prove()
    yield "proof", Line(True, f"random decoder and history checks passed, largest difference {both.worst:.1e}")
    yield from check_drafts.lines(both, str(new.path), args)

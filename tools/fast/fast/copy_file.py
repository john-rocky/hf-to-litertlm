"""Recognize a copy file and repeat its checks from OLD without writing it."""
from types import SimpleNamespace

from .container import Container
from .errors import Refused


def description(path):
    model = Container(path)
    note = next((s.items["model_drafts"] for s in model.sections if isinstance(s.items.get("model_drafts"), str)), "")
    if not note.startswith("copy "):
        return None
    from .check_file import File
    from .hand_out import DRAFTER

    file = File(path)
    decoder = file.decoder
    if "verify" not in decoder.signatures or not any(g.model_type == DRAFTER for g in file.helpers):
        raise Refused("The copy file lacks a verifier or the model that hands out drafts.")
    inputs = decoder.ports("verify")[0]
    n = int(decoder.subgraph("verify").tensors[inputs["tokens"]].shape[-1]) - 1
    if note not in (f"copy {n} one_operator", f"copy {n} pairs") or not 1 <= n <= 15:
        raise Refused("The copy note disagrees with the number of drafts in verify.")
    return {"taken": True, "changed": False, "drafts": {"kind": "copy", "for_each_pass": n, "check": note.split()[-1]},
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
    both = drafting.Both(args, None)
    both.read_weights(None)
    both.prove()
    yield "proof", Line(True, f"random decoder and history checks passed, largest difference {both.worst:.1e}")
    yield from check_drafts.lines(both, str(new.path), args)

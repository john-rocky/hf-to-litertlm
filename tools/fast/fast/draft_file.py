"""Read an existing verify graph and recover the language model for a new draft."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import contract, metadata, origin
from .check_draft_source import compare, draft_info
from .check_file import File, Line
from .container import Container
from .errors import Refused
from .fields import open_graph
from .hand_out import DRAFTER, EMBEDDER
from .pack import digest_of, need_room, write_sections
from .weight_map import opened


def trained(note):
    """Recognize trained drafts without taking over the copy command."""
    if not isinstance(note, str) or not note.startswith(("dspark ", "dflash ", "dflash2 ", "look_ahead ")):
        return False
    return note.endswith((" pairs", " rows")) or note.startswith("look_ahead ") and note.endswith(" one_operator")


def repeat(old, new, output_name):
    """Use the proof of the edit for files rewritten in place."""
    if not trained(new.draft_note):
        return False
    if "verify" not in old.decoder.signatures or new.draft_note != old.draft_note:
        return True
    if output_name is not None or new.activation_note != old.activation_note:
        return False
    return not str(Container(new.path).system.get("made_with", "")).startswith("file ")


def again(old, new, gpu, threads, *, no_gpu=False):
    """Repeat the independent checks that need no draft checkpoint."""
    from types import SimpleNamespace
    from . import check_drafts
    from .check import _answer_lines
    from .check_conditions import compare_conditions

    with plain(old.path) as path:
        base = old if path == old.path else File(path, check_gates=True)
        try:
            Container(new.path).check_hashes()
        except Refused as why:
            yield "numbers", Line(False, str(why))
            return
        if why := check_drafts.small_scales(new):
            yield "numbers", Line(False, why)
            return
        yield "graphs", compare_conditions(base, new) or Line(True, "Static GPU checks passed.")
        yield "numbers", compare(path, new, None, Line(True, "Read the two files"))
        yield from _answer_lines(base, new, gpu, threads, no_gpu=no_gpu)
        kind, count, _ = new.draft_note.split()
        a = SimpleNamespace(old=path, gpu=gpu, threads=threads, no_gpu=no_gpu, no_test=False, drafter=kind)
        yield from check_drafts.replies(new, a, int(count))


def replacing(a, base):
    if base == a.old:
        return a
    from argparse import Namespace

    previous = dict(path=a.old, bytes=Path(a.old).stat().st_size, sha256=digest_of(a.old))
    return Namespace(**(vars(a) | dict(old=base, previous=previous)))


def source_note(a, digest, config):
    # A recovered file can be temporary. Keep the name of the user's input.
    if hasattr(a, "previous") and not config.conv_layers:
        return f"{Path(a.previous['path']).name}, sha256 {a.previous['sha256']}"
    return f"{Path(a.old).name}, sha256 {digest}"


def section(container):
    for s in container.sections:
        if s.kind == "TFLiteModel" and s.model_type.endswith("prefill_decode") and trained(s.items.get("model_drafts")):
            return s


def read(container, decoder):
    model = opened(container, decoder)
    if "verify" not in model.signature_names:
        raise Refused("model_drafts names a missing verify graph.")
    call = model.signature("verify")
    try:
        info = draft_info(call, decoder.items["model_drafts"])
    except (KeyError, IndexError, ValueError):
        raise Refused("model_drafts disagrees with verify") from None
    return call, info


@contextmanager
def plain(path, container=None):
    """Use a plain file for all the usual proofs, calibration and comparisons."""
    if container is None:
        container = Container(path)
    decoder = section(container)
    if not decoder:
        yield path
        return
    call, _ = read(container, decoder)
    container.check_hashes()
    if why := contract.draft_layout(container):
        raise Refused(why)
    if "model_passes" in decoder.items or any(name.startswith(("kv_cache_r_", "kv_cache_lr_", "kv_cache_c_")) for name in call.inputs):
        # The queues change even the language layers in decode. Recover the exact file before that change.
        name, _, digest = str(container.system.get("made_from", "")).rpartition(", sha256 ")
        if name.endswith(".litertlm") and Path(name).name == name and "\\" not in name:
            old = Path(path).with_name(name)
            if not old.is_symlink() and old.is_file() and digest_of(old) == digest:
                yield checked(path, str(old))
                return
        raise Refused("The states of this decoder depend on the draft model. Put the original base file beside it or run draft on that file.")
    with tempfile.TemporaryDirectory() as folder:
        old = str(Path(folder) / "base.litertlm")
        need_room(old, container.source.size)
        net = contract.Net(call)
        # Only the draft caches get the extra rows behind the checked words.
        ports = {net.exits[id(t)] for op in call.graph.operators if op.kind == contract.WRITE and net.rows_behind(op)
                 for t in op.outputs if id(t) in net.exits}
        if not ports:
            raise Refused("Could not separate the caches of the draft model.")
        without_drafts(container, decoder, ports, old)
        yield checked(path, old)


def checked(path, old):
    line = compare(old, File(path), None, Line(True, ""))
    if not line.passed:
        raise Refused(line.sentence)
    return old


def without_drafts(container, decoder, ports, path):
    """Close the draft outputs and keep what computes the remaining ones. The plain decoder must pass its own proof."""
    from . import regraph

    tables = open_graph(container, decoder)
    model = regraph.read_tables(tables)
    before = regraph.Uses(model)
    model.signatureDefs = [s for s in model.signatureDefs if s.signatureKey != b"verify"]
    for s in model.signatureDefs:
        g = model.subgraphs[s.subgraphIndex]
        s.inputs = [p for p in s.inputs if p.name.decode() not in ports]
        s.outputs = [p for p in s.outputs if p.name.decode() not in ports and p.name != b"activations"]
        inputs, need = {p.tensorIndex for p in s.inputs}, {p.tensorIndex for p in s.outputs}
        g.inputs = np.array([i for i in g.inputs if i in inputs], "<i4")
        g.outputs = np.array([i for i in g.outputs if i in need], "<i4")
        kept = []
        for op in reversed(g.operators):
            if need.intersection(op.outputs):
                kept.append(op)
                need.update(op.inputs)
        g.operators = kept[::-1]
    buffers = regraph.sweep(model, before)
    graph = regraph.written(model, [tables.inside[i] for i in buffers])
    pictures = any(any(p.name == b"embeddings" for p in s.inputs) for s in model.signatureDefs)
    parts = []
    for s in container.sections:
        if s.model_type == DRAFTER or s.model_type == EMBEDDER and not pictures:
            continue
        if s is decoder:
            notes = s.items.copy()
            del notes["model_drafts"]
            parts.append((s.number, notes, lambda: graph))
        elif s.kind == "ExecutorMetadataProto":
            meta = metadata.ExecutorMetadata.FromString(bytes(container.data(s)))
            states = meta.llm_executor_metadata.state_buffers
            for i in reversed(range(len(states))):
                if states[i].decode_input_name in ports:
                    del states[i]
            parts.append((s.number, s.items, lambda data=meta.SerializeToString(): (data,)))
        else:
            parts.append((s.number, s.items, lambda s=s: (container.data(s),)))
    # Preserve the parent evidence used by draft and the automatic search.
    system = {k: container.system[k] for k in ("checkpoint_sha256", "model_sha256") if k in container.system}
    system.update({k: container.system["old_" + k] for k in origin.ORIGIN if "old_" + k in container.system})
    write_sections(path, parts, system)

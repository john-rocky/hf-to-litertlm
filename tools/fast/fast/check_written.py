"""The checks of a file that the command `model` has just written, one line after the other."""
from . import check_checkpoint, check_memory, half_products, original_side, progress
from .arguments import CPU_TABLE
from .check_opens import ran_on_gpu, reason_not_to_ask
from .check_original import checks, ends_told, opens_alone
from .check_sums import summary
from .check_texts import reading_work
from .container import Source
from .errors import Refused, Unusable
from .lists import each_once
from .next_steps import NEXT, say_next, say_what_is_usual
from .old_graph import Model
from .read_lm import read
from .report import collected, weights_hash


def test(a, path, matrices, chat, original, report, clock, by_text, author=None, *, graph, expected=None):
    """True when every check passes; the first one that fails is the last one."""
    progress.step("reading the numbers again from the new file")
    if getattr(original.config, "hybrid", None):
        from .hybrid_proof import compare_file
        same = report["same_weights"] = compare_file(path, matrices, graph)
    else:
        cpu_table = CPU_TABLE in getattr(a, "form", ())
        same = report["same_weights"] = compare(path, matrices, graph, original.config.parts, cpu_table=cpu_table,
                                               by_index=original.config.channels_apart, config=original.config)
    clock.stop("read again")
    result = "every byte as computed" if same["same"] else same["after"].get("why", "NOT as computed")
    print(f"numbers   {same['before']['matrices']} matrices and rows, read again from the new file: {result}", flush=True)
    if a.no_test:
        print("answers   not tested")
    if a.no_test or not same["same"]:
        return same["same"]
    prior = getattr(a, "agreement", None)
    if original.kind in check_checkpoint.KINDS:  # these are read once more by a reader that shares no code with the writer's
        prior = None
        original = check_checkpoint.original(original.folder, original.config.cache)
    report["test"] = {"passed": False, "checks": []}
    if not getattr(original.config, "inkling", False):
        say_next(NEXT["scores" if author else "numbers"])
    early = getattr(a, "sums_first", False)
    original_side.folder.set(getattr(a, "original_side", None))
    original_side.written.set(report.setdefault("original_files", {}) if original_side.folder.get() else None)
    half, sums = half_products.requested(report["form"]["decode"]), a.bits == 4 and not a.no_sums and not early
    texts = by_text or "kv_cache" in report
    reads = reading_work(texts, sums)

    def lines():
        checked = checks(path, chat, original, a.threads, by_text, author, no_sums=a.no_sums, expected=expected,
                         options=getattr(a, "retry_options", ()), prior=prior, sums_first=early)
        for name, line in checked:
            yield name, line
            if "runtime_bytes" in line.details:
                if not reason_not_to_ask(a):
                    skipped = check_memory.stopped(line.details, original.folder, path, "the GPU open check", gpu=True)
                    yield "opens", skipped._replace(details=skipped.details | {"opened": None})
                return
        yield "opens", opens_alone(path, reason_not_to_ask(a))

    for name, line in ends_told(lines()):
        if "runtime_bytes" in line.details:
            line = check_memory.with_example(line, getattr(a, "example", None))
        stopped = not line.details.get("finished", True)
        word = line.details.get("status") or (("ok" if line.details.get("shown", True) else "--") if line.passed else "STOPPED" if stopped else "FAILED")
        sentence = line.sentence
        if "runtime_bytes" in line.details and original_side.folder.get():
            # The parent gives the file its final name and updates the report.
            sentence = sentence.replace(line.details["retry"], "the same command")
        print(f"look at   {sentence}" if name == "look at" else f"{name:9} {word:7} {sentence}", flush=True)
        clock.stop(name)
        report["test"]["checks"].append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": clock.parts[name]} | line.details)
        if "cache_clipping" in line.details and "kv_cache" in report:
            report["kv_cache"]["held_out"] = line.details["cache_clipping"]
        if "runtime_bytes" in line.details:
            report["why_not"] = f"To finish the runtime checks on a larger computer, run {line.details['retry']}"
            report["test"].update(finished=False, verdict=report["why_not"])
            continue
        if not line.passed and word not in ("not run", "inconclusive"):
            return None if stopped else False  # a run that was stopped says nothing about the file
        if name == "agreement":
            say_what_is_usual(line.details)
        if reads and name == ("products" if by_text else "agreement"):
            say_next(f"the original and the numbers of the file read {reads}")
        elif name == ("sums" if sums else "texts" if texts else "agreement") and line.details.get("reader") != "plain" and word != "not run":
            say_next("control checks that a wrong scale changes the scores" if half else NEXT["texts"])
        elif name in NEXT and name not in ("agreement", "products", "texts"):
            say_next(NEXT[name])
    note = summary(report["test"])
    if not report["test"].get("finished", True):
        return None
    if note:
        report["test"]["verdict"] = note
        print(f"note      {note}", flush=True)
    if half and not a.no_gpu and not ran_on_gpu(report["test"]["checks"]):
        report["test"].update(needs_gpu=True, finished=False)
        return None
    report["test"]["passed"] = True
    return True


def compare(path, matrices, graph=None, parts=(), *, cpu_table=False, by_index=False, config=None):
    """`by_index`: the decoder is found by the numbers of its tensors in the proved graph, where no other reader of this tool knows its layers."""
    before = collected(matrices) if all(hasattr(m, "codes_hash") for m in matrices.values()) else weights_hash(matrices)
    try:
        if parts:
            from .hybrid_proof import opened
            from .pass_checks import stored
            if graph is not None:
                opened(path).check_constants(Model(Source(graph)))
            after = weights_hash(stored(path, matrices))
            return {"before": before, "after": after, "same": before == after}
        if graph is not None and (any(n in matrices for n in ("output_query", "fusion_alpha", "0.idx_k")) or any(n.endswith(".kva") for n in matrices) or by_index):
            from .bailing_file import reread
            new = reread(path, graph, matrices)
        else:
            new = read(path)
            if graph is not None:
                new.model.check_constants(Model(Source(graph)))
            if new.config.alibi:
                from .check_classic import check_alibi
                check_alibi(new.model, new.config, new.config.activation_note)
        if getattr(config, "dash", False):
            from .check_ocr_dash import check_marker
            check_marker(new.model.signature("decode"), config)
        each_once(new.model.table)
        if cpu_table:
            from .embedder import table_of
            from .places import width

            if (new.config.decode_input, new.config.prefill_input) != ("embeddings", "embeddings") or "embed" in new.matrices:
                raise Refused("Prompt and reply must take vectors from the CPU token table.")
            # The decoder no longer names this matrix. Prove the lookup and hash its bytes too.
            new.matrices["embed"] = table_of(new.container, new.config, padding=width(new.config) - new.config.hidden)
        # Do not fault in every page of a large mapping just to hash its weights.
        with open(path, "rb") as file:
            after = weights_hash(new.matrices, file)
    except (Refused, Unusable) as e:
        after = {"why": f"FAILED, this tool does not understand it: {e}"}
    return {"before": before, "after": after, "same": before == after}

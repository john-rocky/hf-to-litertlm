"""The command `model`: an original model goes in, a finished file comes out.

The weights pass through memory a run of rows at a time, so with plain rounding the memory that is needed hardly grows with the model. With
--rounding text a whole layer of the original is in memory, and in the test the matrix that gives the scores as well, with the scores of a text for
each of the --threads. What the original or the words of the command give reason to refuse is refused before the first byte of the new
file is written.
"""
import itertools
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import __version__, blocks, contract, forms, hf_config, interrupted, metadata, pack, precision, progress, read_hf, spread
from .arguments import add_forms, add_threads
from .by_inputs import AT_ONCE, need_room, rounded_by_inputs
from .check import NO_GPU
from .check_opens import check_opens, reason_not_to_ask
from .check_original import checks
from .check_stopped import Limit, NotFinished, not_finished
from .check_template import check_template, tokens_of
from .container import Source
from .decoder import write_graph
from .errors import Refused, Unusable
from .find_model import find_model
from .layers_from import Ranges, below_minimum, open_layers, use_ranges
from .languages import kinds, lacking, warning
from .lists import each_once
from .loops import add_loops, running
from .names import test_command
from .new_file import check_names, named_by_result, need_runtime, open_new, waiting_name, write_report
from .old_graph import Model
from .plans import low_scores, other_attention
from .prove import Weights
from .quantize import FINE, KEPT, Rounded, check_width, rounded, weights_per_scale
from .read_lm import read
from .next_steps import read_it, try_it
from .prompt_lengths import LENGTHS
from .origin import check_checkpoint, checkpoint_digest, checkpoint_state, of_a_model
from .report import ROLES, form_in_words, peak_memory, scheme, weights_hash
from .rewrite import prove_graph, without_precision
from .text_inputs import LONG, MOST, TEXT, chosen, in_pieces, read_talks, sample_talks

FAMILY = {"qwen3": "qwen3", "qwen2p5": "qwen2"}  # {type of the runtime: model_type in config.json}; a MiniCPM5 says llama there

# What begins behind a line of the test and can take minutes. Nothing is printed while it runs, so it is said before.
NEXT = {
    "scores": "spread: the original reads some tokens in both coordinates",
    "spread": "weights: every number of the file is compared with the original's",
    "numbers": "weights: every number of the file is compared with the original's",
    "kernels": "logits: the new graph is compared with a plain decoder, layer by layer",
    "control": "limits: the scores of every attention are looked at",
    "prompts": "agreement: the original itself reads a short text, in numbers of 32 bits",
    "agreement": "answers: the released runtime does some small tasks on this CPU",
    "products": "texts: the original and the numbers of the file read short texts in 20 kinds",
    "texts": "answers: the released runtime does some small tasks on this CPU",
}


def add_model_command(parsers):
    p = parsers.add_parser("model", help="write a file from the original model", description=__doc__.splitlines()[0])
    p.add_argument("model", help="a folder with config.json and safetensors files, or a name on Hugging Face: owner/model for the newest revision, owner/model@REVISION for another")
    p.add_argument("new", type=Path, help="the file to write; its name ends with .litertlm")
    p.add_argument("--bits", type=int, choices=(4, 8), required=True, help="4: smaller and faster; 8: closer to the original")
    p.add_argument("--rounding", choices=("plain", "text"), default="plain", help=f"with --bits 4: plain, the default, rounds from weight values alone; text uses {TEXT} (up to {MOST} with --text) to reduce error in projection products. Text is on trial: it can lose right answers on tasks unlike its text, so compare both files on your own questions.")
    p.add_argument("--text", type=Path, metavar="FILE", help=f"with --rounding text, your own talks in place of the ones that come with the tool: a JSON list of [question, answer], the kinds mixed, up to {MOST * LONG:,} tokens. Take the languages and the kinds of text that the file will be used for: what the text does not hold can lose the most. sample_text_ko_ar.json, beside this tool's code in fast/, is the tool's own text with 42 talks in Korean and Arabic between them")
    p.add_argument("--spread", action="store_true", help="with --rounding text: spread the few large numbers of the hidden state over all of them first. Before the rounding the scores stay the same. Most matrices of a layer then get one scale a row: q, k, v, gate and up. The two others, o and down, get what --scales fit would give them; with --scales, all get what it says. A model that shares its token table with the output or normalizes between passes gets a small 8-bit matrix more. Not for models with a norm behind the attention or the feed-forward part (Olmo 2 and 3, LFM 3)")
    p.add_argument("--scales", choices=("128", "64", "32", "fit", "row", "mixed"), help="with --bits 4, how many weights of a layer's matrix share one scale (default 32, and 128 with --rounding text but without --spread; fewer where a width does not divide). fit: 128, 64 or 32 for each matrix, chosen for the large GPU of a Mac (fitted to files of four models on an M5 Max). row: one 32-bit scale a row, the smallest layers; mixed: 32 for the gate and up matrices, one a row for all others; both need --rounding text")
    p.add_argument("--output-scales", choices=("128", "64", "32", "row"), help="with --bits 4, how many weights share one scale in the output matrix and in a 4-bit token table (default 32, whatever --scales says). More make the file about one percent smaller and round these matrices more coarsely. row: one 32-bit scale a row, which needs --rounding text")
    p.add_argument("--output-bits", type=int, choices=(4, 8), help="with --bits 4, bits of the output matrix (default 4, and 8 for Qwen 3.5, as in the files that are published for that family). 8 make a larger file, and each token of a reply takes longer")
    p.add_argument("--table", type=int, choices=(8, 4), help="bits of the token table (default 8, and 4 with --rounding text where the output matrix has 4 bits); 4 shares the output matrix if the original ties them")
    p.add_argument("--context", type=int, help=f"room for this many tokens of prompt and answer, a multiple of 4 (default {hf_config.CONTEXT}; a little less where that is also a size of the model, and less if the model was made for less)")
    p.add_argument("--template", type=Path, help="a chat template to use in place of the author's")
    p.add_argument("--type", choices=metadata.TYPES, default=metadata.TYPES[0], help="the model's type as the runtime calls it. With a name other than generic_model, the runtime may let a GPU round the inputs of the matrices with one scale a row to 8 bits while it reads a prompt, to save time at the risk of worse answers: time both files on your GPU, and ask both the same questions. It then also reads the calls of tools as it does for that family. For Qwen3, Qwen2.5 and MiniCPM5 and models made from them")
    p.add_argument("--layers-from", type=Path, metavar="OLD.litertlm",
                   help="reuse layers from a file built by model with the same checkpoint, rounding and calibration tokens. For a folder the checkpoint digest must match")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write a report for programs into this new file")
    p.add_argument("--no-test", action="store_true", help="do not run the released runtime on the new file")
    p.add_argument("--no-gpu", action="store_true", help=NO_GPU)
    add_forms(p)
    add_threads(p)
    add_loops(p)
    p.set_defaults(run=run)


def run(a):
    """The report for programs is written whatever the end is."""
    check_names(a.new, a.json)
    if not a.no_test:
        need_runtime()
    out = open_new(a.json, a.new) if a.json else None
    report, clock = {"command": sys.argv, "changed": False}, Clock()
    try:
        report["exit"] = convert(a, report, clock)
    except BrokenPipeError:
        report.update(why_not="The output pipe closed.", exit=1)
        raise
    except BaseException as e:
        why, code = (str(e), 3 if isinstance(e, Refused) else 2) if isinstance(e, (Refused, Unusable)) else ("The tool has a fault of its own.", 4)
        report |= interrupted.fields(a) if interrupted.asked(e) else {"why_not": why, "exit": code}
        raise
    finally:
        if out:
            # The file already has its unchecked name while the writer computes its hash.
            report["changed"] = report["changed"] or os.path.exists(waiting_name(a.new))
            report |= {"seconds": clock.total(), "seconds_by_part": clock.parts, "peak_memory_bytes": peak_memory(), "peak_memory_by_part": clock.memory}
            write_report(out, report)
    return report["exit"]


def settle_the_ends(a, folder, by_text):
    """The bits of the output matrix and of the token table where the user says nothing. Where they are one matrix, they have the same."""
    settings = read_hf.read_settings(folder, a.context)[0]
    kind = hf_config.DECODERS[settings["model_type"]]
    asked = a.table
    a.output_bits = a.output_bits or (kind.output_bits if a.bits == 4 else 8)
    a.table_for_text = asked or a.output_bits
    a.table = a.table_for_text if by_text else asked or 8
    if a.table < a.output_bits and a.bits == 4 and settings.get("tie_word_embeddings", kind.tied):
        raise Unusable(f"--table {asked} needs --output-bits 4 for this model: its token table is also its output matrix.")
    if a.output_scales and a.table == a.output_bits == 8 and a.bits == 4:
        raise Unusable("--output-scales has nothing to say here: the output matrix and the token table have 8 bits, with one scale a row. Take it away, or add --output-bits 4.")


def convert(a, report, clock):
    """The work of the command; what it learns goes into the report at once. Returns the exit code."""
    for switch in a.form:
        if form := precision.requested([switch]):
            advice = "Leave the form out. A GPU then uses 16-bit activations, except where a model needs 32 bits." if form == precision.FORM else (
                f"For 32-bit sums, run model without the form first. Then run file NEW NEW2 --form {form} --gpu."
            )
            raise Unusable(f"model cannot change activation precision. {advice}")
    by_text = a.rounding == "text" and a.bits == 4
    if a.spread and not by_text:
        raise Unusable("--spread requires --bits 4 and --rounding text.")
    a.scales = a.scales or ("spread" if a.spread else "128" if by_text else "32")
    if a.rounding == "text" and a.bits == 8:
        raise Unusable("--rounding text requires --bits 4. For 8-bit output, omit it.")
    if a.text and a.rounding != "text":
        raise Unusable("--text requires --rounding text.")
    if a.loops and not by_text:
        raise Unusable("--loops requires --bits 4 and --rounding text.")
    if a.loops and a.loops != running():
        raise Unusable(f"This processor can not run --loops {a.loops}, or it can not be chosen on this system.")
    if a.table == 4 and a.bits != 4:
        raise Unusable("--table 4 requires --bits 4.")
    if a.scales != "32" and a.bits != 4:
        raise Unusable(f"--scales {a.scales} requires --bits 4.")
    if a.output_scales and a.bits != 4:
        raise Unusable("--output-scales requires --bits 4.")
    if a.output_bits == 4 and a.bits != 4:
        raise Unusable("--output-bits 4 requires --bits 4.")
    if rows := [f"{name} {word}" for name, word in (("--scales", a.scales), ("--output-scales", a.output_scales)) if word in ("row", "mixed") and a.rounding == "plain"]:
        raise Unusable(f"{rows[0]} requires --rounding text. With one scale a row, weights that are rounded one by one can cost a model its answers.")
    progress.step("finding the original model")
    source = find_model(a.model)
    print(f"model     {source.in_words()}", flush=True)
    a.checkpoint = None if source.revision else checkpoint_state(source.folder, source.read)
    settle_the_ends(a, source.folder, by_text)
    if a.text or a.template:
        progress.step("hashing the text and template files")
    a.origin = of_a_model(a, source)
    report["input"] = source.as_dict()
    clock.stop("settings")
    progress.step("building the new graph")
    plan = Plan(a, source.folder)
    print("\n".join(plan.words(a)), flush=True)
    clock.stop("graph")
    sentence, note = check_chat(plan, source.folder, read_template(a.template), a.type)
    print(f"template  {sentence}", flush=True)
    if note:
        print(f"look at   {note}", flush=True)
    if a.layers_from:
        clock.stop("template")
    with open_layers(a, report) as layers:
        if layers:
            clock.stop("layers")
        pieces = by_text and text_pieces(a, source, plan, report)
        if layers and by_text:
            layers.check_text(source.folder, plan, pieces)
        rounding = Rounding(a, pieces, layers)
        clock.stop("template")
        source.get_weights(lambda text: print(f"download  {text}", flush=True))
        report["input"] = source.as_dict()
        clock.stop("download")
        if not source.revision or layers and layers.folder:
            if source.revision:
                a.checkpoint = checkpoint_state(source.folder, source.read)
            digest = checkpoint_digest(source, a.threads)
            if not source.revision:
                a.origin["checkpoint_sha256"] = digest
            if layers and layers.folder:
                layers.check_checkpoint(digest)
            clock.stop("checkpoint digest")
        passed = write_and_test(a, plan, source.folder, rounding, report, clock)
        line = low_scores(report.get("test", {}).get("checks", []))
        if not passed and line and line.get("faults"):  # without them the check itself did not get to its end
            passed = second_round(a, line, source.folder, rounding, report, clock, plan)
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    if a.layers_from and a.no_test:
        report["layers_from"]["compared"] = False
        print(f"look at   The layers of --layers-from were copied and not compared with the original. Run {test_command(source.folder, report['output']['path'])}")
    if passed:
        if rounding.made:
            print(f"on a GPU    {test_command(source.folder, a.new, None, gpu=True)}; it also looks for short replies that break off")
        print("\n".join([*try_it(a.new), *(read_it(a.new, *kinds(source.languages)) if by_text else ())]))
    return 0 if passed else 1


def check_chat(plan, folder, template, kind):
    """Keep the tool settings only when the runtime writes the author's prompts."""
    progress.step("checking the chat template")
    sentence, tools, other = check_template(folder, plan.config, template, plan.chat, kind)
    if not tools:
        plan.sections, plan.notes = metadata.without_tools(plan.sections, plan.notes)
    elif other:
        plan.notes.append(metadata.OTHER_THOUGHTS.format(other))
    return sentence, plan.notes[-1] if not tools or other else None


def text_pieces(a, source, plan, report):
    progress.step("reading the text for rounding")
    talks, most = tokens_of(source.folder, plan.config, read_template(a.template), sample_talks(plan.chat, a.text)), MOST if a.text else None
    pieces, whole = in_pieces(talks, most), sum(map(len, talks))
    report["text"] = {"file": str(a.text) if a.text else None, "talks": len(talks), "tokens": whole, "tokens_read": len(pieces) * len(pieces[0])}
    if a.text and whole > (MOST + 1) * LONG:
        print(f"text      {a.text} holds {whole:,} tokens. At most {MOST * LONG:,} of them are read, in talks taken evenly from the whole file", flush=True)
    words = read_talks(a.text)
    if missing := lacking(source.languages, [words[n] for n in chosen(talks, most)]):
        print(f"look at   {warning(missing)}", flush=True)
    return pieces


class Rounding:
    """The rounded matrices of the model. With a text they are made once, also when the file is written twice."""

    def __init__(self, a, pieces, layers=None):
        self.layers = layers
        self.a, self.pieces, self.made = a, pieces, None
        self.timings = {}

    def plain(self, original, pool):
        """These matrices give their sizes and storage before any numbers are read."""
        return dict(rounded(original.weights, self.a.bits, pool, scales=self.a.scales, table=self.a.table, output=self.a.output_bits))

    def matrices(self, original, pool, reader=None):
        if self.made is not None:
            # A second writer has a new pool for the matrices rounded on demand.
            for m in self.made.values():
                if isinstance(m, Rounded):
                    m.pool = pool
            return self.made
        if not self.pieces:
            made = self.plain(original, pool)
            return self.layers.take(original, made) if self.layers else made
        taken = self.layers.take(original, self.plain(original, pool)) if self.layers else None
        if taken and taken["head"] is not None:
            self.made = taken
            return taken
        need_room(self.a, original, self.pieces, AT_ONCE, head_only=bool(taken))
        progress.step("the rounding by the inputs")
        try:
            made = rounded_by_inputs(original, self.pieces, pool, Path(self.a.new).parent, progress.part,
                                     self.a.scales, self.a.table, self.timings, self.a.threads, reader, self.a.output_bits, head_only=bool(taken))
            self.made = taken | made if taken else made
        except MemoryError:
            raise Unusable("There is too little memory for rounding by text. Try fewer threads or --rounding plain.") from None
        except RuntimeError as why:
            if "new thread" not in str(why):
                raise
            raise Unusable("The system does not allow so many threads. Take fewer with --threads.") from None
        except OSError as why:  # numpy names no reason when a disk is full: "4096 requested and 0 written"
            why = "the disk is full" if "requested and" in str(why) else why
            raise Unusable(f"Text rounding could not read the checkpoint or write temporary files in {Path(self.a.new).parent} ({why}). "
                           "Check the named file or folder, or retry with --rounding plain.") from None
        return self.made


def report_scales(matrices, report):
    raised, copied, seen = {}, {}, set()
    for name, m in matrices.items():
        key = getattr(m, "identity", id(m))
        if key in seen or m.bits > 8:
            continue
        seen.add(key)
        if hasattr(m, "floor_counts"):
            if count := sum(n for n, _ in m.floor_counts.values()):
                raised[name] = count
        elif count := below_minimum(m):
            copied[name] = count
    if copied:
        n = report["layers_from"]["rows_below_minimum"] = int(sum(copied.values()))
        print(f"look at   {n} rows in --layers-from have a scale below 2^-14, the smallest that a GPU keeps with full precision "
              f"({next(iter(copied))} is the first). A new rounding without --layers-from raises them.", flush=True)
    if raised:
        n = report["rows_raised"] = int(sum(raised.values()))
        print(f"look at   The scales of {n} rows with very small weights were raised to 2^-14, the smallest that a GPU keeps with full precision "
              f"({next(iter(raised))} is the first).", flush=True)


def write_and_test(a, plan, folder, rounding, report, clock):
    print("proof     the new graph runs with random numbers in place of the weights, against a plain decoder; with a large model this takes minutes", flush=True)
    plan.open_weights(folder, a)
    clock.stop("proof")
    report |= plan.describe(a)
    say_next("the weights are rounded and written")
    with ThreadPoolExecutor(a.threads) as pool:
        matrices = rounding.matrices(plan.original, pool, plan.reader) | plan.original.vectors
        report["rounded_by"] = "a text" if rounding.made else "the numbers alone"
        report["rounding"] = a.rounding
        report["scales"] = "row" if a.bits != 4 else int(a.scales) if str(a.scales).isdigit() else a.scales
        report["scale_bits"] = pack.scale_layout(matrices["head"])[1]
        report["table"] = a.table
        report["table_shared"] = matrices["embed"] is matrices["head"]
        if a.table == 4:
            print("table     " + ("one matrix for token lookup and output" if report["table_shared"] else "separate matrices for token lookup and output"), flush=True)
        if rounding.timings:
            report["text_rounding_seconds"] = rounding.timings
            print(f"text      {rounding.timings['reading_text']:g} s to read the text and round matrices beside it, {rounding.timings['rounding_matrices']:g} s for the last matrices", flush=True)
            print("text      The checks find gross faults. They do not tell whether the file lost a language: compare it with a plain file on texts in yours", flush=True)
        items = {"model_type": "tf_lite_prefill_decode", "model_rounding": a.rounding} | ({"model_spread": spread.KIND} if a.spread else {}) if rounding.made else None
        if plan.config.blocks:
            items = dict(items or {"model_type": "tf_lite_prefill_decode"}, nemotron_h="".join(plan.config.blocks), prefer_activation_type="fp32")
        size = codes_in_bytes(matrices.values())
        pack.need_room(waiting_name(a.new), size, 0 if a.no_test else size)
        progress.step("finding the scales of the weights")  # with plain rounding this is the long part
        for _ in progress.counted((m.scales(0, 0) for m in matrices.values()), len(matrices), "matrix"):
            pass  # the graph holds the scales, and it comes first in the file
        if "first_round" not in report:
            report_scales(matrices, report)
        clock.stop("scales")
        progress.step("writing the new file")
        output = report["output"] = pack.write_file(waiting_name(a.new), plan.graph, matrices, plan.sections, items=items, system=a.origin, runtime=plan.oldest_runtime)
        report |= {"changed": True, "why_not": None, "weights": {name: scheme(matrices[name]) for name in ROLES if name in matrices}}
        clock.stop("codes and file")
        with named_by_result(a.new, output):
            passed = output["passed"] = test(a, waiting_name(a.new), matrices, plan.chat, plan.original, report, clock, bool(rounding.made), plan.author)
            if a.checkpoint is not None:
                check_checkpoint(folder, a.checkpoint, output["path"])
    return passed


def second_round(a, line, folder, rounding, report, clock, checked):
    """The same model with another attention, because its scores are too low for the kernels of a GPU. The first file goes away."""
    names = other_attention(line)
    print(f"again     that form is not for this model, so the file is written once more with {' and '.join(names)}", flush=True)
    try:
        progress.step("building the new graph")
        plan = Plan(a, folder, names)
    except (Refused, Unusable) as e:
        print(f"FAILED    {e}")
        return False
    # Only attention changes. Keep the runtime's decision about tool prompts.
    plan.sections, plan.notes, plan.chat = checked.sections, checked.notes, checked.chat
    report["first_round"] = {"form": report["form"], "output": report["output"], "limits": line}
    os.remove(report["output"]["path"])
    report["changed"] = False
    return write_and_test(a, plan, folder, rounding, report, clock)


def codes_in_bytes(matrices):
    """The codes are nearly the whole file. A matrix that has two names is there once."""
    distinct = {getattr(m, "identity", id(m)): m for m in matrices}
    return sum(m.shape[0] * m.shape[1] * m.bits // 8 for m in distinct.values())


class Plan:
    """All that is decided before the weights are there: the graph, and what the file says about its model."""

    def __init__(self, a, folder, names=()):
        """`names`: forms that the model needs, beside those that were asked for."""
        settings, whole, config = read_hf.read_settings(folder, a.context)
        self.bits, self.scales, self.table = a.bits, a.scales, a.table
        self.kind = settings["model_type"]
        self.config = replace(config, prefill_input="tokens", decode_input="tokens")
        widths = {"gate": config.hidden, "o": config.heads * config.head_dim, "down": config.ffn}
        if config.blocks:
            widths = {"up": config.hidden}
            if "-" in config.blocks:
                widths["down"] = config.ffn
            if config.mamba_heads:
                widths["o"] = config.mamba_heads * config.mamba_width
            if "*" in config.blocks:
                widths["o"] = math.gcd(widths.get("o", 0), config.heads * config.head_dim)
        self.spread = a.spread
        tied = settings.get("tie_word_embeddings", hf_config.DECODERS[self.kind].tied)
        if a.spread:
            if why := spread.fits(config):
                raise Refused(f"--spread is not for this model: {why}.")
            self.config = spread.configuration(self.config, tied)
        if a.bits == 4 and not isinstance(a.scales, dict) and (a.rounding == "text" or a.scales != "32" or a.output_scales):
            a.scales = self.scales = blocks.by_matrix(a.scales, a.output_scales, config)
        if a.bits == 4:
            blocks.check_size(config, read_hf.shapes(config), hf_config.passes(settings), tied, a)
        if a.type in FAMILY and self.kind != FAMILY[a.type]:
            raise Refused(f"--type {a.type} is the name of another family: config.json calls this model {self.kind}. Leave --type out.")
        self.sections, notes, self.chat = metadata.describe(folder, self.config, read_template(a.template), a.type)
        self.notes = hf_config.notes(settings, whole) + notes
        c, self.lengths = self.config, [t for t in LENGTHS if t < self.config.cache]
        for name, columns in widths.items() if self.bits == 4 else ():
            check_width(columns, weights_per_scale(self.scales, name) or 32 * (a.rounding == "plain"))  # before the weights are fetched
        try:
            self.form, self.reasons = forms.choose(self.config, self.kind, a.bits, a.path, a.runtime, [*a.form, *names])
            if config.blocks and any("activations" in parts for parts in self.form.values()):
                raise Refused("Nemotron-H requires 32-bit activations. Omit the activation form.")
            if any(parts.get("rotation") == "computed" for parts in self.form.values()):
                raise Unusable("rotation.computed keeps the angles as an old file computes them, and here there is no old file")
            self.graph = write_graph(self.config, without_precision(self.form), self.lengths)
        except forms.LedgerError as e:
            raise Unusable(str(e)) from None
        except ValueError as e:
            raise Refused(f"This tool has no form for the model: {e}") from None
        self.oldest_runtime = forms.OLDEST_RUNTIME if a.path == "cpu" else contract.oldest_runtime(Model(Source(self.graph)))
        if a.runtime and forms.version(a.runtime) < forms.version(self.oldest_runtime):
            raise Unusable(
                f"On a GPU the new file would need LiteRT-LM {self.oldest_runtime} or later, not {a.runtime}: an older one does not take a "
                f"convolution over {self.config.conv_length} tokens as one operator."
            )

    def open_weights(self, folder, a):
        """Finds every weight in its file, and shows with random numbers in their places that the graph computes this decoder."""
        progress.step("reading the checkpoint")
        self.original, self.author, self.reader = read_hf.read_model(folder, self.config.cache), None, None
        if self.spread:
            self.author = self.original
            self.original, self.reader = spread.turned(self.author)
        if self.bits == 4:
            for name, w in self.original.weights.items():
                if name != "back" and name.rpartition(".")[2] not in KEPT + FINE and (name != "embed" or self.table == 4) and (name != "head" or a.output_bits == 4):
                    check_width(w.shape[1], weights_per_scale(self.scales, name))
        self.proved = prove_graph(self.graph, self.config, self.stand_ins())

    def words(self, a):
        """What the new file will be, as lines for a person."""
        c = self.config
        yield f"what      {self.kind}: {c.layers} layers, {c.hidden} wide, {c.vocab} tokens; {a.bits} bits, room for {c.cache} tokens of prompt and answer"
        if a.bits == 4:
            scale = {"row": "32-bit scale a row", "mixed": "32-bit scale a row (gate and up: one 16-bit scale for 32 weights)"}.get(str(a.scales), f"16-bit scale for {a.scales} weights")
            scale = blocks.in_words(a.scales, a.table, a.output_bits) if isinstance(a.scales, dict) else scale
            yield f"rounding  {a.rounding} with one {scale} and {'an' if a.table == 8 else 'a'} {a.table}-bit token table" + (", the output matrix with 8 bits" if a.output_bits == 8 else "")
        if a.type != metadata.TYPES[0]:
            yield f"type      the file calls its model {a.type}, so the runtime reads the calls of tools as it does for that family" + ("" if self.chat.calls else "; this chat template offers none")
        yield from form_in_words(self.form, self.reasons, a.why)
        yield from (f"look at   {text}" for text in self.notes)

    def stand_ins(self):
        """Random numbers in the shape of every weight: enough to show that the graph computes the decoder that config.json describes."""
        found = {**self.original.weights, **self.original.vectors}
        return Weights({name: w.shape for name, w in found.items()}, {"head": "embed"} if found["head"] is found["embed"] else None)

    def describe(self, a):
        return {
            "tool": {"name": "fast.py", "version": __version__},
            "taken": True,
            "bits": a.bits,
            "type": a.type,
            "config": self.config.as_dict(),
            "prompt_lengths": self.lengths,
            "form": self.form,
            "reasons": self.reasons,
            "look_at": self.notes,
            "meant_for": {"path": a.path or "any", "runtime": a.runtime or "any", "oldest_runtime": self.oldest_runtime},
            "graph_checks": {"largest_difference": {"new_graph": self.proved}},
            "not_known": "the speed: time the file on your GPU",
        }


class Clock:
    """Seconds by part of the work, and the most memory held up to the end of the part. A file that is read again counts as memory there."""

    def __init__(self):
        self.begin = self.last = time.monotonic()
        self.parts, self.memory = {}, {}

    def stop(self, part):
        now = time.monotonic()
        self.parts[part], self.memory[part], self.last = round(self.parts.get(part, 0) + now - self.last, 1), peak_memory(), now

    def total(self):
        return round(time.monotonic() - self.begin, 1)


def read_template(path):
    try:
        text = path and path.read_text(encoding="utf-8")
        if path and not text.strip():
            raise Unusable(f"{path} is empty, so it can not be a template")
        return text
    except OSError as e:
        raise Unusable(f"{path} can not be read: {e.strerror}") from None
    except UnicodeDecodeError:
        raise Unusable(f"{path} is no text, so it can not be a template") from None


def test(a, path, matrices, chat, original, report, clock, by_text, author=None):
    """True when every check passes; the first one that fails is the last one."""
    progress.step("reading the numbers again from the new file")
    same = report["same_weights"] = compare(path, matrices)
    clock.stop("read again")
    result = "every byte as computed" if same["same"] else same["after"].get("why", "NOT as computed")
    print(f"numbers   {same['before']['matrices']} matrices and rows, read again from the new file: {result}", flush=True)
    if a.no_test:
        print("answers   not tested")
    if a.no_test or not same["same"]:
        return same["same"]
    report["test"] = {"passed": False, "checks": []}
    say_next(NEXT["scores" if author else "numbers"])
    lines = itertools.chain(checks(path, chat, original, a.threads, by_text, author), [("opens", opens_alone(path, reason_not_to_ask(a)))])
    for name, line in ends_told(lines):
        stopped = not line.details.get("finished", True)
        word = ("ok" if line.details.get("shown", True) else "--") if line.passed else "STOPPED" if stopped else "FAILED"
        print(f"{name:9} {word:7} {line.sentence}", flush=True)
        clock.stop(name)
        report["test"]["checks"].append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": clock.parts[name]} | line.details)
        if not line.passed:
            return None if stopped else False  # a run that was stopped says nothing about the file
        if name == "agreement":
            say_what_is_usual(line.details)
        if name in NEXT and not (by_text and name == "agreement"):
            say_next(NEXT[name])
    report["test"]["passed"] = True
    return True


def opens_alone(path, no_gpu, asked=False):
    """Without an old file nobody can say whether the graph or this machine is the reason for a refusal: the line tells it and passes. Only a kernel that does
    not compile is the fault of the file."""
    line = check_opens(None, path, no_gpu=no_gpu, asked=asked)
    if line.passed is not None:
        return line
    if asked:
        stopped = not_finished(line.sentence, again=not isinstance(line.sentence, Limit))
        return stopped._replace(details=line.details | stopped.details)
    return line._replace(passed=True, details=line.details | {"shown": False})


def ends_told(lines):
    """The lines of the test. Where a process ended without one, a line that says why."""
    try:
        yield from lines
    except NotFinished as why:
        yield "test", not_finished(str(why), why.again)


def say_what_is_usual(found):
    """The floor is a choice, set well below what right files of small models reach."""
    if found.get("places"):
        print(f"{'':18}that is {found['same'] / found['places']:.0%}. Small models usually have about 70 % with --bits 4 and 90 % with --bits 8, which makes a larger file; below {found['floor']:.0%} the file fails")


def say_next(what):
    print(f"next      {what}; with a large model this takes minutes", flush=True)


def compare(path, matrices):
    before = weights_hash(matrices)
    try:
        new = read(path)
        each_once(new.model.table)
        with open(path, "rb") as file:
            use_ranges(new.matrices, Ranges(file))
            after = weights_hash(new.matrices)
    except (Refused, Unusable) as e:
        after = {"why": f"FAILED, this tool does not understand it: {e}"}
    return {"before": before, "after": after, "same": before == after}

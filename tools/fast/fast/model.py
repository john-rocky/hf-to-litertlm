"""The command `model`: an original model goes in, a finished file comes out.

The weights pass through memory a run of rows at a time, so with plain rounding the memory that is needed hardly grows with the model. With
--rounding text a whole layer of the original is in memory, and in the test the matrix that gives the scores as well, with the scores of a text for
each of the --threads. The tool checks the settings before fetching weights and removes the partial file if writing fails.
"""
import argparse
import itertools
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from . import __version__, blocks, contract, forms, hf_config, interrupted, long_outputs, metadata, pack, passes, precision, progress, prompt_lengths, read_hf, spread
from .arguments import add_forms, add_model_options, add_threads
from .check import NO_GPU, NO_SUMS
from .check_template import check_template
from .check_written import test
from .container import Source
from .decoder import write_graph
from .errors import Refused, Unusable
from .expert_weights import Bank
from .find_model import find_model
from .layers_from import open_layers, report_scales
from .languages import kinds
from .loops import add_loops, running
from .model_rounding import Rounding, text_pieces
from .names import gpu_result, test_command
from .new_file import check_names, named_by_result, need_runtime, open_new, waiting_name, write_report
from .old_graph import Model
from .plans import low_scores, other_attention
from .prove import LIMIT as COPY_LIMIT, Weights
from .quantize import FINE, KEPT, check_width, weights_per_scale
from .next_steps import read_it, say_next, try_it
from .prompt_lengths import LENGTHS
from .origin import check_checkpoint, checkpoint_digest, checkpoint_state, of_a_model
from .report import ROLES, Clock, experts_in_words, form_in_words, hashing, peak_memory, scheme
from .rewrite import prove_graph, without_precision
from .template_render import read_template

FAMILY = {"qwen3": "qwen3", "qwen2p5": "qwen2"}  # {type of the runtime: model_type in config.json}; a MiniCPM5 says llama there


def add_model_command(parsers):
    p = parsers.add_parser("model", help="write a file from the original model", description=__doc__.splitlines()[0])
    add_model_options(p)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="read and round by text on this device. For cuda add --with torch to uv run. Repeat to resume from NEW.litertlm.layers")
    p.add_argument("--room", type=float, metavar="GB", help="limit device memory for text rounding in decimal GB. Read fewer pieces at once to fit")
    p.add_argument("--torch-cpu", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--kv-cache", choices=("int8",), help="store the conversation's keys and values in 8 bits for long chats or little memory. "
                   "Reads sample text even with plain rounding. Answers can change. Needs LiteRT-LM 0.21.0 or later")
    p.add_argument("--layers-from", type=Path, metavar="OLD.litertlm",
                   help="reuse layers from a file built by model with the same checkpoint, rounding and calibration tokens. For a folder the checkpoint digest must match")
    p.add_argument("--json", type=Path, metavar="REPORT", help="write a report for programs into this new file")
    p.add_argument("--no-test", action="store_true", help="do not run the released runtime on the new file")
    p.add_argument("--no-gpu", action="store_true", help=NO_GPU)
    p.add_argument("--no-sums", action="store_true", help=NO_SUMS)
    add_forms(p)
    prompt_lengths.add_to(p)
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
        if isinstance(e, Unusable):
            report["form_refused"] = "settings" in clock.parts and "graph" not in clock.parts
        raise
    finally:
        if out:
            # The file already has its unchecked name while the writer computes its hash.
            report["changed"] = report["changed"] or os.path.exists(waiting_name(a.new))
            report |= {"seconds": clock.total(), "seconds_by_part": clock.parts, "peak_memory_bytes": peak_memory(), "peak_memory_by_part": clock.memory}
            write_report(out, report)
    return report["exit"]


def settle_the_ends(a, settings, by_text):
    """The bits of the output matrix and of the token table where the user says nothing. Where they are one matrix, they have the same. A table of its
    own with one scale a row loses much in 4 bits unless --spread has flattened its rows, and 8 bits cost no time: a token reads one row."""
    kind = hf_config.DECODERS[settings["model_type"]]
    asked, tied = a.table, settings.get("tie_word_embeddings", kind.tied)
    a.output_bits = a.output_bits or (kind.output_bits if a.bits == 4 else 8)
    # The text cannot round the token table. With one scale a row in 4 bits it can lose more than any other matrix, and only one of its rows is read a token.
    rough = a.output_scales == "row" and not a.spread and not tied
    a.table_for_text = asked or (8 if rough else a.output_bits)
    a.table = a.table_for_text if by_text else asked or 8
    if a.table < a.output_bits and a.bits == 4 and tied:
        raise Unusable(f"--table {asked} needs --output-bits 4 for this model: its token table is also its output matrix.")
    if a.output_scales and a.table == a.output_bits == 8 and a.bits == 4:
        raise Unusable("--output-scales has nothing to say here: the output matrix and the token table have 8 bits, with one scale a row. Take it away, or add --output-bits 4.")


def convert(a, report, clock, source=None):
    """The work of the command; what it learns goes into the report at once. Returns the exit code."""
    value = getattr(a, "scales", None)
    word, a.scale_overrides = blocks.scale_options(value) if value is not None else (None, {})
    a.scale_value = value if a.scale_overrides else None
    if a.scale_overrides:
        if a.bits != 4:
            raise Unusable("--scales exceptions require --bits 4.")
        for role, size in a.scale_overrides.items():
            if not size and a.rounding == "plain":
                raise Unusable(f"The --scales exception {role}:row requires --rounding text.")
    if getattr(a, "kv_cache", None) and a.layers_from:
        raise Refused("Omit --layers-from so --kv-cache int8 can balance the layers before rounding.")
    if getattr(a, "layers_from", None) and passes.is_looped(a.layers_from):
        raise Refused("--layers-from cannot take layers from a dory2 file.")
    if getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False):
        if a.rounding != "text" or a.bits != 4:
            raise Unusable("A device requires --bits 4 --rounding text.")
        if a.torch_cpu and a.device != "cpu":
            raise Unusable("--torch-cpu requires --device cpu.")
        if a.room is not None and not (math.isfinite(a.room) and a.room > 0):
            raise Unusable("--room needs a positive number of GB.")
        try:
            from .device import check
        except ImportError as why:
            raise Unusable(f"Run uv run --with torch fast.py model MODEL NEW.litertlm --bits 4 --rounding text --device {a.device} ({why}).") from None
        check(a)
    elif getattr(a, "room", None) is not None:
        raise Unusable("--room limits device memory. Give --device cuda.")
    for switch in a.form:
        if form := precision.requested([switch]):
            if form == precision.FORM:
                advice = "Leave the form out. A GPU then uses 16-bit activations, except where a model needs 32 bits. "
                advice += f"With room for more than {precision.LONG:,} tokens, it adds up in 32 bits."
            else:
                advice = f"For 32-bit sums, run model without the form first. Then run file NEW NEW2 --form {form} --gpu. "
                advice += f"With room for more than {precision.LONG:,} tokens, model asks for them itself."
            raise Unusable(f"model cannot change activation precision. {advice}")
    mixture = None
    if a.rounding == "text" or a.spread:
        folder = Path(a.model)
        if not folder.is_dir():
            from .nemotron import EXPERT_MODELS

            if a.spread and str(a.model).partition("@")[0] in EXPERT_MODELS:
                raise Refused("For models with experts, run without --spread.")
            progress.step("finding the original model")
            source = source or find_model(a.model)
            folder = source.folder
        mixture = read_hf.read_settings(folder, a.context, getattr(a, "passes", None))[2].mixture
        if mixture and a.spread:
            raise Refused("For models with experts, run without --spread.")
    by_text = a.rounding == "text" and a.bits == 4
    if a.spread and not by_text:
        raise Unusable("--spread requires --bits 4 and --rounding text.")
    a.scales = a.scales or ("spread" if a.spread else "fit" if by_text and mixture else "128" if by_text else "32")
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
    progress.step("finding the original model")
    source = source or find_model(a.model)
    settings = read_hf.read_settings(source.folder, a.context, a.passes)
    if getattr(a, "kv_cache", None):
        from .kv_balance import eligible
        eligible(a, settings[0], settings[2])
    if settings[2].parts:
        passes.options(a)
    if a.rounding == "plain":
        if word in ("row", "mixed"):
            if a.scale_overrides:
                raise Unusable(f"--scales {word} requires --rounding text.")
            raise Unusable(f"--scales {a.scales} requires --rounding text. With one scale a row, weights that are rounded one by one can cost a model its answers.")
        if a.output_scales == "row":
            raise Unusable("--output-scales row requires --rounding text. With one scale a row, weights that are rounded one by one can cost a model its answers.")
    print(f"model     {source.in_words()}", flush=True)
    a.checkpoint = None if source.revision else checkpoint_state(source.folder, source.read)
    settle_the_ends(a, settings[0], by_text)
    if a.long_outputs and a.bits != 4:
        raise Unusable("--long-outputs requires --bits 4.")
    a.long_outputs = a.long_outputs or (8 if a.bits == 4 and settings[2].mamba_heads else None)
    if a.text or a.template:
        progress.step("hashing the text and template files")
    a.origin = of_a_model(a, source)
    report["input"] = source.as_dict()
    clock.stop("settings")
    progress.step("building the new graph")
    plan = Plan(a, source.folder, settings=settings)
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
        pieces = (by_text or getattr(a, "kv_cache", None)) and text_pieces(a, source, plan, report)
        if layers and by_text:
            layers.check_text(source.folder, plan, pieces)
        starts = a.long_outputs == 8 and long_outputs.starts(source.folder, plan, read_template(a.template), needed=by_text)
        rounding = Rounding(a, pieces, layers, starts)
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
    if rounding.saved and passed is not False:  # they stay only when a check failed, for the look at the reason
        rounding.saved.remove()
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    if a.layers_from and a.no_test:
        report["layers_from"]["compared"] = False
        print(f"look at   The layers of --layers-from were copied and not compared with the original. Run {test_command(source.folder, report['output']['path'])}")
    if report["form"]["decode"].get("products") == "fp16" and passed is not False:
        if a.no_gpu or a.no_test or passed is None:
            return gpu_result(report, source.folder, passed)
    if passed:
        if rounding.made:
            print(f"on a GPU    {test_command(source.folder, a.new, None, gpu=True)}. It also looks for short replies that break off")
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


def write_and_test(a, plan, folder, rounding, report, clock):
    if not getattr(a, "kv_cache", None):
        print("proof     the new graph runs with random numbers in place of the weights, against a plain decoder; "
              "with a large model this takes minutes", flush=True)
    plan.open_weights(folder, a)
    clock.stop("proof")
    report |= plan.describe(a)
    if plan.config.mixture:
        print(f"weights   {report['parameters']:,} parameters", flush=True)
    rounding.find_long(plan.author or plan.original, report, clock)
    say_next("the weights are rounded and written")
    with ThreadPoolExecutor(a.threads) as pool:
        matrices = rounding.matrices(plan.original, pool, plan.reader) | plan.original.vectors
        if rounding.balance:
            progress.step("checking the graph with the measured cache scales")
            matrices = rounding.balance.apply(matrices)
            plan.config = rounding.balance.configuration(plan.config)
            plan.graph = write_graph(plan.config, "published" if plan.config.parts else without_precision(plan.form), plan.lengths)
            plan.proved = prove_graph(plan.graph, plan.config, plan.stand_ins())
            report.update(plan.describe(a), kv_cache={"type": "int8", "scales": plan.config.kv_scales})
            clock.stop("cache and proof")
        report["rounded_by"] = "a text" if rounding.made else "the numbers alone"
        report["rounding"] = a.rounding
        report["scales"] = a.scale_value or ("row" if a.bits != 4 else int(a.scales) if str(a.scales).isdigit() else a.scales)
        report["scale_bits"] = pack.scale_layout(matrices["head"])[1]
        report["table"] = a.table
        report["table_shared"] = matrices["embed"] is matrices["head"]
        if a.table == 4:
            print("table     " + ("one matrix for token lookup and output" if report["table_shared"] else "separate matrices for token lookup and output"), flush=True)
        if rounding.counts:
            counts = sorted(rounding.counts)
            fewest, middle, empty = counts[0], counts[len(counts) // 2], counts.count(0)
            report["experts"].update(fewest_tokens=fewest, middle_tokens=middle, unchosen=empty)
            print(f"experts   tokens per expert, fewest {fewest:,}, middle {middle:,}, {empty:,} experts chosen by no token", flush=True)
            if rounding.saved:
                print(f"experts   {rounding.timings['rounding_experts']:g} s to round them", flush=True)
            else:
                print(f"experts   {rounding.timings['reading_experts']:g} s for the experts to answer, "
                      f"{rounding.timings['rounding_experts']:g} s to round them", flush=True)
        if rounding.timings:
            report["text_rounding_seconds"] = rounding.timings
            if rounding.saved:
                report["device"] = a.device
                print(f"text      {rounding.timings['reading_text']:g} s for the decoder and sums, "
                      f"{rounding.timings['rounding_matrices']:g} s to factor and round the projections", flush=True)
            else:
                print(f"text      {rounding.timings['reading_text']:g} s to read the text and round matrices beside it, "
                      f"{rounding.timings['rounding_matrices']:g} s for the last matrices", flush=True)
            print("text      The checks find gross faults. They do not tell whether the file lost a language: compare it with a plain file on texts in yours", flush=True)
        items = {"model_type": "tf_lite_prefill_decode", "model_rounding": a.rounding} | ({"model_spread": spread.KIND} if a.spread else {}) if rounding.made else None
        if plan.config.activation_note:
            items = items or {"model_type": "tf_lite_prefill_decode"}
            if plan.config.blocks:
                items["nemotron_h"] = "".join(plan.config.blocks)
            items["prefer_activation_type"] = plan.config.activation_note
            if plan.config.parts:
                items["model_passes"] = str(plan.config.passes)
        if plan.form["decode"].get("products") == "fp16":
            items.update(products="fp16", backend_constraint="gpu")
        progress.step("finding the scales of the weights")  # with plain rounding this is the long part
        for _ in progress.counted((m.scales(0, 0) for m in matrices.values()), len(matrices), "matrix"):
            pass  # the graph holds the scales, and it comes first in the file
        if "first_round" not in report:
            report_scales(matrices, report)
        clock.stop("scales")
        progress.step("writing the new file")
        written = hashing(matrices)
        output = report["output"] = pack.write_file(waiting_name(a.new), plan.graph, written, plan.sections, items=items, system=a.origin,
                                                   runtime=plan.oldest_runtime, check_space=True, test_space=not a.no_test)
        names = ROLES
        if rounding.experts:
            rounding.experts.clear()
        if plan.config.mixture:
            first = plan.config.expert_layers[0] if plan.kind == "minicpm5_moe" else 0
            names += (f"{first}.expert_router", f"{first}.shared_gate")
        report |= {"changed": True, "why_not": None, "weights": {name: scheme(matrices[name]) for name in names if name in matrices}}
        clock.stop("codes and file")
        with named_by_result(a.new, output):
            passed = output["passed"] = test(a, waiting_name(a.new), written, plan.chat, plan.original, report, clock, bool(rounding.made), plan.author,
                                             graph=plan.graph)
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


class ExpertProofWeights(Weights):
    def quiet(self, config):
        found = super().quiet(config)
        # A shared branch and several chosen experts all add to the same residual.
        for layer in config.expert_layers:
            name = f"{layer}.down"
            found.low[name] = found.low.get(name, 1.) * 0.5
        return found


class Plan:
    """All that is decided before the weights are there: the graph, and what the file says about its model."""

    def __init__(self, a, folder, names=(), settings=None):
        """`names`: forms that the model needs, beside those that were asked for."""
        settings, whole, config = settings or read_hf.read_settings(folder, a.context, a.passes)
        self.bits, self.scales, self.table = a.bits, a.scales, a.table
        self.kind = settings["model_type"]
        self.config = replace(config, prefill_input="tokens", decode_input="tokens")
        widths = {"gate": config.hidden, "o": config.heads * config.head_dim, "down": config.ffn}
        if config.parts:
            from .condition import matrix_sizes
            widths = {name: columns for name, (_, columns) in matrix_sizes(config).items()}
        if config.blocks:
            widths = {"up": config.hidden}
            if "-" in config.blocks:
                widths["down"] = config.ffn
            if config.mixture:
                widths["down"] = math.gcd(widths.get("down", 0), config.shared_width)
            if config.mamba_heads:
                widths["o"] = config.mamba_heads * config.mamba_width
            if "*" in config.blocks:
                widths["o"] = math.gcd(widths.get("o", 0), config.heads * config.head_dim)
        self.oldest_runtime = forms.EXPERT_RUNTIME if config.mixture else forms.OLDEST_RUNTIME
        if a.scale_overrides and not isinstance(a.scales, dict):
            word = a.scales.partition(",")[0]
            a.scales = self.scales = blocks.by_matrix(word, a.output_scales, config, plain=a.rounding == "plain", overrides=a.scale_overrides)
        if config.mixture:
            if a.bits == 4 and (a.rounding == "text" or a.scales == "fit" or config.blocks or self.kind == "minicpm5_moe") and not isinstance(a.scales, dict):
                a.scales = self.scales = blocks.by_matrix(a.scales, a.output_scales, config, plain=a.rounding == "plain")
            block = blocks.expert_block(config, a.bits, a.scales, a.rounding == "text", by_role=bool(a.scale_overrides))
            self.config = replace(self.config, mixture=replace(config.mixture, bits=a.bits, block=block))
        self.spread = a.spread
        tied = settings.get("tie_word_embeddings", hf_config.DECODERS[self.kind].tied)
        if a.spread:
            if why := spread.fits(config):
                raise Refused(f"--spread is not for this model: {why}.")
            self.config = spread.configuration(self.config, tied)
        if a.bits == 4 and not isinstance(a.scales, dict) and (a.rounding == "text" or a.scales != "32" or a.output_scales):
            a.scales = self.scales = blocks.by_matrix(a.scales, a.output_scales, config)
        if a.bits == 4 and not config.parts:
            blocks.check_size(config, read_hf.shapes(config), hf_config.passes(settings), tied, a)
        if a.type in FAMILY and self.kind != FAMILY[a.type]:
            raise Refused(f"--type {a.type} is the name of another family: config.json calls this model {self.kind}. Leave --type out.")
        self.sections, notes, self.chat = metadata.describe(folder, self.config, read_template(a.template), a.type)
        self.notes = hf_config.notes(settings, whole) + notes
        requested = getattr(a, "prompt_lengths", None)
        self.lengths = requested or [t for t in LENGTHS if t < self.config.cache and prompt_lengths.fits(t, self.config)] or [min(LENGTHS)]
        prompt_lengths.check(self.lengths, self.config)
        for name, columns in widths.items() if self.bits == 4 else ():
            check_width(columns, weights_per_scale(self.scales, name) or 32 * (a.rounding == "plain"))  # before the weights are fetched
        cache_int8 = getattr(a, "kv_cache", None)
        if cache_int8:
            from .kv_balance import attention_layers

            layers = set(attention_layers(self.config))
            self.config = replace(self.config, kv_scales=tuple((.03125, .0625) if i in layers else () for i in range(config.layers)))
            self.oldest_runtime = "0.21.0"
        try:
            if config.parts:
                passes.plan(self, a, names, settings)
                if requested:
                    self.reasons = prompt_lengths.explain(self.reasons, self.lengths)
                if cache_int8:
                    self.prove_cache(tied)
                return
            if config.mixture and a.runtime and forms.version(forms.wanted(a.runtime)) < forms.version(self.oldest_runtime):
                raise Unusable(f"Give LiteRT-LM {self.oldest_runtime} or later with --runtime for a model with experts.")
            self.form, self.reasons = forms.choose(self.config, self.kind, a.bits, a.path, a.runtime, [*a.form, *names], exact_lengths=bool(requested))
            if requested:
                self.reasons = prompt_lengths.explain(self.reasons, self.lengths)
            if self.kind == "minicpm5_moe" and any("activations" in parts for parts in self.form.values()):
                raise Refused("Omit the activation form to keep the MiniCPM5 router in 32 bits.")
            if config.blocks and any("activations" in parts for parts in self.form.values()):
                raise Refused("Nemotron-H requires 32-bit activations. Omit the activation form.")
            if self.form["decode"].get("experts") == "with_dense":
                self.config = forms.pack_dense(self.config)
            if any(parts.get("rotation") == "computed" for parts in self.form.values()):
                raise Unusable("rotation.computed keeps the angles as an old file computes them, and here there is no old file")
            if not self.config.activation_note and (form := precision.for_room(self.config.cache, a.path, a.runtime)):
                self.config = replace(self.config, activation_note=precision.NOTES[form])
                self.oldest_runtime = max(self.oldest_runtime, precision.oldest_runtime(form), key=forms.version)
                self.notes.append(f"The file has room for {self.config.cache:,} tokens, so it asks a GPU for sums in 32 bits. In 16 bits, a model can lose what stands far back.")
            if cache_int8 and self.form["decode"].get("cache") == "written":
                raise Refused("--kv-cache int8 needs cache.operator. Omit the cache.written form.")
            self.graph = write_graph(self.config, without_precision(self.form), self.lengths)
            if cache_int8:
                self.prove_cache(tied)
        except forms.LedgerError as e:
            raise Unusable(str(e)) from None
        except ValueError as e:
            advice = " Omit --form or choose another form." if a.form else ""
            raise Refused(f"This tool has no form for the model. {e}.{advice}") from None
        needed = forms.OLDEST_RUNTIME if a.path == "cpu" else contract.oldest_runtime(Model(Source(self.graph)))
        self.oldest_runtime = max(self.oldest_runtime, needed, metadata.runtime_for(self.sections, a.runtime), key=forms.version)
        if a.runtime and forms.version(a.runtime) < forms.version(self.oldest_runtime):
            raise Unusable(
                f"On a GPU the new file would need LiteRT-LM {self.oldest_runtime} or later, not {a.runtime}: an older one does not take a "
                f"convolution over {self.config.conv_length} tokens as one operator."
            )

    def prove_cache(self, tied):
        """Prove the cache with substitute scales and weights before fetching the checkpoint."""
        progress.step("checking the graph with stand-in cache scales")
        c = self.config
        if c.parts:
            from .graph import WEIGHT

            decode = Model(Source(self.graph)).signature("decode")
            shapes = {t.name.removeprefix(WEIGHT): t.shape for t in decode.graph.tensors if t.name.startswith(WEIGHT)}
            for name, shape in shapes.items():
                if name.endswith(".fade"):
                    shapes[name] = (1, c.linear_heads)
                elif len(shape) != 2:
                    shapes[name] = (1, math.prod(shape))
        else:
            shapes = {name: (1, math.prod(shape)) if len(shape) == 1 or name.endswith(".filter") else shape
                      for name, shape in read_hf.shapes(c).items() if len(shape) < 3}
        stand_in = ExpertProofWeights if c.mixture else Weights
        self.proved = prove_graph(self.graph, c, stand_in(shapes, {"head": "embed"} if tied else None))
        self.config = replace(c, kv_scales=())

    def open_weights(self, folder, a):
        """Finds every weight in its file, and shows with random numbers in their places that the graph computes this decoder."""
        if getattr(a, "prompt_lengths", None):
            prompt_lengths.signatures(Model(Source(self.graph)), a.prompt_lengths)
        progress.step("reading the checkpoint")
        self.original, self.author, self.reader = read_hf.read_model(folder, self.config.cache, a.passes), None, None
        if getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False):
            from .device import with_vectors
            self.original = with_vectors(self.original)
        if self.config.mixture:
            self.original = replace(self.original, config=replace(self.original.config, mixture=self.config.mixture))
        if self.spread:
            self.author = self.original
            self.original, self.reader = spread.turned(self.author)
        if self.bits == 4:
            for name, w in self.original.weights.items():
                if isinstance(w, Bank):
                    continue
                if name != "back" and name.rpartition(".")[2] not in KEPT + FINE and (name != "embed" or self.table == 4) and (name != "head" or a.output_bits == 4):
                    check_width(w.shape[1], weights_per_scale(self.scales, name))
        if not getattr(a, "kv_cache", None):
            self.proved = prove_graph(self.graph, self.config, self.stand_ins())

    def words(self, a):
        """What the new file will be, as lines for a person."""
        c = self.config
        layers = f"{len(c.parts)} layers ({c.layers} visits)" if c.parts else f"{c.layers} layers"
        yield f"what      {self.kind}: {layers}, {c.hidden} wide, {c.vocab} tokens; {a.bits} bits, room for {c.cache} tokens of prompt and answer"
        if getattr(a, "kv_cache", None):
            yield "cache     8-bit keys and values, balanced on sample text"
        if a.bits == 4:
            scale = {"row": "32-bit scale a row", "mixed": "32-bit scale a row (gate and up: one 16-bit scale for 32 weights)"}
            scale = scale.get(str(a.scales), f"16-bit scale for {a.scales} weights")
            if isinstance(a.scales, dict):
                roles = {name.rpartition(".")[2] for name in read_hf.shapes(c)} if a.scale_overrides else a.scales
                scale = blocks.in_words({r: a.scales[r] for r in a.scales if r in roles}, a.table, a.output_bits, a.scale_overrides)
            table = f"{'an' if a.table == 8 else 'a'} {a.table}-bit token table"
            end = ", the output matrix with 8 bits" if a.output_bits == 8 else ""

            if c.mixture:
                unit = f"for {c.mixture.block} weights" if c.mixture.block else "a row"
                end += f", experts with one 16-bit scale {unit}"
            yield f"rounding  {a.rounding} with one {scale} and {table}{end}"
        if c.mixture:
            yield "experts   " + experts_in_words(self.expert_details())
        if getattr(a, "prompt_lengths", None):
            yield f"prompts   graphs of {', '.join(map(str, self.lengths))} tokens"
        if a.type != metadata.TYPES[0]:
            yield (f"type      the file calls its model {a.type}, so the runtime reads the calls of tools as it does for that family"
                   + ("" if self.chat.calls else "; this chat template offers none"))
        yield from form_in_words(self.form, self.reasons, a.why)
        if self.form["decode"].get("products") == "fp16":
            yield "products  This file runs on a GPU only. The CPU checks a copy with 32-bit products."
        yield from (f"look at   {text}" for text in self.notes)

    def stand_ins(self):
        """Random numbers in the shape of every weight: enough to show that the graph computes the decoder that config.json describes."""
        found = {**self.original.weights, **self.original.vectors}
        stand_in = ExpertProofWeights if self.config.mixture else Weights
        return stand_in({name: w.shape for name, w in found.items() if not isinstance(w, Bank)}, {"head": "embed"} if found["head"] is found["embed"] else None)

    def expert_details(self):
        m = self.config.mixture
        details = {"experts": m.experts, "chosen": m.chosen, "bits": m.bits, "block": m.block, "scale_bits": 16}
        if self.config.blocks:
            details["shared_width"] = self.config.shared_width
        if m.inside:
            details["inside"] = m.inside
        return details

    def describe(self, a):
        r = {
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
        if self.form["decode"].get("products") == "fp16":
            from .half_products import LIMIT

            r["graph_checks"].update(limit=LIMIT, copy_limit=COPY_LIMIT)
            r["meant_for"]["path"] = a.path or "gpu"
        if self.config.mixture:
            if self.config.mixture.inside:
                r["config"]["mixture"]["inside"] = self.config.mixture.inside
            distinct = {id(w): w for w in itertools.chain(self.original.weights.values(), self.original.vectors.values())}
            r.update(experts=self.expert_details(), parameters=sum(w.shape[0] * w.shape[1] for w in distinct.values()))
        return r



"""Build a decoder from a checkpoint. Plan CPU memory from shapes before building its graph."""
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from . import (attention_scores, best_form, blocks, contract, cpu_budget, device_choice, forms, half_products, hf_config, interrupted, long_outputs, metadata, open_length, pack, passes, pictures, precision, progress, tiles,
               prompt_lengths, read_hf, spread)
from .given import Open, context_for, largest_room, opened, place_holder
from .model_command import add_model_command, check_precision
from .check_advice import retry_options
from .check_stopped import NotFinished
from .check_template import check_template, sample_options
from .check_written import test
from .container import Source, Container
from .decoder import write_graph
from .coverage import finish
from .errors import Refused, Unusable
from .expert_weights import Bank
from . import expert_bias
from .find_model import find_model
from .layers_from import open_layers, report_scales
from .languages import kinds
from .loops import running
from .model_report import PlanReport, coarse_experts, stored_scales
from .model_rounding import Rounding, settle_the_ends, shared_table, text_pieces
from .names import gpu_result, test_command
from .new_file import check_names, named_by_result, need_runtime, report_path, save_report, waiting_name
from .media import Media
from .old_graph import Model
from .plans import low_scores
from .prove import Weights
from .quantize import FINE, KEPT, check_width, weights_per_scale, GatedRouter
from .next_steps import beside_eight, read_it, say_next, try_it
from .prompt_lengths import LENGTHS, of_a_new_file
from .origin import check_checkpoint, checkpoint_digest, checkpoint_state, of_a_model
from .report import ROLES, Clock, experts_in_words, hashing, peak_memory, process_peaks, scheme
from .prove_new import ExpertWeights
from .rewrite import prove_graph, without_precision
from .second_round import second_round
from .template_render import read_example, read_template


FAMILY = {"qwen3": "qwen3", "qwen2p5": "qwen2"}  # {type of the runtime: model_type in config.json}; a MiniCPM5 says llama there


def run(a):
    """The report for programs is written whatever the end is."""
    with ExitStack() as stack:
        return _run(a, stack)


def _run(a, stack):
    select = best_form.wanted(a)
    if select:
        a.selection = None
    resume = select and Path(str(a.new) + ".work", "steps.json").is_file()
    if not resume:
        check_names(a.new, a.json, allow_failed=select)
    if not a.no_test:
        need_runtime()
    out = a.json if resume else report_path(a.json, a.new) if a.json else None
    report, clock = {"changed": False}, Clock()
    a.report = report  # for the second file, which `model` writes after this one
    if getattr(a, "no_command", False) is not True:
        report["command"] = sys.argv
    try:
        report["exit"] = best_form.convert(a, report, stack, clock, resume) if select else convert(a, report, clock)
    except BrokenPipeError:
        report.update(why_not="The output pipe closed.", exit=1)
        raise
    except BaseException as e:
        why, code = (str(e), 3 if isinstance(e, Refused) else 2) if isinstance(e, (Refused, Unusable)) else ("The tool has a fault of its own.", 4)
        report |= interrupted.fields(a) if interrupted.asked(e) else {"why_not": why, "exit": code}
        if isinstance(e, Unusable):
            report["form_refused"] = not isinstance(e, NotFinished) and "settings" in clock.parts and "graph" not in clock.parts
        raise
    finally:
        work = getattr(a, "selection", None) if select else None
        installed = (report.get("output") or {}).get("path", a.new)
        if work and out and sys.exception() and not os.path.lexists(out) and not os.path.lexists(installed):
            try:
                work.publish(out.absolute(), report=report)
            except (OSError, Unusable) as why:
                print(f"The report at {out} could not be saved ({why}).", file=sys.stderr)
        elif out and not work and not resume and not (select and sys.exception()):
            # The file already has its unchecked name while the writer computes its hash.
            report["changed"] = report["changed"] or os.path.exists(waiting_name(a.new))
            report |= {"seconds": clock.total(), "seconds_by_part": clock.parts, "peak_memory_bytes": peak_memory(), "peak_memory_by_part": clock.memory,
                       "process_peaks_bytes": process_peaks()}
            save_report(out, report)
    return report["exit"]


def convert(a, report, clock, source=None):
    token = tiles.current.set(tiles.Tiles())
    try:
        return _convert(a, report, clock, source)
    finally:
        tiles.current.reset(token)


def default_plain(folder, config):
    from .chat_template import read

    return config.ungated and read(folder, optional=True) is None


def _convert(a, report, clock, source=None):
    """The work of the command; what it learns goes into the report at once. Returns the exit code."""
    a.retry_options = retry_options(a)
    pictures.choose(a)
    value = getattr(a, "scales", None)
    word, a.scale_overrides = blocks.scale_options(value) if value is not None else (None, {})
    a.scale_value = value if a.scale_overrides else None
    if a.scale_overrides:
        if a.bits != 4:
            raise Unusable("--scales exceptions require --bits 4.")
        for role, size in a.scale_overrides.items():
            if not size and a.rounding == "plain":
                raise Unusable(f"The --scales exception {role}:row requires --rounding text.")
    if getattr(a, "kv_cache", None) and (getattr(a, "pictures", False) or getattr(a, "media", None)):
        raise Refused("--kv-cache int8 needs a text-only file. Omit --pictures and --media or use the default cache.")
    if getattr(a, "kv_cache", None) and a.layers_from:
        raise Refused("Omit --layers-from so --kv-cache int8 can balance the layers before rounding.")
    if getattr(a, "layers_from", None) and passes.is_looped(a.layers_from):
        raise Refused("--layers-from cannot take layers from a dory2 file.")
    device_choice.settle(a)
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
        raise Unusable("--room limits the memory of a GPU. Give --device cuda or --device mps.")
    check_precision(a.form)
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
        text_settings, _, config = read_hf.read_settings(folder, a.context, getattr(a, "passes", None))
        mixture = config.mixture
        if mixture and a.spread:
            raise Refused("For models with experts, run without --spread.")
    by_text = a.rounding == "text"
    four_by_text = by_text and a.bits == 4
    if a.spread and not four_by_text:
        raise Unusable("--spread requires --bits 4 and --rounding text.")
    a.scales = a.scales or ("spread" if a.spread else "fit" if four_by_text and mixture else "128" if four_by_text else "32")
    if by_text and a.bits == 8 and text_settings["model_type"] not in ("lfm2_moe", "qwen3_next"):
        raise Unusable("--rounding text requires --bits 4. For 8-bit output, omit it.")
    if a.text and a.rounding != "text":
        raise Unusable("--text requires --rounding text.")
    if a.loops and not four_by_text:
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
    if why := device_choice.unfit(settings[2], a):
        device_choice.processor(a, why)
    hf_config.check_options(settings[2], a)
    if getattr(settings[2], "dash", False):
        # The draft reader cannot carry the index caches or the page guard.
        a.no_draft_file = True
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
    if second := source.left_out():
        print(f"look at   {second}", flush=True)
    a.checkpoint = None if source.revision else checkpoint_state(source.folder, source.read)
    if getattr(a, "default_cells", False):
        a.picture_cells = pictures.usual_cells(a, settings)
    settle_the_ends(a, settings[0], by_text)
    # Choose the default before recording the command and sizing the expert tables.
    config = settings[2]
    if a.bits == 4 and not by_text and word is None and not config.parts and not getattr(config, "hybrid", None):
        tied = settings[0].get("tie_word_embeddings", hf_config.DECODERS[settings[0]["model_type"]].tied)
        blocks.check_size(config, read_hf.shapes(config), hf_config.passes(settings[0]), tied, a, automatic=True)
    if a.long_outputs and a.bits != 4:
        raise Unusable("--long-outputs requires --bits 4.")
    a.long_outputs = a.long_outputs or (8 if a.bits == 4 and settings[2].mamba_heads else None)
    if a.template is None and default_plain(source.folder, config):
        a.template = "plain"  # the built-in template, even beside a file named plain
        print("template  No chat template was supplied. Using --template plain to continue the text.", flush=True)
    if a.text or a.template:
        progress.step("hashing the text and template files")
    a.origin = of_a_model(a, source)
    # A fixed graph may hide a window that the first open length would need.
    c = settings[2]
    if not c.cache % 256 and largest_room(place_holder(c.cache)) > c.cache:
        try:
            other = hf_config.to_config(settings[0], Open(c.cache), a.passes)
            if other.window == c.window:
                a.origin["open_room"] = str(largest_room(other.cache))
        except (Refused, Unusable):
            pass
    report["input"] = source.as_dict()
    clock.stop("settings")
    progress.step("building the new graph")
    plan = Plan(a, source.folder, settings=settings, report=report)
    if not plan.check_scores:
        print("\n".join(plan.words(a)), flush=True)
    clock.stop("graph")
    sentence, note = check_chat(plan, source.folder, read_template(a.template, source.folder), a.type)
    print(f"template  {sentence}", flush=True)
    if note and not plan.check_scores:
        print(f"look at   {note}", flush=True)
    if a.layers_from:
        clock.stop("template")
    with open_layers(a, report) as layers:
        if layers:
            clock.stop("layers")
        pieces = (by_text or getattr(a, "kv_cache", None)) and text_pieces(a, source, plan, report)
        if pieces and a.text:
            cpu_budget.build(plan.config, plan.lengths, a, report, plan.tied, sum(map(len, pieces)))
        if layers and by_text:
            layers.check_text(source.folder, plan, pieces)
        starts = a.long_outputs == 8 and long_outputs.starts(source.folder, plan, read_template(a.template, source.folder), needed=by_text)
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
    if rounding.saved and (passed is not False or getattr(a, "original_side", None)):  # a failed direct build keeps them for inspection
        rounding.saved.remove()
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    if rounding.blocks:
        print("experts   " + experts_in_words(report["experts"]))
        coarse_experts(report, rounding.coarse)
    if a.layers_from and a.no_test:
        report["layers_from"]["compared"] = False
        print(f"look at   The layers of --layers-from were copied and not compared with the original. Run {test_command(source.folder, report['output']['path'])}")
    finish(report, a, passed)
    best_form.weak_sums(report)
    if passed is None and report.get("why_not"):
        if not getattr(a, "original_side", None) or not best_form.too_large_to_check(report):
            print(f"unchecked {report['why_not']}")
        return 1
    if half_products.requested(report["form"]["decode"]) and passed is not False:
        if a.no_gpu or a.no_test or passed is None:
            def tell(text):
                a.last_word = text  # said again behind the second file
                print(text)

            return gpu_result(report, source.folder, passed, tell=tell)
    if passed and not getattr(a, "original_side", None):  # a file that the choice of a form writes has no lasting name yet
        if rounding.made:
            print(f"on a GPU    {test_command(source.folder, a.new, None, gpu=True)}. It also looks for short replies that break off")
        print("\n".join([*try_it(a.new), *(beside_eight(a.model, a.new, best_form.purpose(a)) if a.bits == 4 else ()), *(read_it(a.new, *kinds(source.languages)) if by_text else ())]))
    if "warning" in report:
        a.last_word = report["warning"]
        print(a.last_word)
    return 0 if passed else 1


def check_chat(plan, folder, template, kind):
    """Keep the tool settings only when the runtime writes the author's prompts."""
    progress.step("checking the chat template")
    args = sample_options(plan)
    if hasattr(plan, "passage"):
        args["passage"] = plan.passage
    if isinstance(getattr(plan, "media", None), pictures.Pictures):
        args["sections"] = [s for s in plan.sections if s[0] != "ExecutorMetadataProto"]
    sentence, tools, other = check_template(folder, plan.config, template, plan.chat, kind, **args)
    if not tools:
        plan.sections, plan.notes = metadata.without_tools(plan.sections, plan.notes)
    elif other:
        plan.notes.append(metadata.OTHER_THOUGHTS.format(other))
    return sentence, plan.notes[-1] if not tools or other else None


def write_and_test(a, plan, folder, rounding, report, clock):
    from .parallel import advice
    if a.context and not getattr(plan.config, "hybrid", None) and (note := advice(plan.config, max(plan.lengths))):
        print(f"advice    {note}", flush=True)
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
        rounding.choose_output(plan, matrices, pool, report, clock)
        if a.rounding == "text" and "first_round" not in report:
            count = report["rows_taken_back"] = sum(rounding.taken.values())
            if count:
                unit = "row" if count == 1 else "rows"
                print(f"rounding  Took back {count:,} {unit} for plain rounding (first in {next(iter(rounding.taken))}).", flush=True)
        if plan.check_scores:
            plan = attention_scores.review(plan, a, folder, matrices, report)
            print("\n".join(plan.words(a)), flush=True)
            clock.stop("attention")
        if getattr(plan.config, "inkling", False):
            from .inkling_file import constants
            matrices.update(constants(plan.original))
        if plan.config.query_rank:
            from .bailing_file import positive_rates
            positive_rates(matrices, plan.config, plan.form)
        if rounding.blocks:
            clock.stop("rounding")
            progress.step("proving the graph with finer expert scales", progress.BY_SIZE)
            plan.finer_scales(rounding.blocks)
            clock.stop("proof")
            report |= plan.describe(a)
        if rounding.balance:
            progress.step("checking the graph with the measured cache scales")
            matrices = rounding.balance.apply(matrices)
            plan.config = rounding.balance.configuration(plan.config)
            plan.write("published" if plan.config.parts else None)
            plan.proved = plan.prove()
            report.update(plan.describe(a), kv_cache={"type": "int8", "scales": plan.config.kv_scales})
            clock.stop("cache and proof")
        report["rounded_by"] = "a text" if a.rounding == "text" else "the numbers alone"
        report["rounding"] = a.rounding
        report["scales"] = a.scale_value or ("row" if a.bits != 4 else int(a.scales) if str(a.scales).isdigit() else a.scales)
        report["scale_bits"] = pack.scale_layout(matrices["head"])[1]
        report["output_bits"] = matrices["head"].bits
        report["table"] = a.table
        report["table_shared"] = matrices["embed"] is matrices["head"]
        if rounding.trial:
            sharing = "shared with" if report["table_shared"] else "separate from"
            print(f"table     {a.table} bits, {sharing} the output matrix", flush=True)
        elif a.table == 4:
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
        if hasattr(a, "mixed_device"):
            report["device"] = a.mixed_device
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
        if rounding.blocks:
            # A block may fill a whole row, or every layer may have been rounded twice.
            items["model_finer_layers"] = " ".join(map(str, sorted(rounding.blocks)))
        if plan.config.activation_note:
            items = items or {"model_type": "tf_lite_prefill_decode"}
            if plan.config.blocks:
                items["nemotron_h"] = "".join(plan.config.blocks)
            items["prefer_activation_type"] = plan.config.activation_note
            if getattr(plan.config, "inkling", False):
                from .inkling_file import settings
                items["inkling2_loop"] = settings(plan.config)
            if plan.config.parts:
                items["model_passes"] = str(plan.config.passes)
        if half_products.requested(plan.form["decode"]):
            items.update(products="fp16", backend_constraint="gpu")
            if plan.form["decode"].get("kimi_products") == "fp16":
                items["kimi_products"] = "also" if plan.form["decode"].get("products") == "fp16" else "only"
        progress.step("finding the scales of the weights")  # with plain rounding this is the long part
        for _ in progress.counted((m.scales(0, 0) for m in matrices.values()), len(matrices), "matrix"):
            pass  # the graph holds the scales, and it comes first in the file
        if "first_round" not in report:
            report_scales(matrices, report)
        clock.stop("scales")
        joined = plan.form["decode"].get("router") == "with_gate"
        m = plan.config.mixture
        padded = m and m.padded != m.experts
        if padded:
            items = items or {"model_type": "tf_lite_prefill_decode"}
            items["model_experts"] = str(m.experts)
        if joined or padded:
            for i in plan.config.expert_layers:
                name = f"{i}.expert_router"
                matrices[name] = GatedRouter(matrices[name], matrices.pop(f"{i}.shared_gate") if joined else None)
        if "order" in a.form:
            from .order_file import Order
            from .order_runtime import finished
            plan.graph = Order(report).arrange(plan.graph)
        expert_bias.prepare(plan, matrices, report)
        stored_scales(report, matrices)
        if a.path != "cpu" and not isinstance(plan.media, pictures.Pictures):
            from .check_conditions import check_new
            if notice := check_new(plan.graph):
                report["texture"] = notice
        progress.step("writing the new file")
        written = hashing(matrices)
        expected = {kind: pack.with_oldest_runtime(kind, data, plan.oldest_runtime) for kind, _, data in plan.sections}
        output = report["output"] = plan.media.write(waiting_name(a.new), plan, written, items, a) if plan.media else pack.write_file(
            waiting_name(a.new), plan.graph, written, plan.sections, items=items, system=a.origin, runtime=plan.oldest_runtime, check_space=True, test_space=not a.no_test)
        if plan.media:
            report["media"] = plan.media.placement
        if isinstance(plan.media, pictures.Pictures):
            report.update(type="generic_model" if plan.media.document else "qwen4", pictures=plan.media.info)
        names = ROLES
        if rounding.experts:
            rounding.experts.clear()
        if plan.config.linear_heads:
            names += tuple(f"{plan.config.conv_layers[0]}.{role}" for role in pack.JOINED["zba"])
        if plan.config.mixture:
            names += tuple(f"{plan.config.expert_layers[0]}.{role}" for role in ("expert_router", "shared_gate"))
        report |= {"changed": True, "why_not": None, "weights": {name: scheme(matrices[name]) for name in names if name in matrices}}
        clock.stop("codes and file")
        with named_by_result(a.new, output) as mine:
            if "order" in a.form:
                finished(Container(waiting_name(a.new)), plan.config)
            passed = output["passed"] = test(a, waiting_name(a.new), written, plan.chat, plan.original, report, clock, bool(rounding.made), plan.author,
                                             graph=plan.graph, expected=expected)
            if a.checkpoint is not None:
                check_checkpoint(folder, a.checkpoint, output["path"])
        if not passed:
            a.failed_identity = mine
    return passed


KIMI_BLOCKS = {"kimi.block", "kimi_prompt.long", "kimi_scan.tiles", "kimi_decay.factored", "kimi_state.scale"}  # forms of the prompt that need blocks


class Plan(PlanReport):
    """All that is decided before the weights are there: the graph, and what the file says about its model."""
    check_scores = False

    def __init__(self, a, folder, names=(), settings=None, report=None):
        """`names`: forms that the model needs, beside those that were asked for."""
        settings, whole, config = settings or read_hf.read_settings(folder, a.context, a.passes)
        use_starts = getattr(a, "long_outputs", None) == 8 and not (config.norms_behind or config.extra_norms)
        self.passage = [] if getattr(a, "auto_output", False) and a.rounding == "plain" and not use_starts else None
        self.bits, self.scales, self.table = a.bits, a.scales, a.table
        self.settings = settings
        self.kind = settings["model_type"]
        self.use_qk_norm = settings.get("use_qk_norm")
        self.media = Media(a.media) if a.media else None
        if getattr(a, "pictures", False):
            self.media = pictures.Pictures(folder)
        if getattr(config, "dash", False) and not getattr(a, "pictures", False):
            raise Refused("Use --pictures for Unlimited-OCR-2 with one page per conversation.")
        if self.media and getattr(a, "past", "prompt") == "author":
            raise Refused("Leave out --past author. It is for models without pictures or sound.")
        self.config = self.media.configure(settings, config, a) if self.media else replace(config, prefill_input="tokens", decode_input="tokens")
        widths = {"gate": config.hidden} | blocks.common_widths(config)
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
        if getattr(config, "hybrid", None):
            if a.rounding != "plain" or a.layers_from or a.scales != "32" or a.output_scales or a.spread:
                raise Refused("Use plain rounding with default scales and the original layers for a small hybrid.")
            self.oldest_runtime = "0.21.0"
        if config.channels_apart:
            self.oldest_runtime = passes.RUNTIME  # as for Dory 2, which has the same operator for its states
        self.spread = a.spread
        tied = shared_table(settings)
        if a.spread:
            if why := spread.fits(config):
                raise Refused(f"--spread is not for this model: {why}.")
            self.config = spread.configuration(self.config, tied)
        if a.bits == 4 and not isinstance(a.scales, dict) and (a.rounding == "text" or config.latent or a.scales != "32" or a.output_scales):
            a.scales = self.scales = blocks.by_matrix(a.scales, a.output_scales, config)
        if a.bits == 4 and not config.parts and not getattr(config, "hybrid", None):
            blocks.check_size(config, read_hf.shapes(config), hf_config.passes(settings), tied, a)
        if a.type in FAMILY and self.kind != FAMILY[a.type]:
            raise Refused(f"--type {a.type} is the name of another family: config.json calls this model {self.kind}. Leave --type out.")
        def prepare():
            self.tied = tied
            if report is not None:
                cpu_budget.build(self.config, self.lengths, a, report, tied)
            self.sections, notes, self.chat = metadata.describe(
                folder, c, read_template(a.template, folder), a.type, self.media, past=getattr(a, "past", "prompt"),
                one_question=getattr(a, "one_question", False), example=read_example(getattr(a, "example", None)))
            if isinstance(self.media, pictures.Pictures) and self.chat.calls is pictures.picture_chat.CALL:
                notes = [x for x in notes if x != metadata.CALLS_ARE_TEXT]
                notes.append("Tool calls with nested objects or escaped strings come back as text.")
            self.notes = [self.media.note(x) if self.media else x for x in read_hf.checkpoint_notes(settings, whole)] + notes
            if config.channels_apart:
                self.notes.append("Olmicro asks the GPU for 32-bit activations because 16 bits can lose the norm epsilon and small decays.")

        requested = getattr(a, "prompt_lengths", None)
        if requested is not None:
            prompt_lengths.check(requested, self.config)
        c = self.config
        if getattr(c, "sage", False) and self.bits == 4:
            from .sage_weights import layout
            for columns in sorted({shape[1] for _, _, shape, how, _ in layout(c) if how in ("split", "matrix")}):
                check_width(columns, 32, "Use --bits 8.")
            widths = {}
        if c.query_rank:
            widths["o"] = math.gcd(c.heads * c.kv_rank, c.linear_heads * c.linear_value)
        if getattr(config, "hybrid", None):
            if requested:
                raise prompt_lengths.BadLengths("This model reads its prompts 16 tokens at a time. Omit --prompt-lengths.")
            self.lengths = [16]
        else:
            lengths = (64, 16) if getattr(c, "sage", False) else LENGTHS
            self.lengths = requested or of_a_new_file(c, lengths)
            prompt_lengths.check(self.lengths, c)
        for name, columns in widths.items() if self.bits == 4 else ():
            check_width(columns, weights_per_scale(self.scales, name) or 32 * (a.rounding == "plain"))  # before the weights are fetched
        cache_int8 = getattr(a, "kv_cache", None)
        if cache_int8:
            from .kv_balance import attention_layers

            layers = set(attention_layers(self.config))
            self.config = replace(self.config, kv_scales=tuple((.03125, .0625) if i in layers else () for i in range(config.layers)))
            self.oldest_runtime = "0.21.0"
        try:
            if getattr(c, "sage", False):
                from .sage import plan
                prepare()
                plan(self, a, names)
                return
            if getattr(c, "inkling", False):
                from .inkling_file import plan
                prepare()
                plan(self, a, names)
                return
            if config.parts:
                prepare()
                passes.plan(self, a, names, settings)
                if requested:
                    self.reasons = prompt_lengths.explain(self.reasons, self.lengths)
                if cache_int8:
                    self.prove_cache(tied)
                return
            if config.mixture and a.runtime and forms.version(forms.wanted(a.runtime)) < forms.version(self.oldest_runtime):
                raise Unusable(f"Give LiteRT-LM {self.oldest_runtime} or later with --runtime for a model with experts.")
            chooser = forms.choose
            if getattr(config, "hybrid", None):
                from .small_hybrids import choose as chooser
            if config.channels_apart:
                from .olmicro import choose as chooser
            switches = [s for s in (*a.form, *names) if s != "order" and not s.startswith("picture_")]
            if c.mamba_heads and not c.blocks and "mamba.step" not in switches:
                switches.insert(0, "mamba.step")
            if c.query_rank and requested and any(n & (n - 1) for n in requested) and not any(s.rpartition(":")[2] in KIMI_BLOCKS for s in switches):
                switches.insert(0, "kimi.rows")  # the blocks take powers of two only, and nobody asked for blocks
            self.form, self.reasons = chooser(self.config, self.kind, a.bits, a.path, a.runtime, switches, **({"exact_lengths": True} if requested else {}))
            self.check_scores = not names and attention_scores.candidate(c, self.form, switches, self.lengths)
            if c.query_rank:
                from .bailing import fitting, forms_for
                self.lengths = requested or fitting(self.form, c)
                if self.form["prompt"].get("kimi_scan") == "tiles":
                    prompt_lengths.check(self.lengths, c)
                if self.form["prompt"].get("kimi") == "block":
                    for n in self.lengths:
                        if n & (n - 1):
                            limit = min(opened(c.cache), prompt_lengths.COUNTED, prompt_lengths.MAX_ELEMENTS // opened(c.cache))
                            valid = ", ".join(str(1 << i) for i in range(limit.bit_length()))
                            raise prompt_lengths.BadLengths(f"Ling blocks cannot read {n} tokens. Choose --prompt-lengths from {valid}.")
                forms_for(self.form, self.reasons, self.lengths)
            if requested:
                self.reasons = prompt_lengths.explain(self.reasons, self.lengths)
            if self.kind == "minicpm5_moe" and any("activations" in parts for parts in self.form.values()):
                raise Refused("Omit the activation form to keep the MiniCPM5 router in 32 bits.")
            if config.learned_positions and config.activation_note in precision.FULL and any("activations" in parts for parts in self.form.values()):
                raise Refused("Omit the activation form to keep attention scores in 32 bits.")
            if config.blocks and any("activations" in parts for parts in self.form.values()):
                raise Refused("Nemotron-H requires 32-bit activations. Omit the activation form.")
            self.config = forms.model_layout(self.config, self.form)
            prepare()
            if any(parts.get("rotation") == "computed" for parts in self.form.values()):
                raise Unusable("rotation.computed keeps the angles as an old file computes them, and here there is no old file")
            def without_path():
                more = {"exact_lengths": True} if requested else {}
                try:
                    form, _ = chooser(self.config, self.kind, a.bits, None, a.runtime, switches, **more)
                    if form["decode"].get("attention") == "two_products" and attention_scores.candidate(c, form, switches, self.lengths):
                        return None  # a low score can still move the prompts, and then no graph has the one operator
                    return Model(Source(write_graph(forms.model_layout(self.config, form), without_precision(form), self.lengths)))
                except (Refused, Unusable, ValueError):
                    return None

            if slower := contract.slower_somewhere(a.path, a.runtime, self.form, self.kind, without_path):
                self.notes.append(slower)
            if cache_int8 and self.form["decode"].get("cache") == "written":
                raise Refused("--kv-cache int8 needs cache.operator. Omit the cache.written form.")
            self.write()
            if not self.config.activation_note and (form := precision.for_room(largest_room(self.config.cache), a.path, a.runtime)):
                self.config = replace(self.config, activation_note=precision.NOTES[form])
                self.oldest_runtime = max(self.oldest_runtime, precision.oldest_runtime(form), key=forms.version)
                self.notes.append(f"The file has room for {largest_room(self.config.cache):,} tokens, so it asks a GPU for sums in 32 bits. In 16 bits, a model can lose what stands far back.")
            if opened(self.config.cache) != self.config.cache:
                self.notes.append(open_length.room(self.config.cache, self.lengths))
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
        from .kv_balance import stand_ins

        progress.step("checking the graph with stand-in cache scales")
        c = self.config
        self.proved = prove_graph(self.graph, c, stand_ins(c, self.graph, tied), rounded=c.activation_note not in precision.FULL)
        self.config = replace(c, kv_scales=())

    def open_weights(self, folder, a):
        """Finds every weight in its file, and shows with random numbers in their places that the graph computes this decoder."""
        if getattr(a, "prompt_lengths", None):
            prompt_lengths.signatures(Model(Source(self.graph)), a.prompt_lengths)
        progress.step("reading the checkpoint")
        if isinstance(self.media, pictures.Pictures):
            self.media.open_weights()
        self.original, self.author, self.reader = read_hf.read_model(folder, context_for(self.config.cache), a.passes), None, None
        if getattr(self.config, "dash", False):
            note = self.original.notes[-1]
            self.notes.append(note)
            print(f"routing   {note}", flush=True)
        if self.kind == "qwen3":
            if self.config.qk_norm != self.original.config.qk_norm:
                self.config = replace(self.config, qk_norm=self.original.config.qk_norm)
                self.write()
            if note := hf_config.qwen_norm_note(self.use_qk_norm, self.config):
                self.notes.append(note)
                print(f"look at   {note}", flush=True)
        if getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False):
            from .device import with_vectors
            self.original = with_vectors(self.original)
        layout = {}
        if groups := getattr(self.config, "gate_groups", ()):
            layout["gate_groups"] = groups
        if self.config.mixture:
            layout["mixture"] = self.config.mixture
        if layout:
            self.original = replace(self.original, config=replace(self.original.config, **layout))
        if self.spread:
            self.author = self.original
            self.original, self.reader = spread.turned(self.author)
            # Docling's checkpoint can supply its own head despite the tying flag.
            if self.kind == "granite_docling_text" and self.config.back != self.original.config.back:
                self.config = replace(self.config, back=self.original.config.back)
                self.write()
        if self.bits == 4:
            for name, w in self.original.weights.items():
                if isinstance(w, Bank):
                    continue
                if name != "back" and name.rpartition(".")[2] not in KEPT + FINE and (name != "embed" or self.table == 4) and (name != "head" or a.output_bits == 4):
                    check_width(w.shape[1], weights_per_scale(self.scales, name))
        if not getattr(a, "kv_cache", None):
            self.proved = self.prove()

    def write(self, form=None):
        """The graph. Where the app chooses the length of the cache, the place holder is one that fits this model."""
        form = form or without_precision(self.form)
        self.config, self.graph = open_length.written(self.config, lambda c: write_graph(c, form, self.lengths), settings=self.settings)

    def prove(self):
        # In 16 bits the numbers have to stay close only where a GPU computes in 16 bits. In a deep model with linear attention they can be off by a tenth.
        return prove_graph(self.graph, self.config, self.stand_ins(), rounded=self.config.activation_note not in precision.FULL)
    def finer_scales(self, sizes):
        m = replace(self.config.mixture, blocks=tuple(sorted(sizes.items())))
        self.config = replace(self.config, mixture=m)
        self.original = replace(self.original, config=replace(self.original.config, mixture=m))
        self.write()
        self.proved = self.prove()
    def stand_ins(self):
        """Random numbers in the shape of every weight: enough to show that the graph computes the decoder that config.json describes."""
        found = {**self.original.weights, **self.original.vectors}
        stand_in = ExpertWeights if self.config.mixture else Weights
        return stand_in({name: w.shape for name, w in found.items() if not isinstance(w, Bank)}, {"head": "embed"} if found["head"] is found["embed"] else None)

"""Add a draft model for speculative decoding.

    python fast.py draft OLD.litertlm DRAFTER NEW.litertlm

OLD      A supported text decoder from model or file with token inputs, a packaged HF tokenizer
         and a Jinja chat template. Verification can require unpacking or converting state weights.
DRAFTER  copy uses earlier text for edits and quotations. Free writing can be slower. Copy needs a file without an 8-bit cache.
         Or give DSpark, DFlash or DFlash 2. A compatible Qwen 3.5 checkpoint can supply a look-ahead layer.
         Dory 2.0 needs DFlash 2 with taps numbered by visit, counting from zero.

Use ask --drafts to try the file. In LiteRT-LM, ADAPTIVE measures speed and can turn drafts off.
The language model checks each proposal. Accepted proposals can save passes.
The samples cannot guarantee identical replies or a speedup.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from google.protobuf.message import DecodeError

from . import check_drafts, dflash2_settings, draft_range, draft_settings, empty_places, interrupted, lift, look_ahead_weights, metadata, origin, precision, progress, prove_hand_out, small_table, spread
from .arguments import above_zero, add_forms, add_threads, form_name
from .check_draft_source import repacked
from .container import KIND_NAMES, Container
from .contract import ATTENTION, PRODUCT
from .dflash2_settings import with_kernels
from .draft_caches import with_caches
from .drafted import MOST, write_drafted
from .drafter import Checkpoint, configured, head_factor, own_table, same_sizes
from .drafter_weights import Numbers, matrices, with_lifts
from .errors import Differs, Refused, Unusable
from .find_model import find_model
from .forms import version
from .given import by_itself, opened
from .hand_out import DRAFTER, EMBEDDER, sections
from .hf_config import ENDS, TYPES, factors
from .look_ahead_download import table_rows
from .names import waiting_name
from .new_file import check_names, named_by_result, need_runtime, open_new
from .next_steps import quoted, runtime
from .pack import digest_of, need_room, write_sections
from .plans import Whole
from .prove_drafts import prove_drafts, stand_ins
from .read_hf import INDEX, ONE, read_index, read_settings as read_language, weight_at
from .reading import numbers_of
from .report import peak_memory, tool, versions
from .skim import Skim
from .stored import StoredFilter

DRAFTS = 4  # for a pass, where the user names no number: later ones are seldom right, and each of them makes every pass longer
RUNTIME = "0.21.0"  # the first release of LiteRT-LM that has run such files
ROWS = "decode:attention.rows"  # the fastest single token of that release on WebGPU
NEAR = 0.25  # how far a row may lie from the one that it stands for, as a part of its length: a table of 4 bits is up to 0.15 away


def draft_form(name):
    if name.rpartition(":")[2] == "head.int4":
        raise argparse.ArgumentTypeError("Use file --form head.int4 --original MODEL before draft.")
    return form_name(name)


def add_draft_command(parsers):
    from .check import add_gpu_options

    p = parsers.add_parser("draft", help="copy earlier text or add DSpark, DFlash, DFlash 2 or a Qwen 3.5 look-ahead layer for speculative decoding", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", metavar="OLD", help="the .litertlm file, kept unchanged")
    p.add_argument("drafter", metavar="DRAFTER", help="copy for prompt lookup without another model, or a draft model for this very language model: a folder, or a name on Hugging Face such as owner/model, with @revision behind it for one state of it")
    p.add_argument("new", metavar="NEW", help="the file to write. Its name ends with .litertlm, and nothing of that name may be there")
    p.add_argument("--drafts", type=above_zero, metavar="N", help=f"tokens to draft for each pass, 1 to {MOST}, or up to 15 for copy without linear attention. Default 3 for copy, 5 for DFlash 2, 3 for a look-ahead layer, {DRAFTS} otherwise")
    p.add_argument("--original", dest="author", metavar="MODEL", help="the language model as its author published it, a folder or a name on Hugging Face. The command says when it needs that")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file")
    add_forms(p, draft_form)
    add_gpu_options(p)
    p.add_argument("--no-test", action="store_true", help="skip precision and reply tests. Draft model calibration still uses LiteRT-LM to tokenize samples. Copy needs no calibration. Graph and byte checks still run")
    add_threads(p, "the rounding of the draft model and the test")
    p.set_defaults(run=run)


def run(a):
    """The report for programs is written whatever the end is."""
    if not a.old.endswith(".litertlm") or not os.path.isfile(a.old):
        raise Unusable(f"there is no .litertlm file {a.old} on this machine")
    check_names(a.new, a.json)
    out = open_new(a.json, a.new) if a.json else None
    started, report = time.monotonic(), {"command": sys.argv, "tool": tool(), "versions": versions()}
    try:
        report["exit"] = draft(a, report)
    except BrokenPipeError:
        report.update(changed="output" in report, why_not="The output pipe closed.", exit=1)
        raise
    except BaseException as e:
        known = isinstance(e, (Refused, Unusable))
        why, code = (str(e), 3 if isinstance(e, Refused) else 2) if known else ("The tool has a fault of its own.", 4)
        report |= interrupted.fields(a) if interrupted.asked(e) else {"changed": False, "why_not": why, "exit": code}
        raise
    finally:
        if out:
            report |= {"seconds": round(time.monotonic() - started, 1), "peak_memory_bytes": peak_memory()}
            try:
                with out:
                    json.dump(report, out, indent=1)
            except OSError as error:
                try:
                    os.unlink(a.json)
                except OSError:
                    pass
                saved = report.get("output", {}).get("path")
                where = f" The finished file is {saved}." if saved else ""
                raise Unusable(f"Could not write {a.json} ({error}).{where}") from None
    return report["exit"]


def draft(a, report):
    """The work of the command; what it learns goes into the report at once. Returns the exit code."""
    sections = Container(a.old).sections
    if any("E" in section.items.get("nemotron_h", "") for section in sections):
        raise Refused("This tool cannot add a draft model to Nemotron-H with experts.")
    looped = any("model_passes" in s.items for s in sections)
    if looped:
        if any(s.model_type == DRAFTER or "model_drafts" in s.items for s in sections):
            raise Refused("The dory2 file already holds a draft model.")
        if a.drafter == "copy":
            raise Refused("Copy cannot use a dory2 file. Give a DFlash 2 checkpoint folder or OWNER/MODEL.")
        if Path(a.drafter).is_absolute() and not Path(a.drafter).is_dir():
            raise Refused("Give a DFlash 2 checkpoint folder or OWNER/MODEL for dory2.")
    source = None
    if a.drafter == "copy":
        folder = Path(a.drafter)
        if (folder / "config.json").is_file() and any((folder / name).is_file() for name in (ONE, INDEX)):
            raise Unusable("Write ./copy for the folder.")
        report["drafter"] = {"kind": "copy"}
    else:
        progress.step("finding the draft model")
        source = find_model(a.drafter, small=["config.json", INDEX, "tokenizer*.json", "special_tokens_map.json", "chat_template.jinja"])
        print(f"drafter   {source.in_words()}", flush=True)
        print(f"licence   {source.licence or 'its card names none. Ask its makers before you share the new file'}", flush=True)
        report["drafter"] = source.as_dict()
    print("reading   the old file. A comparison of the whole graph with a plain decoder can take minutes.", flush=True)
    both = Both(a, source)
    if source:
        report["drafter"] = source.as_dict() | {"licence": source.licence or "not named"}
    report |= both.report()
    if not a.no_test and (a.gpu or not both.gpu_only):
        need_runtime()
    print("\n".join(both.words(a.why)), flush=True)
    if notice := report.get("tokenizer_notice"):
        print(f"tokenizer {notice}", flush=True)
    passed = write_and_test(a, both, report)
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    if passed:
        print("\n".join(next_lines(a.new, both.gpu_only, bool(both.plan.old.config.parts), copy=a.drafter == "copy")))
    if missing := report["test"]["not_run"]:
        print(f"incomplete  No complete result for {', '.join(missing)}.")
    if passed and a.path != "cpu" and not opened_on_gpu(report["test"]["checks"]):
        print("look at   No GPU has opened the new file. Before you share it, ask it a question on the GPU that it is for.")
    return 0 if passed else 1


def opened_on_gpu(checks):
    return any(row["passed"] and (row.get("gpu") or row["name"] == "opens" and row.get("software") is False) for row in checks)


def language_name(system):
    if named := origin.named_model(system):
        return "@".join(filter(None, named))


def write_and_test(a, both, report):
    waiting = waiting_name(a.new)
    with ThreadPoolExecutor(a.threads) as pool:
        result = both.read_weights(pool)
        if result:
            report["small_table"] = result
            print(f"table     the best word is among the 256 for {result['share']:.2%} of {result['held_out']:,} held-out states", flush=True)
            if result["share"] < 0.95:
                print("look at   The small table misses more than 5% of the best words. The drafts will be right less often.", flush=True)
        report["range"] = both.range
        both.prove()
        report["proof"] = {"largest_difference": both.worst}
        print(f"proof     simulated decoder and draft calls with substitute weights, both small models checked, largest difference {both.worst:.1e}", flush=True)
        need_room(waiting, both.output_bytes(), 0)
        output = report["output"] = both.write(waiting)
        report["changed"] = True
        with named_by_result(a.new, output):
            passed, checks = True, []
            for name, line in check_drafts.lines(both, waiting, a):
                stopped = not line.details.get("finished", True)
                said = "STOPPED" if stopped else "not run" if line.passed is None else "ok" if line.passed else "FAILED"
                print(f"{name:9} {said:7} {line.sentence.replace(waiting, a.new)}", flush=True)
                checks.append({"name": name, "passed": line.passed, "sentence": line.sentence} | line.details)
                if stopped or line.passed is False:
                    passed = None if stopped else False
                    break
            ran = {row["name"] for row in checks if row["passed"] is not None and row.get("finished", True)}
            missing = [name for name in ("graphs", "numbers", "range", "opens", "replies") if name not in ran]
            for row in checks:
                if not row.get("finished", True) and row["name"] not in missing:
                    missing.append(row["name"])
            report["test"] = {"passed": passed, "complete": not missing, "not_run": missing, "checks": checks}
            if passed is None:
                report["test"]["finished"] = False
            output["passed"] = passed
    return passed


def next_lines(new, gpu_only=False, looped=False, *, copy=False):
    """What the reader does now with the file."""
    gpu = " --backend gpu" if gpu_only or looped else ""
    yield f'talk to it  {runtime()} run {quoted(new)}{gpu} --speculative-decoding adaptive --prompt "Hello"'
    backend = "backend=litert_lm.Backend.GPU(), " if gpu_only else ""
    if looped and not gpu_only:
        backend = "enable_ynnpack=True, "
    yield f"in Python   litert_lm.Engine(..., {backend}speculative_decoding_config=litert_lm.SpeculativeDecodingConfig(mode=litert_lm.SpeculativeDecodingMode.ADAPTIVE))"
    yield "            ADAPTIVE is meant to draft only while that is measured to be faster, ON drafts for every token. Free prose or a high temperature can make both slower. Time your own prompts"
    if copy:
        yield "try it      ask for a corrected page or a long quotation with drafts on and off"
    else:
        yield "share it    name both models and both licences beside the file. The terms of the draft model hold for it as well"


class Language(Whole):
    def _form(self, switches, path, runtime):
        # A second writing after low scores does not change the recorded command.
        saved = named_in(origin.graph_words(self.old.container.system)) if not switches else []
        chosen = super()._form(switches or saved, path, runtime)
        changes = []
        for place, name in (("prompt", f"prefill_{min(self.old.lengths)}"), ("decode", "decode")):
            for op in self.old.model.signature(name).graph.operators:
                if op.kind == PRODUCT:
                    form = "two_products"
                elif op.kind == ATTENTION:
                    form = "rows" if place == "decode" and op.inputs[0].shape[2] > 1 else "one_operator"
                else:
                    continue
                if form != chosen[0][place]["attention"]:
                    changes.append(f"{place}:attention.{form}")
                break
        self.recovered = bool(saved or changes)
        # By name the two products are a precaution against low scores, which the checking pass then needs too. As a default they are not.
        self.low_scores = not {"attention.two_products", "decode:attention.two_products"}.isdisjoint([*saved, *changes, *(switches or ())])
        return super()._form([*saved, *changes, *switches], path, runtime) if changes else chosen


class Both:
    """The language model of the old file and a draft model, and the graphs of the two together."""

    def __init__(self, a, source):
        self.a, self.source = a, source
        self.plan = plan = self._plan()
        old, c = plan.old, plan.old.config
        sections = {s.kind: s for s in old.container.sections}
        if "HF_Tokenizer_Zlib" not in sections or "LlmMetadataProto" not in sections:
            raise Refused("Calibration needs a packaged HF tokenizer and a Jinja chat template.")
        if not metadata.LlmMetadata.FromString(bytes(old.container.data(sections["LlmMetadataProto"]))).jinja_prompt_template:
            raise Refused("Calibration needs a Jinja chat template in OLD.")
        self.turned = old.section.items.get("model_spread") == spread.KIND
        self.asked = None  # the original of the language model, where something is taken from it
        self.gpu_only = bool(c.linear_heads and not c.parts) or plan.gpu_only
        if source is None:
            from .copied import DEFAULT, lookup

            self.look = None
            try:
                self.drafter = lookup(c)
            except ValueError as e:
                raise Refused(f"Cannot add drafts because {e}.") from None
            self.drafts = a.drafts or DEFAULT
            if self.drafts > self.drafter.most:
                raise Unusable(f"Choose 1 to {self.drafter.most} drafts for copy with this model.")
        else:
            self._checkpoint(source, old, c)
        self._build(a, plan, c)

    def _checkpoint(self, source, old, c):
        a = self.a
        progress.step("reading the draft checkpoint")
        settings = draft_settings.load(source.folder)
        kind = settings.get("model_type")
        if c.parts and not dflash2_settings.recognized(settings):
            raise Refused("The dory2 decoder needs a DFlash 2 draft model.")
        self.look = None
        if not c.parts and kind in ("qwen3_5", look_ahead_weights.TYPE) and not dflash2_settings.recognized(settings):
            self.look = look_ahead_weights.Checkpoint(source, old, self._say)
            factor = self._table_factor(self.look.table, None)
            self.drafter = replace(self.look.drafter, table_scale=1 / factor)
        else:
            settings = draft_settings.read(settings, c)
            target = draft_settings.target(settings)
            made = language_name(old.container.system) or old.container.system.get("made_from", "unknown")
            if target and str(target).split("@")[0] != made.split("@")[0]:
                print(f"look at   The drafter names {target} as its target. OLD names {made}. Check the parent model and token IDs.", flush=True)
            base = configured(settings, c)
            factor = self._factor(base.mask)
            carried = factor if factor == 1 else head_factor(old, factor)
            if carried is None:
                print(f"look at   The rows of OLD's token table are {factor:g} times the author's. Its output matrix holds other rows, so it is taken to be the author's.", flush=True)
            self.drafter = base if factor == 1 else configured(settings, c, factor, carried or 1.0)
        second = self.drafter.kind == "dflash2"
        if second:
            checkpoint = Checkpoint(source.folder, self.drafter)
            if c.parts:
                checkpoint.drafter = with_lifts(checkpoint, self.turned)
            self.drafter = with_kernels(checkpoint)
        if self.turned and (second or not self.drafter.short):
            self.drafter = self.drafter.with_a_last_matrix()
        self.last_gain = self._last_gain()
        self.drafts = min(self.drafter.most, MOST, a.drafts or (3 if self.look else 5 if second else DRAFTS))
        if a.drafts and a.drafts > self.drafts:
            raise Unusable(f"--drafts {a.drafts}: this draft model writes 1 to {self.drafts} drafts for a pass.")

    def _build(self, a, plan, c):
        self.check = "pairs" if a.path == "metal" else "one_operator"
        try:
            progress.step("building the draft graph")
            self.graph = write_drafted(c, plan._graph_form(), plan.lengths, self.drafter, self.drafts, self.check, low_scores=self.plan.low_scores)
        except ValueError as e:
            raise Refused(f"This tool has no form for this model with a draft model: {e}.") from None
        self.worst, self.matrices = None, None

    def _plan(self):
        """Prove the base before adding draft state and fixing the verifier length."""
        a, container, asked = self.a, Container(self.a.old), 0
        for s in container.sections:
            if s.model_type == DRAFTER:
                raise Refused("The file holds a draft model already. Take the file that it was made from.")
            if s.kind == "LlmMetadataProto":
                try:
                    asked = metadata.LlmMetadata.FromString(bytes(container.data(s))).max_num_tokens
                except DecodeError:
                    raise Unusable("Could not read the settings in OLD. Check the file and try again.") from None
            if s.kind == "ExecutorMetadataProto":
                try:
                    executor = metadata.ExecutorMetadata.FromString(bytes(container.data(s)))
                except DecodeError:
                    raise Unusable("Could not read the attention settings in OLD. Check the file and try again.") from None
                masks = executor.llm_executor_metadata.attention_mask_settings
                if masks.attention_mask_type not in (0, 1) or masks.local_attention_mask_type not in (0, 1):
                    raise Refused("The verifier needs causal attention. Choose a language model that uses causal attention.")
        if any("model_passes" in s.items for s in container.sections):
            from .pass_file import Plan

            plan = Plan(a, check_drafts.check_looped)
            self.original_cache = plan.old.config.cache
            return plan
        with lift.named_as_the_reason(container):
            plan = Language(a.old, a.form or (), a.path, a.runtime, anyway=True)
        old, c = plan.old, plan.old.config
        if a.drafter == "copy" and c.kv_scales:
            raise Refused("Copy cannot use a file that keeps keys and values in 8 bits.")
        regroup = not old.experts and repacked(old)
        self.original_cache = c.cache
        fixed = by_itself(c.cache, asked)
        if fixed != c.cache and not c.tables and max(plan.lengths) <= fixed:
            # The verifier stores a row of slot numbers. Freeze the runtime default before making that row.
            more = f" OLD can take up to {opened(c.cache):,} where an app asks for them." if fixed < opened(c.cache) else ""
            old.config = c = replace(c, cache=fixed)
            print(f"cache     The draft graph fixes the context at {c.cache:,} tokens.{more}", flush=True)
        if text := c.linear_heads and empty_places.unnamed(container, old.model.signature("decode")):
            print(f"look at   {text}", flush=True)
        for ok, what in (
            (not old.front, "operators stand in front of the layers of this model, as for pictures"),
            (not old.experts, "it has layers with experts"),
            (not c.kv_scales, "it keeps the conversation's keys and values in 8 bits"),
            (not c.conv_layers or c.linear_heads or c.mamba_heads, "the language model has convolution-only layers that cannot go back behind a wrong draft"),
            (not c.mamba_heads and not (c.linear_heads and c.extra_norms), "some of its layers keep a state that can not go back behind a wrong draft"),
            ("embeddings" not in (c.prefill_input, c.decode_input), "its graphs take vectors, and the runtime wants graphs that look the tokens up themselves"),
            (all(m.bits <= 8 or m.shape[0] == 1 or c.linear_heads and name.endswith((".a", ".b")) for name, m in old.matrices.items()), "some of its matrices are kept in 16 or 32 bits"),
            (opened(c.cache) == c.cache, f"its context is variable (its cache of {c.cache:,} slots stands for any length), and the drafts need a fixed one. A file that the command `model` writes from the original has that"),
        ):
            if not ok:
                raise Refused(f"This tool has no form for the file with a draft model: {what}.")
        if plan.notes:
            raise Unusable("Choose the numbers that a GPU computes in with the command `file` first, and take the file that it writes.")
        if not plan.is_fast and not regroup:
            raise Refused("The file is not in the form in which this tool writes one. Run `python fast.py file OLD FAST.litertlm` first and take FAST.litertlm here, or name the --form words with "
                          "which it was written.")
        if not a.form and not plan.recovered and a.path in (None, "webgpu") and c.heads > c.kv_heads > 1:
            plan.form, plan.reasons, _ = Whole._form(plan, [ROWS], a.path, a.runtime)
        if a.runtime and version(a.runtime) < version(RUNTIME):
            raise Unusable(f"A file with a draft model needs LiteRT-LM {RUNTIME} or later, not {a.runtime}.")
        plan.oldest_runtime = max(plan.oldest_runtime, RUNTIME, key=version)
        return plan

    def _original(self):
        """The Source of the language model as its author published it, or None where nobody names one."""
        if self.asked is None:
            name = self.a.author or language_name(self.plan.old.container.system)
            progress.step("finding the original model")
            self.asked = same_sizes(find_model(name), self.plan.old.config) if name else False
        return self.asked or None

    def _factor(self, mask):
        """The rows of the token table in the file are those of its author times this. A draft model with a table of its own shows it; else the settings of the original say it."""
        c = self.plan.old.config
        if c.parts and self.a.author:
            self._original()
        self.source.get_weights(self._say)
        progress.step("reading the draft checkpoint")
        own = own_table(self.source.folder, c)
        if own is None:
            if c.parts:
                return 1.0
            original = self._original()
            settings = read_language(original.folder)[0] if original else {}
            if settings.get("model_type") in TYPES:
                return factors(settings).get("embed", 1.0) / c.embed_scale
            if not original and c.embed_scale != 1:
                raise Unusable(f"OLD does not name its original, and its graph multiplies the token vectors by {c.embed_scale:g}. Name the original language model with --original.")
            why = "The original of OLD is of a kind that this tool does not know" if original else "OLD does not name its original"
            print(f"look at   {why}, so its token table is taken to hold the author's numbers." + ("" if original else " To be sure, name the original with --original."), flush=True)
            return 1.0
        return self._table_factor(own, mask)

    def _table_factor(self, own, mask):
        progress.step("comparing the token tables")
        table, c = self.plan.old.matrices["embed"], self.plan.old.config
        ids = table_rows(c.vocab)
        full = mask is None and own.shape[0] == c.vocab

        def rows(start, count):
            mine = own.rows(start, count)
            if self.turned:
                mine = spread.spread(mine, c.norm_groups)
            return mine, numbers_of(table, start, count)

        mine = own.rows(0, len(ids)) if mask is None and not full else np.concatenate([own.rows(i, 1) for i in ids])
        mine = spread.spread(mine, c.norm_groups) if self.turned else mine
        theirs = np.concatenate([numbers_of(table, i, 1) for i in ids])
        used = mine.any(1) & theirs.any(1) & (np.asarray(ids) != mask)
        if (full or mask is not None) and not used.any():
            for start in range(0, c.vocab, 1024):
                stop = min(start + 1024, c.vocab)
                mine, theirs = rows(start, stop - start)
                used = mine.any(1) & theirs.any(1) & (np.arange(start, stop) != mask)
                if used.any():
                    break
        if not used.any():
            raise Refused("Could not find the token table scale. No available row is nonzero in both tables. Choose a checkpoint with matching nonempty rows.")
        ratio = np.einsum("ij,ij->i", mine, theirs) / np.maximum(np.einsum("ij,ij->i", mine, mine), 1e-30)
        factor = float(np.median(ratio[used]))
        if mask is not None:
            far = np.linalg.norm(theirs - factor * mine, axis=1) / np.maximum(np.linalg.norm(theirs, axis=1), 1e-30)
            if not factor > 0 or np.median(far[used]) > NEAR:
                raise Refused("The draft model holds the token table of another model than this one. Take one that was trained for the very model in the file.")
        # A common scale must be positive. A sign reversal counts as disagreement.
        factor = abs(factor)
        factor = 1.0 if abs(factor - 1) < 0.03 else float(f"{factor:.3g}")
        if mask is not None:
            mine, theirs = rows(mask, 1)
            mine, theirs = mine.astype("f8"), theirs.astype("f8")
            if mine.any() != theirs.any() or not np.linalg.norm(theirs - factor * mine) <= NEAR * np.linalg.norm(theirs):
                raise Refused("The draft model needs a different mask vector. Choose a draft model that shares the mask vector with OLD.")
            return factor

        count = c.vocab if full else len(ids)
        bad = 0
        for start in range(0, count, 1024):
            if full:
                mine, theirs = rows(start, min(1024, count - start))
            distance = np.linalg.norm(theirs - factor * mine, axis=1)
            bad += int(np.count_nonzero(~(distance <= NEAR * np.linalg.norm(theirs, axis=1))))
        print(f"table     compared {count} token rows of {c.vocab}, {bad} disagree after scaling", flush=True)
        if not factor > 0 or 10 * bad > count:
            raise Refused(f"The look-ahead token table disagrees with OLD in {bad} of {count} compared rows after scaling.")
        return factor

    def _last_gain(self):
        """The gain of the language model's last norm divided by its mean before spreading."""
        c = self.plan.old.config
        if c.parts or not self.drafter.back or self.drafter.short or (c.back_at_head and not self.look):
            return None
        original = self._original()
        if original is None:
            if c.back_at_head:
                raise Unusable("The look-ahead layer needs the gain of the last norm to project the hidden state. Name the original language model with --original.")
            raise Unusable("The output matrix of this file holds the gain of the last norm, and the draft model has to know it. Name the original of the language model with --original.")
        settings, whole, _ = read_language(original.folder)
        kind = TYPES[settings["model_type"]]
        begins, wanted = whole.begin if whole else kind.begin, {**ENDS, **kind.tensors}["norm"]
        choose = lambda names: next((n for n in names if ours(n, begins) == wanted), None)
        listed = read_index(original.folder) if (original.folder / INDEX).is_file() else {}
        progress.step("reading the last norm from the original model")
        found = original.one_tensor(listed.get(choose(listed), ONE), choose)
        if found is None:
            raise Refused(f"{original.name} has no {wanted}, so it is no model of the kind that its settings name.")
        name, kept, shape, data = found
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "row")
            path.write_bytes(data)
            gain = weight_at(name, (path, kept, shape, 0), 0, (c.hidden,), (c.hidden,), 1.0).rows(0, 1)[0] + float("norm" in kind.less_one)
        mean = np.abs(gain).mean()
        if c.back_at_head:
            if not np.isfinite(mean) or mean <= 0:
                raise Refused(f"{name} of {original.name} has no usable gain. Check that the values are finite and at least one is nonzero.")
        elif not (np.isfinite(gain).all() and gain.all()):
            raise Refused(f"{name} of {original.name} holds zeros or values that are not finite numbers.")
        return gain / mean

    def _say(self, text):
        progress.step("downloading the draft weights")
        print(f"download  {text}", flush=True)

    def prove(self):
        progress.step("comparing the graphs with the draft model with a plain decoder and a plain draft model", "a minute or a few")
        old = self.plan.old
        try:
            self.worst = prove_drafts(self.graph, old.config, self.drafter, self.drafts, stand_ins(old.stand_ins()[0], self.drafter))
            prove_hand_out.built(sections(old.config.vocab, self.drafts), old.config.vocab, self.drafts)
        except Differs as e:  # a fault of the writer, and none of the file
            raise Refused(f"The graphs that this tool would write do not pass their own proof: {e}") from None

    def read_weights(self, pool):
        """The matrices of both models by the names in the graph. The draft model is rounded when they are written."""
        progress.step("reading the draft weights")
        old = self.plan.old
        # Both the step kernel and the ordinary convolution in verify take float taps.
        linear = () if old.config.parts else old.config.conv_layers
        for i in linear:
            name = f"{i}.filter"
            if isinstance(old.matrices[name], StoredFilter):
                old.matrices[name] = Numbers(old.matrices[name].floats())
        result, sample_states = None, []
        if self.drafter.kind == "copy":
            found = {}
        elif self.look:
            found = look_ahead_weights.matrices(self.look, old, self.last_gain, self.turned, pool)
            result = small_table.fit(old, self.drafter, found, pool, sample_states)
        else:
            found = matrices(Checkpoint(self.source.folder, self.drafter), pool, old.config.norm_groups, self.turned, self.last_gain)
        for i in linear:
            if old.config.log_rate:
                found[f"{i}.rate"] = Numbers(-np.exp(numbers_of(old.matrices[f"{i}.a_log"], 0, 1)))
            else:
                found[f"{i}.a_log"] = Numbers(np.log(-numbers_of(old.matrices[f"{i}.rate"], 0, 1).astype("f8")))
        if self.drafter.kind == "copy":
            self.matrices, self.new = old.matrices | found, found
            self.range = {"largest_digit": max(511, (old.config.vocab - 1) // 512)}
            return None
        self.drafter, found, self.tokens, self.range = draft_range.prepare(old, self.drafter, self.drafts, found, sample_states, self.plan.lengths)
        if self.drafter.state != 1 or self.drafter.norms != 1:
            self.graph = write_drafted(old.config, self.plan._graph_form(), self.plan.lengths, self.drafter, self.drafts, self.check, low_scores=self.plan.low_scores)
        self.matrices = old.matrices | found
        self.new = found
        return result

    def output_bytes(self):
        size = sum(m.shape[0] * (m.shape[1] * m.bits // 8 + (m.shape[1] // m.block * 2 if m.block else 12)) for m in self.new.values())
        return self.plan.old.container.source.size + size + (1 << 24) + 8 * len(self.graph)

    def write(self, path):
        plan, container = self.plan, self.plan.old.container
        progress.step("checking the old file hashes")
        container.check_hashes()
        progress.step("rounding the draft model and writing the new file")
        plan._no_other_reader()
        plan.graph, plan.old.matrices = self.graph, self.matrices
        parts = []
        for kind, notes, pieces in plan._parts():
            if notes.get("model_type") == EMBEDDER:  # the graphs look their tokens up themselves, and the runtime takes one section of this name
                continue
            if KIND_NAMES.get(kind, kind) == "ExecutorMetadataProto":
                pieces = with_caches(b"".join(pieces()), plan.old.config, self.drafter.config.layers, self.original_cache)
            elif KIND_NAMES.get(kind, kind) == "LlmMetadataProto" and self.original_cache != plan.old.config.cache:
                meta = metadata.LlmMetadata.FromString(b"".join(pieces()))
                meta.max_num_tokens = min(meta.max_num_tokens, plan.old.config.cache)
                pieces = lambda d=meta.SerializeToString(deterministic=True): (d,)
            elif KIND_NAMES.get(kind, kind) == "HF_Tokenizer_Zlib":
                pieces = lambda d=metadata.with_line_ends(b"".join(pieces())): (d,)
            elif kind == "TFLiteModel":  # the graph that was written here; the sections of the old file have numbers for their kinds
                notes = notes | {"model_drafts": f"{self.drafter.kind} {self.drafts} {self.check}"}
                if self.gpu_only:
                    notes["backend_constraint"] = "gpu"
            parts.append((kind, notes, pieces))
        parts += [(kind, notes, lambda d=data: (d,)) for kind, notes, data in sections(plan.old.config.vocab, self.drafts)]
        return write_sections(path, parts, origin.new_graph(container.system, self.origin()))

    def origin(self):
        """How the new file was made. What the old one says about its own making stays, under other names."""
        a, before = self.a, self.plan.old.container.system
        words = ["draft", "--drafts", self.drafts, *origin.choices(a)]
        if self.asked and a.author:
            words += ["--original", self.asked.in_a_note()]
        old = f"{os.path.basename(a.old)}, sha256 {self.digest}"
        previous = {f"old_{k}": before[k] for k in origin.ORIGIN if k in before}
        if name := language_name(before):
            previous[origin.NAME] = name
        if self.drafter.kind == "copy":
            return previous | origin.notes(old, "draft", "copy", *words[1:]) | {"drafter": "copy"}
        return previous | origin.notes(old, *words) | {
            "drafter": self.source.in_a_note(), "drafter_licence": self.source.licence or "not named"}

    @property
    def digest(self):
        if not hasattr(self, "_digest"):
            progress.step("hashing the old file")
            self._digest = digest_of(self.a.old)
        return self._digest

    # What the user and a program read

    def words(self, why=False):
        d, c = self.drafter, self.plan.old.config
        taps = ", ".join(map(str, d.taps))
        source = "visit" if c.parts else "layer"
        if d.kind == "copy":
            yield f"drafts    Copy up to {self.drafts} tokens per pass from the latest longest match in the conversation."
        elif self.look:
            yield f"drafts    One look-ahead layer (look_ahead) reads the final state and proposes {self.drafts} tokens per pass."
        else:
            kind = {"dflash": "DFlash", "dflash2": "DFlash 2", "dspark": "DSpark"}[d.kind]
            layers = "layer" if d.config.layers == 1 else "layers"
            yield (f"drafts    {kind} ({d.kind}) uses {d.config.layers} draft {layers} and reads decoder {source} outputs {taps}, counting from zero. "
                   f"It proposes {self.drafts} tokens per pass.")
        if d.short:
            yield f"          it knows {d.short:,} of the {c.vocab:,} tokens, and drafts no other"
        yield f"prompts   graphs of {', '.join(map(str, self.plan.lengths))} tokens"
        yield f"runtime   minimum targeted LiteRT-LM version {self.plan.oldest_runtime}"
        old = self.plan.old
        if precision.fact(old.section):
            from .inplace import slots_of

            skim = Skim(old.model)
            form = precision.for_room(slots_of(skim) or 0) or precision.FORM
            if not precision.why_not(old.section, skim, form):
                yield (f"look at   OLD asks the GPU for 32-bit numbers, which is slower on many GPUs, and the new file keeps that. Where OLD answers as well in 16 bits, "
                       f"change it first: `python fast.py file OLD BASE.litertlm --form {form} --gpu`. Then give BASE.litertlm to this command.")
        if self.gpu_only:
            yield "          GPU only. Use --gpu to check its replies."
        if why:
            yield from (f"why       {text}" for text in self.plan.reasons)

    def report(self):
        d = self.drafter
        return {
            **self.plan.lines.notice(),
            "input": {"path": self.a.old, "bytes": os.path.getsize(self.a.old), "sha256": self.digest},
            "drafts": {"kind": d.kind, "for_each_pass": self.drafts, "layers": 0 if d.kind == "copy" else d.config.layers, "reads_layers": list(d.taps), "tokens_known": d.short or d.config.vocab, "check": self.check,
                       "table_scale": d.table_scale, "head_scale": d.head_scale, "spread": self.turned},
            "form": self.plan.form, "prompt_lengths": list(self.plan.lengths), "meant_for": {"path": self.a.path or ("gpu" if self.gpu_only else "any"), "oldest_runtime": self.plan.oldest_runtime},
        }


def named_in(words):
    """The forms in a note `made_with`: those that the graphs of the old file have. What such a word did to the numbers is in the old file already."""
    words, found = words.split(), []
    for word, name in zip(words, words[1:]):
        if word == "--form" and name.rpartition(":")[2] not in {"head.int4", *precision.NOTES}:
            try:
                found.append(form_name(name))
            except argparse.ArgumentTypeError:  # a form of an earlier version
                pass
    return found


def ours(name, begins):
    """The name that a weight has in a model which is nothing but a decoder."""
    begin = next((x for x in begins if name.startswith(x)), None)
    return name if begin is None else begins[begin] + name[len(begin):]

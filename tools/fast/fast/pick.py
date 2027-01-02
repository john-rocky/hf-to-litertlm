"""Choose forms by timing disposable graphs. Only the normal file writer can publish a result."""
import argparse
import hashlib
import math
import os
import shlex
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from pathlib import Path

from . import forms, head4, inplace, lift, mamba, pack, precision, progress, recurrent
from .arguments import add_threads, form_name
from .container import Container, KIND_NAMES
from .errors import Refused, Unusable
from .given import opened as slots_for
from .publish import staging_directory
from .new_file import check_names, need_runtime, report_path, save_report
from .origin import choices, new_graph
from .plans import InPlace, Whole, plan_for
from .rewrite import BLOCK, opened
from .pick_carrier import Carrier
from .pick_search import METRICS, OLD, Expired, Move, Search, label
from .pick_time import Timer


def minutes(word):
    value = float(word)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("Give a finite number of minutes, zero or more.")
    return value


def add_pick_command(parsers, write_and_test):
    p = parsers.add_parser("pick", description="Time several forms of OLD on this machine. Write the fastest one that passes the checks to NEW.")
    p.add_argument("old", metavar="OLD", help="the .litertlm file to try")
    p.add_argument("new", metavar="NEW", help="the new .litertlm file to write")
    p.add_argument("--path", choices=forms.PATHS, default="webgpu", help="where to run the graph (default webgpu)")
    p.add_argument("--runtime", default=forms.load()["release"]["runtime"], help="target LiteRT-LM version (default %(default)s)")
    p.add_argument("--also", type=form_name, action="append", default=[], metavar="NAME", help="allow this form even if it changes precision or weights")
    p.add_argument("--original", dest="checkpoint", metavar="FOLDER", help="local checkpoint for --also head.int4")
    p.add_argument("--for", dest="prefer", choices=METRICS, help="which gain to use when a form changes both graphs")
    p.add_argument("--minutes", type=minutes, metavar="N", help="limit the search time. Checks can take longer.")
    p.add_argument("--json", metavar="REPORT", help="save the checks of the chosen file in a new report")
    p.add_argument("--time-with", metavar="COMMAND", help='append the file path to COMMAND. Read "reply" and "prompt" in tokens per second from JSON.')
    add_threads(p, "timing and checks")
    p.set_defaults(run=run, write_and_test=write_and_test)


def say(line):
    print(line, flush=True)


def refusal(name, reason):
    """Report the cause once, without the file command's follow-up instructions."""
    line = (reason or "This form is unavailable.").partition(". ")[0]
    say(f"{name}  refused  {line.rstrip('.')}.")


class Cached(Whole):
    def _open(self, where, switches, before_layers):
        old = copy(where)
        old.matrices = dict(where.matrices)
        old.front = copy(where.front)
        if switches is not None:
            before_layers(old.decode, switches)
        return old


class Duplicate(Refused):
    pass


class Trial(Cached):
    compares_rooms = False  # the winner is planned once more, and compared there

    def __init__(self, old, names, a, seen, change):
        self.seen, self.change = seen, change
        super().__init__(old, names, a.path, a.runtime)

    def _graph_form(self):
        key = tuple((place, tuple(sorted(parts.items()))) for place, parts in self.form.items())
        if key in self.seen:
            raise Duplicate("The graph is unchanged.")
        self.seen.add(key)
        return super()._graph_form()

    def _prove_new(self, old):
        pass

    def _parts(self):
        if self.change:
            self.old.matrices["head"] = self.change.rounded
            if self.change.tied and "embed" in self.old.matrices:
                self.old.matrices["embed"] = self.change.rounded
        return super()._parts()


class Edit(inplace.Plan):
    def __init__(self, container, switches, path, change):
        self.change = change
        super().__init__(container, switches, without=forms.in_place_without(path), head=bool(change))
        if change and not self.prepared:
            self.prepared = self._new_graph()

    def _new_graph(self):
        if not self.change:
            return super()._new_graph()
        from .container import Source
        from .fields import Place, open_graph
        from .head_graph import buffer, change_tensor
        from .regraph import Uses, read_tables, sweep, written

        self.old = open_graph(self.container, self.section)
        model = read_tables(self.old)
        before = Uses(model)
        made = self._change(model)
        w = pack.Weight("head", {"head": self.change.rounded})
        codes, scales = buffer(model, b""), buffer(model, w.scales()) if w.block else None
        for section, i, j in self.change.targets:
            if section.begin == self.section.begin:
                change_tensor(model.subgraphs[i], j, model, w, scales, codes, None)
        places = dict(enumerate(self.old.inside))
        places[codes] = Place(Source(b"".join(w.codes())), 0, w.size)
        buffers = sweep(model, before)
        weights = self._weights(model, made)
        graph = written(model, [places.get(i) for i in buffers])
        self._prove(model, graph, weights)
        return graph, weights

    def _prove(self, model, graph, weights):
        if self.lifts:
            from .lift import Lifts, assembled
            from .old_graph import OUTSIDE

            groups = {}
            for group in model.externalBufferGroups or []:
                name = group.name.decode()
                if name.partition(":")[0] == OUTSIDE:
                    section = self.container.weights_of(name.partition(":")[2].lower() or self.section.model_type)
                    groups[name] = weights if weights and section.model_type == self.section.model_type else [self.container.data(section)]
            raised = Lifts(assembled(graph, groups))
            self.lifts = raised if raised.rows else None


def names_from(ledger, also, edits=False):
    """Split independent graph switches. Try the common spelling if the writer needs both."""
    places = {}
    together = inplace.forms_in_place() | {head4.FORM}
    for entry in ledger["forms"]:
        name = entry["id"]
        if entry["status"] not in forms.WRITABLE or edits and name not in together:
            continue
        if name.startswith("activations.") or name in ("products.fp16", head4.FORM):
            if name not in also:
                continue
        places.setdefault(name, set()).update(forms.PLACES[entry["where"]])
    for name, where in places.items():
        if name in together or name == "products.fp16" or len(where) == 1:
            yield [Move(name, tuple(metric for place, metric in zip(forms.PLACES["both"], METRICS) if place in where))]
        else:
            yield [Move(f"{p}:{name}", (m,)) for p, m in zip(forms.PLACES["both"], METRICS)]


def candidate_args(a, names, new):
    return argparse.Namespace(command="file", old=a.old, new=str(new), form=list(names), path=a.path, runtime=a.runtime,
                              original=a.checkpoint if head4.FORM in names else None, keep_table=False, change=None,
                              in_place=False, threads=a.threads, gpu=False, no_gpu=False, no_test=False, json=None, template=None)


def command(a):
    paths = [f"./{p}" if p.startswith("-") else p for p in (a.old, a.new)]
    args = ["uv", "run", "fast.py", "file", *paths, *choices(a), "--threads", str(a.threads)]
    if a.original:
        args += ["--original", a.original]
    if a.gpu:
        args.append("--gpu")
    return shlex.join(args)


class Trials:
    def __init__(self, a, folder, pool, deadline):
        self.a, self.pool, self.change = a, pool, None
        try:
            self.old = old = opened(a.old)
        except Refused as why:
            say(f"Edits in place only   {why}")
            self.old = old = None
        self.container = container = old.container if old else Container(a.old)
        container.check_hashes()
        self.base = ()
        if old:
            slots = old.config.cache
            if old.config.linear_heads:
                self.base += (BLOCK,)
            if old.config.mamba_heads:
                self.base += (mamba.FORM,)
        else:
            from .prompt_graphs import sizes_of

            _, slots = sizes_of(a.old)
        first = pack.oldest_runtime(container)
        if forms.version(a.runtime) < forms.version(first):
            raise Unusable(f"The file needs LiteRT-LM {first} or later.")
        self.timer = Timer(a, slots_for(slots or 1154), folder, deadline)
        self.carrier = Carrier(container, Path(folder) / "trial.litertlm")
        self.cache, self.failures, self.signatures = {}, {}, set()
        self.seen = {True: set(), False: set()}
        self.plans = {}

    def parts(self, names):
        a = self.a
        head = head4.FORM in names
        switches = [n for n in names if n != head4.FORM]
        if head and self.change is None:
            self.change = head4.Change(a.old, a.checkpoint, self.pool)
        change = self.change if head else None
        plan = None
        if self.old:
            try:
                plan = Trial(self.old, switches, a, self.seen[head], change)
            except (Duplicate, lift.Unsafe, recurrent.SizeError):
                raise
            except Refused:
                if set(switches) - inplace.forms_in_place():
                    raise
        if plan:
            if not switches and not plan.is_fast and plan.signs_of_a_switch and plan.looks_like(plan.signs_of_a_switch):
                # file recognizes a previous rewrite made with explicit switches.
                other = Trial(self.old, plan.signs_of_a_switch, a, set(), change)
                if other.is_fast:
                    plan = other
            signature = (hashlib.sha256(plan.graph).digest(), tuple(plan.notes.items()), head)
            if signature in self.signatures or plan.stays and not head:
                raise Duplicate("The graph is unchanged.")
            plan._no_other_reader()
            parts = plan.parts if plan.lifts else plan._parts()
            index = next(i for i, (kind, _, _) in enumerate(parts) if kind == "TFLiteModel")
            version = pack.VERSION
            self.plans[names] = plan.asked_for
        else:
            precision.requested(switches, a.runtime)
            plan = Edit(self.container, switches, a.path, change)
            signature = (tuple(e["name"] for e in plan.edits), tuple(plan.notes.items()), head)
            if signature in self.signatures:
                raise Duplicate("The graph is unchanged.")
            parts = [(k, n, lambda d=d: d if isinstance(d, list) else [d]) for k, n, d in plan.sections]
            index = self.container.sections.index(plan.section)
            if not head and not plan.lifts and not plan.found:
                from .fields import open_graph
                from .regraph import read_tables, written

                graph = open_graph(self.container, plan.section)
                parts[index] = (*parts[index][:2], lambda: written(read_tables(graph), graph.inside))
            version = self.container.version
            self.plans[names] = None
        if head and self.change.embedder_tables:
            from .head_graph import ChangedGraph

            section = next(iter(self.change.embedder_tables))[0]
            w = pack.Weight("head", {"head": change.rounded})
            graph = ChangedGraph(self.change.container, section, self.change.targets, None, w, False)
            for i, (kind, notes, _) in enumerate(parts):
                if KIND_NAMES.get(kind, kind) == section.kind and notes.get("model_type") == section.items.get("model_type"):
                    parts[i] = kind, notes, graph.pieces
        args = candidate_args(a, names, a.new)
        system = new_graph(self.container.system, {"made_with": " ".join(["file", *choices(args)])})
        layout = self.carrier.prepare(parts, index, system, version)
        self.signatures.add(signature)
        self.cache[names] = layout

    def prepare(self, names):
        self.timer.check_time()
        try:
            self.parts(names)
        except (Refused, Unusable) as why:
            self.failures[names] = str(why)
            return False
        return True

    def candidates(self):
        moves = []
        self.prepare(self.base)
        offered = set(self.base)
        for group in names_from(forms.load(), self.a.also, self.old is None):
            found = []
            for move in group:
                if move.name not in self.base and self.prepare((*self.base, move.name)):
                    found.append(move)
            bare = group[0].name.rpartition(":")[2]
            if not found and len(group) == 2 and bare not in self.base and self.old is not None:
                if self.prepare((*self.base, bare)):
                    found.append(Move(bare, METRICS))
            offered.add(bare)
            for move in group:
                if move.name == bare:
                    continue
                offered.add(move.name)
                if move.name in self.a.also and move not in found:
                    refusal(move.name, self.failures.get((*self.base, move.name)))
            if not found and bare in self.a.also and bare not in self.base:
                reason = self.failures.get((*self.base, bare)) or self.failures.get((*self.base, group[0].name))
                refusal(bare, reason)
            moves.extend(found)
        for name in sorted(set(self.a.also) - offered):
            refusal(name, "This form needs a complete decoder rewrite." if not self.old else "This form is unavailable for timing.")
        if self.cache:
            self.timer.check_time()
            self.carrier.build()
            for names in self.cache:
                self.compress(names)
        return moves

    def compress(self, names):
        self.cache[names] = zlib.compress(self.carrier.front(self.cache[names]), 1)

    def ensure(self, names):
        if names not in self.cache:
            if names in self.failures or not self.prepare(names):
                raise Refused(self.failures[names])
            self.compress(names)

    def time(self, names):
        self.timer.check_time()
        path = os.path.abspath(self.a.old) if names is OLD else self.carrier.install(zlib.decompress(self.cache[names]))
        progress.step(f"timing {label(names)}")
        return self.timer(path)


def finish(a, old, winners, plans=None):
    if winners:
        need_runtime()
    for names in winners:
        say(f"Check {label(names)}.")
        args = candidate_args(a, names, a.new)
        printed = copy(args)
        with staging_directory(a.new, ".fast-check-") as (folder, install):
            args.new = str(Path(folder) / "result.litertlm")
            try:
                with head4.prepared(args) if args.original else nullcontext():
                    if args.change:
                        plan = plan_for(args.change.reference, args.form, a.path, a.runtime, head=True)
                    elif plans[names] is None:
                        plan = InPlace(a.old, "Only the edits in place were available.", args.form, path=a.path, runtime=a.runtime)
                    else:
                        plan = Cached(old, plans[names], a.path, a.runtime)
                    args.gpu = printed.gpu = (plan.needs_gpu or plan.gpu_only) and a.path == "webgpu"
                    section = (plan.plan if isinstance(plan, InPlace) else plan.old).section
                    args.keep_full = printed.keep_full = bool(precision.fact(section)) and not precision.requested(names)
                    again = command(printed)
                    report = plan.report()
                    if args.change:
                        report = args.change.describe(report)
                    if not report["changed"]:
                        raise Refused("The file would stay as it is.")
                    args.gpu_only = plan.gpu_only
                    report["input"] = dict(path=a.old, bytes=os.path.getsize(a.old), sha256=pack.digest_of(a.old))
                    if not a.write_and_test(args, plan, report):
                        raise Refused(report.get("why_not") or "The file did not pass all checks.")
            except (Refused, Unusable) as why:
                from .check_stopped import resource_issue

                if resource_issue(str(why)) or "not enough room" in str(why):
                    raise Unusable(str(why)) from None
                say(f"{label(names)}  refused at the final check  {why}")
                continue
            from . import coverage
            install(args.new)
            report["output"]["path"] = a.new
            if "test" in report:
                report["test"]["new"] = a.new
            coverage.finish(report, args, True)
            if a.json:
                save_report(a.json, report | {"exit": 0})
            say(f"Written and checked {a.new}.")
            say(f"To write it again with a free output name, run\n{again}")
            return 0
    if a.json:
        save_report(a.json, dict(exit=0, changed=False, rewrite="none", why_not="No new form was selected."))
    say("The file stays as it is. Nothing was written.")
    return 0


def run(a):
    if not a.old.endswith(".litertlm") or "://" in a.old:
        raise Unusable("Give a local .litertlm file as OLD.")
    check_names(a.new, a.json)
    if a.json:
        report_path(a.json, a.new)
    try:
        forms.wanted(a.runtime)
    except forms.LedgerError as why:
        raise Unusable(str(why)) from None
    if head4.FORM in a.also and not (a.checkpoint and os.path.isdir(a.checkpoint)):
        raise Unusable("--also head.int4 needs --original with a local checkpoint folder.")
    if a.checkpoint and head4.FORM not in a.also:
        raise Unusable("Use --original with --also head.int4.")
    deadline = math.inf if a.minutes is None else time.monotonic() + 60 * a.minutes
    try:
        say("Read and check the old file.")
        with tempfile.TemporaryDirectory(dir=Path(a.new).parent, prefix=".fast-pick-") as folder, ThreadPoolExecutor(a.threads) as pool:
            trials = Trials(a, folder, pool, deadline)
            try:
                moves = trials.candidates()
            except Expired:
                say("The time limit was reached before timing.")
                return finish(a, trials.old, [])
            if not trials.cache:
                say("No other graph is available for this decoder.")
                return finish(a, trials.old, [])
            search = Search(trials.base, moves, trials.time, a.prefer, tell=say, prepare=trials.ensure)
            winners = search.run()
            old, plans = trials.old, trials.plans
            del trials, search
        return finish(a, old, winners, plans)
    except BrokenPipeError:
        raise
    except OSError as why:
        raise Unusable(f"Could not finish picking ({why}).") from None

"""What can be done with a finished file. There are three answers, tried in this order:

whole     every layer is understood: the graph is written anew (rewrite.py)
in place  the layers are not known, but parts of the graphs can be edited while everything else is copied (inplace.py)
none      neither, and one sentence says why

Both kinds of plan have the same methods: report, words, output_bytes, write, compare, test. A test gives None when it did not get to its
end. `needs_gpu` says that a CPU can not show what the plan changes.
"""
from . import precision
from .check_stopped import NotFinished
from .container import Container, Table
from .errors import Refused
from .lists import each_once
from .pack import PAGE, oldest_runtime, write_sections
from .report import describe, in_words, model_type, tool, versions
from .rewrite import PRODUCTS, Rewrite, kinds
from .weight_map import by_content, opened, whole_map


def plan_for(where, switches=(), path=None, runtime=None):
    try:
        plan = Whole(where, switches, path, runtime)
    except Refused as why:
        in_place = [name.rpartition(":")[2] for name in switches]
        from .inplace import forms_in_place  # here and not above: a model that is understood does not need it

        if set(in_place) - forms_in_place():  # a form of the layers was asked for, and that needs the whole model
            raise
        try:
            return InPlace(where, str(why), in_place)
        except Refused as also:
            if set(in_place) - {precision.FORM}:  # what was asked for is the answer, and not why the graph is not written anew
                raise
            raise Refused(str(why) if str(why) == str(also) else f"{why} {also}") from None
    second_round = [f"prompt:{PRODUCTS}"]
    if not switches and not plan.is_fast and plan.prompts_have_products and plan.looks_like(second_round):  # this tool may have written the file
        other = Whole(where, second_round, path, runtime)
        return other if other.is_fast else plan
    return plan


class Whole(Rewrite):
    @property
    def prompts_have_products(self):
        return any(kinds(self.old.model, f"prefill_{n}")["odml.runtime_bmm"] for n in self.old.lengths)

    def report(self):
        return describe(self)

    def words(self, report, why=False):
        return in_words(report, why)

    def test(self, old, new, name, gpu, threads, report):
        """The checks with the released runtime. The file still has a name for the time being; in what is said it has the one that it will get."""
        from .check import test_report

        def named(text):
            return text.replace(str(new), str(name))

        result = test_report(old, new, gpu, threads, tell=lambda line: print(named(line), flush=True))
        report["test"] = result | {"new": str(name), "verdict": named(result["verdict"])}
        return result["passed"] if result["finished"] else None


class InPlace:
    def __init__(self, where, why, forms=()):
        from .inplace import plan_edits

        self.why, self.container, self.asked_for = why, Container(where), list(forms)
        self.plan = plan_edits(self.container, forms)
        self.needs_gpu = self.plan.needs_gpu
        self.oldest_runtime = oldest_runtime(self.container)
        self.hashes_checked = 0

    def report(self):
        plan, decode = self.plan, self.plan.operators.get("decode", {"before": 0, "after": 0})
        return {
            "tool": tool(),
            "versions": versions(),
            "model_type": model_type(self.container),
            "taken": False,
            "changed": True,
            "rewrite": "in_place",
            "why_not": None,
            "why_not_whole": self.why,
            "edits": plan.edits,
            "asked_for": self.asked_for,
            "warnings": [edit["warning"] for edit in plan.edits if "warning" in edit],
            "facts": plan.facts,
            "operators": decode,
            "operators_of_all_graphs": plan.operators,
            "in_place": plan.report,
            "meant_for": {"path": "any", "runtime": "any", "oldest_runtime": self.oldest_runtime},
            "needs": {"output_bytes": self.output_bytes()},
            "not_known": "the speed: time both files on your GPU",
        }

    def words(self, report, why=False):
        yield f"what      a model that this tool can not write anew: {self.why}"
        for edit in report["edits"]:
            yield f"in place  {edit['what']}"
        for name, count in report["operators_of_all_graphs"].items():
            if count["before"] != count["after"]:
                yield f"operators {count['before']} in {name}; in the new file {count['after']}"
        yield "the rest  is copied as it is, byte for byte"
        yield f"runtime   LiteRT-LM {report['meant_for']['oldest_runtime']} or later opens the new file"
        yield from (f"warning   {text}" for text in report["warnings"])
        yield from (f"fact      {text}" for text in report["facts"])

    def output_bytes(self):
        """The size of the new file, or a little more: an edit only takes away."""
        return self.container.source.size + PAGE

    def write(self, path):
        self.hashes_checked = self.container.check_hashes()
        parts = [(kind, notes, lambda data=data: data if isinstance(data, list) else [data]) for kind, notes, data in self.plan.sections]
        return write_sections(path, parts, self.container.system, self.container.version)

    def compare(self, path):
        """The proof on the finished file: the structure, every section and every number."""
        from .inplace import find_decoder

        container = Container(path)
        count = each_once(Table.root(container.source, find_decoder(container).begin))
        return {"same": True, "lists_in_a_place_of_their_own": count} | (self.plan.check(path) or {})

    def where(self, path):
        """The map of the weights in both files, for a program that wants to check them by itself."""
        from .inplace import find_decoder

        new, own = Container(path), self.plan.section
        entries = by_content(opened(self.container, own), opened(new, find_decoder(new)))
        return whole_map(self.container, new, entries, own)

    def test(self, old, new, name, gpu, threads, report):
        """The command `test` speaks of plain decoders. Here the released runtime runs both files, and on a CPU nothing at all may differ."""
        test = report["test"] = {"old": str(old), "new": str(name), "gpu": gpu, "checks": [], "passed": False}
        try:
            result = self.plan.run(new, threads)
            for line in ("states", "answers"):
                self._tell(line, result[line], test)
            if gpu:
                self._tell("gpu", self.plan.run_on_gpu(new, threads), test)
        except NotFinished as why:
            print(f"{'gpu' if test['checks'] else 'answers':9} STOPPED {why}")
            test |= {"finished": False, "verdict": str(why)}
            return None
        if answered_on_gpu(report):
            test["verdict"] = f"Passed on a CPU and on the GPU of this machine: {name} can take the place of {old}."
        else:
            place = "" if self.needs_gpu else f": {name} can take the place of {old} there"
            test["verdict"] = f"Passed on a CPU{place}. No GPU has run this file."
        print(test["verdict"])
        test["passed"] = True
        return True

    @staticmethod
    def _tell(name, line, test):
        print(f"{name:9} {'ok     ' if line['passed'] else 'not run'} {line['what']}", flush=True)
        test["checks"].append({"name": name, "sentence": line["what"]} | line)


def answered_on_gpu(report):
    """Whether a real GPU has run the new file in the test. A software driver that takes its place does not count."""
    return any(line.get("gpu") is True for line in report.get("test", {}).get("checks", []))


def low_scores(checks):
    """Where a GPU would take true scores of this model for hidden ones, as the test has found: its line "limits", else None."""
    return next((line for line in checks if line["name"] == "limits" and not line["passed"]), None)


def other_attention(line):
    """The names of the forms to take instead."""
    return sorted({f"{fault['part']}:{PRODUCTS}" for fault in line["faults"]})

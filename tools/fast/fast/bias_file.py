"""Change only ranking constants, even for decoders with no whole-graph rewrite."""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import bias_proof, precision
from .arguments import MESSAGES, STOPS
from .container import Container
from .errors import Refused
from .expert_bias import FORM
from .inplace import find_decoder
from .plans import CopySections, test_written
from .report import model_type, tool, versions
from .stop_list import StopList
from .weight_map import by_content, opened, whole_map


class Pieces:
    """Views of the original section with small runs of replacement bytes."""

    def __init__(self, source, section, patches):
        self.parts = []
        first = section.begin
        for (at, size), data in sorted(patches.items()):
            if not section.begin <= at < section.end:
                continue
            if at < first or at + size > section.end or len(data) != size:
                raise Refused("Check the storage of the expert bias.")
            self.parts.extend((source.read(first, at - first), data))
            first = at + size
        self.parts.append(source.read(first, section.end - first))
        self.size = section.end - section.begin

    def __len__(self):
        return self.size

    def __eq__(self, other):
        import numpy as np

        if len(other) != self.size:
            return False
        start = 0
        for part in self.parts:
            for at in range(0, len(part), 1 << 22):
                block = part[at:at + (1 << 22)]
                end = start + len(block)
                if not np.array_equal(np.frombuffer(block, "u1"), np.frombuffer(other[start:end], "u1")):
                    return False
                start = end
        return True


class BiasPlan(CopySections):
    schedule = None
    needs_gpu = False

    def __init__(self, container, target=None):
        self.section = section = find_decoder(container)
        self.model = model = opened(container, section)
        self.gpu_only = precision.gpu_only(section.items.get("backend_constraint"))
        self.patches = bias_proof.translations(model, target)
        replacements = {s: Pieces(container.source, s, self.patches) for s in container.sections
                        if any(s.begin <= at < s.end for at, _ in self.patches)}
        self.stops = StopList(container, only=(STOPS, MESSAGES))
        if self.stops.section:
            replacements[self.stops.section] = self.stops.packed
        super().__init__(container, replacements)

    def report(self):
        changed = bool(self.patches)
        return dict(tool=tool(), versions=versions(), taken=False, changed=changed, asked_for=[FORM],
                    model_type=model_type(self.container), graph_plan="in_place", rewrite="in_place" if changed else "none",
                    why_not=None if changed else "No expert ranking bias needs centring.",
                    needs=dict(output_bytes=self.output_bytes()), warnings=[]) | (self.stops.report() if changed else {})

    def words(self, report, why=False):
        yield "experts   Centre each ranking bias and keep the original operators and mixing weights."

    def compare(self, path):
        return super().compare(path) | {"centred_biases": len(self.patches)}

    def where(self, path):
        new = Container(path)
        entries = by_content(self.model, opened(new, find_decoder(new)))
        return whole_map(self.container, new, entries, self.section)

    def test(self, old, new, name, gpu, threads, report, *, no_gpu=False):
        return test_written(old, new, name, gpu, threads, report, no_gpu=no_gpu)


def aligned(old, new, compare):
    """Replay OLD with NEW's exact offsets. A rounded FP32 tie can otherwise change all later layers."""
    from .check_conditions import _open
    from .check_file import File

    plan = BiasPlan(Container(old.path), _open(new))
    with TemporaryDirectory() as folder:
        path = Path(folder) / "reference.litertlm"
        plan.write(path)
        plan.compare(path)
        yield from compare(File(path))

"""Count bytes before loading the checkpoint. Only one group has Adam state at a time."""
import os
from dataclasses import dataclass
from math import ceil, prod

from . import parallel
from .errors import Unusable

GB = 10**9
RESERVE = GB  # allocator, library workspaces and small tensors
SLICE = 32  # tokens whose two distributions are in memory together


@dataclass(frozen=True)
class Plan:
    groups: tuple
    checkpoint: bool
    device: int
    host: int
    disk: int
    parts: dict

    def tell(self):
        ends = ", ".join(f"{g.start + 1}–{g.stop}" for g in self.groups)
        print(f"layers    {ends}, {'recompute' if self.checkpoint else 'keep'} activations", flush=True)
        print(f"memory    device {self.device / GB:.2f} GB, computer {self.host / GB:.2f} GB, disk {self.disk / GB:.2f} GB", flush=True)
        print("training  " + ", ".join(f"{name} {n / GB:.3f} GB" for name, n in self.parts.items()), flush=True)


def free_memory():
    """Bytes of the computer's memory that a process can still take, 8 GB where the system does not say."""
    if (free := parallel.available()) is not None:  # Linux, where the pages that only hold read files count as free
        return free
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return 8 * GB


def sizes(matrices):
    """{name: (shape, block)} with each matrix once, under the name of the first layer that reads it."""
    found = {}
    for name, m in matrices.items():
        if name not in ("cos", "sin"):
            found.setdefault(m.identity, (name, (m.shape, m.block)))
    return dict(found.values())


def activations(c, length):
    """What one layer keeps of a piece for the way back, in bytes."""
    numbers = length * (12 * c.hidden + 8 * c.heads * c.head_dim + 6 * c.ffn + 3 * c.heads * length)
    if getattr(c, "linear_heads", 0):
        numbers += 8 * length * SLICE * 9 * c.linear_heads
    if getattr(c, "mamba_heads", 0):
        numbers += 3 * length * c.mamba_heads * c.state_size * c.mamba_width
    if getattr(c, "mixture", None):  # the places of an expert are not all taken
        numbers += 3 * length * c.mixture.chosen * (2 * c.hidden + 4 * c.mixture.width)
    return 4 * numbers


def choose(c, weights, length, count, size, device, room, batch=1, numbers=True):
    """`weights` as sizes() gives them. A table shared on disk may still need two copies in the proof. Host and device overlap on CPU and Mac."""
    own = 1 + max(int(name.partition(".")[0]) for name in weights if "." in name)
    layers, scales = [0] * own, [0] * own
    moment = maximum = vectors = fixed = experts = banks = widest = 0
    for name, (shape, block) in weights.items():
        layer = name.partition(".")[0]
        if ".expert_" in name:  # they rest, two in a byte; only a factor for each row learns
            if name.endswith("_codes"):
                experts += prod(shape)
                banks += prod(shape) // 2 + 16 * shape[0]
                widest = max(widest, prod(shape))
            else:
                banks += 4 * prod(shape)
        elif shape[0] == 1 or len(shape) == 1:
            vectors += prod(shape)
        elif layer.isdigit():
            i = int(layer)
            layers[i] += prod(shape)
            scales[i] += prod(shape) // (block or shape[1])
            maximum = max(maximum, prod(shape))
            moment += 4 * sum(shape)
        elif name not in ("embed", "head"):
            fixed += 4 * prod(shape)
    n, s, table = sum(layers), sum(scales), c.hidden * c.vocab
    width = 4 if device == "cpu" else 2
    scratch = RESERVE + 24 * maximum + 24 * vectors + fixed + 16 * widest  # all numbers of a layer's experts, and those of popular ones again
    scores = 24 * min(length, SLICE) * c.vocab
    layer = batch * activations(c, length)
    teacher = width * (n + experts + 2 * table) + layer + scores + RESERVE
    proof = n + banks + 4 * s + 8 * table + layer + scores + scratch
    cache = count * length * (c.hidden * width + 8)
    host = cache + 3 * size + width * table + 32 * maximum + RESERVE  # file, verifier mapping and patches
    each = 3 if numbers else 0  # the hidden numbers with their mean slope, instead of the bytes
    for number in range(1, own + 1):
        groups = tuple(range(i * own // number, (i + 1) * own // number) for i in range(number))
        state = n + banks + each * max(sum(layers[i] for i in g) for g in groups) + 4 * s + moment + 16 * vectors
        for again in (False, True)[bool(experts) :]:
            kept = layer * c.layers if not again else layer * 2 + c.layers * batch * length * c.hidden * 4
            parts = dict(numbers=state - moment - 16 * vectors, tables=3 * width * table, scores=scores, activations=kept, scratch=scratch + moment)
            peak = max(teacher, proof, sum(parts.values()))
            computer = host + (peak if device in ("cpu", "mps") else 0)
            if (computer if device in ("cpu", "mps") else peak) <= room:
                # Two generations during atomic save, room for the new file and the runtime's test copy.
                return Plan(groups, again, peak, computer, 2 * (state + size + 16 * 1024**2), parts)
    need = computer if device in ("cpu", "mps") else peak
    raise Unusable(f"Even one layer at a time needs about {ceil(need / 1e7) / 100:g} GB on {device}. Choose more room or a smaller model.")

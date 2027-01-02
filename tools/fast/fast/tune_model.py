"""The original and the numbers of the file, both in the plain decoder on a device."""
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from .optional_torch import no_grad, torch

if torch is not None:
    from torch.utils.checkpoint import checkpoint

from . import expert_inputs, read_hf, reference, short_questions, tensor_moe, tensor_reading, tensor_writing, tune_file, tune_joined
from .check_file import File
from .check_model import Numbers
from .errors import Refused, Unusable
from .expert_weights import Bank
from .stored import StoredRow
from .tune_plan import SLICE, free_memory
from .tune_steps import Matrix, Product, stored

LIMIT = .001  # largest logit difference in standard deviations


def prepare(device, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # CUDA reads it when it starts; without it no product can be repeated exactly
    if device == "cuda" and not torch.cuda.is_available() or device == "mps" and not torch.backends.mps.is_available():
        raise Unusable(f"PyTorch cannot use {device} on this machine.")
    torch.manual_seed(3)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        return torch.cuda.mem_get_info()[0]
    if device == "mps":
        return torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
    return free_memory()


def product_type(device):
    if device == "cpu":
        return torch.float32
    return torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16


def on_device(read, shape, dtype, device):
    """A matrix in runs of rows, so that its 32-bit numbers never fill the memory. read(start, count) gives them."""
    x = torch.empty(shape, dtype=dtype, device=device)
    for at in range(0, shape[0], 4096):
        n = min(4096, shape[0] - at)
        x[at : at + n].copy_(torch.from_numpy(np.ascontiguousarray(read(at, n))))
    return x


class Same:
    """Stands for the output matrix, so that the decoder hands on its last hidden state."""

    deferred = True
    times = staticmethod(lambda x: x)


class Fixed:
    def __init__(self, numbers):
        self.numbers = numbers

    def times(self, x):
        return torch.nn.functional.linear(x.to(self.numbers.dtype), self.numbers).to(x.dtype)


class Learned:
    def __init__(self, matrix):
        self.matrix = matrix

    def times(self, x):
        return Product.apply(x, self.matrix)


class Decoder:
    """What tensor_reading.forward() asks for. `original` describes the decoder; a matrix that two layers share is one object."""

    def __init__(self, config, rows, device, dtype):
        self.original, self.device, self.dtype = SimpleNamespace(config=config, vectors=rows), torch.device(device), dtype
        self.between_norm = "between_norm" if "between_norm" in rows else "norm"
        self.named = {"head": Same}

    def __call__(self, name):
        return self.named[name]

    def add_experts(self, bias, bank):
        """`bias` and `bank` give the vector and the matrices of a name. Gate, where there is one, up and down of a layer become one object."""
        c = self.original.config
        for layer in c.expert_layers:
            p = f"{layer}.expert_"
            parts = [bank(p + part) for part in expert_inputs.PARTS if part != "gate" or c.mixture.gate]
            self.named[f"{layer}.moe"] = tensor_moe.Experts(c, self.named[p + "router"], bias(layer) if c.mixture.bias else None, parts, self)

    def look_up(self, tokens):
        return self.table[tokens].float()

    def scores(self, h):
        c = self.original.config
        scores = h.to(self.head.dtype) @ self.head.T
        if c.head_bias:
            scores = scores + self.named["head_bias"]
        if c.head_bias or c.logit_cap:
            scores = scores.float() * c.logit_scale
        return c.logit_cap * torch.tanh(scores / c.logit_cap) if c.logit_cap else scores

    def hidden(self, tokens, recompute=False):
        h, layers = self.look_up(tokens), self.original.config.layers
        if not torch.is_grad_enabled():
            return tensor_reading.forward(self, h)
        h.requires_grad_()
        if not recompute:
            return tensor_reading.forward(self, h)
        for layer in range(layers):
            h = checkpoint(tensor_reading.forward, self, h, range(layer, layer + 1), use_reentrant=False)
        return tensor_reading.forward(self, h, range(layers, layers))


class Original(Decoder):
    def __init__(self, source, device, room=1 << 62):
        super().__init__(source.config, source.vectors, device, product_type(device))
        self.room, made = room, {}  # the weights of a second pass are the same ones

        def numbers(w):
            if id(w) not in made:
                made[id(w)] = on_device(w.rows, w.shape, self.dtype, device)
            return made[id(w)]

        self.table, self.head = numbers(source.weights["embed"]), numbers(source.weights["head"])
        banks = {name: w for name, w in source.weights.items() if isinstance(w, Bank)}
        self.named |= {name: Fixed(numbers(w)) for name, w in source.weights.items() if name not in ("embed", "head", *banks)}
        for name, w in source.vectors.items():
            self.named[name] = torch.from_numpy(np.frombuffer(w.codes(0, 1), "<f4").copy()).to(device)
        if banks:
            self.add_experts(lambda layer: torch.from_numpy(np.array(expert_inputs.correction(source, layer))).to(device),
                             lambda name: tensor_moe.Whole(tensor_moe.numbers_of(banks[name], self.dtype, device)))

    def written(self, front, length, count):
        """Sample from the opening of a user's turn, as if no reply ended."""
        if count and not 0 < len(front) < length:
            raise Refused("The opening of a user turn does not fit in a training piece.")
        return [text for text, _ in tensor_writing.replies(self, [front] * count, length - len(front), sample=True)]

    def answered(self, prompts, stops, most=short_questions.LENGTH, sample=False):
        """Each prompt with the likeliest reply behind it, when that reply ends in time; or with a sampled one, as far as it goes."""
        return [text for text, ended in tensor_writing.replies(self, prompts, most, stops, sample) if ended or sample]

    @no_grad
    def targets(self, pieces, together=1):
        """Keep one last hidden state a token in main memory."""
        parts = (torch.tensor(pieces[i : i + together], device=self.device) for i in range(0, len(pieces), together))
        return [h for x in parts for h in self.hidden(x).to(self.dtype).cpu()]

    def rest(self):
        """Only the output matrix and its bias are needed behind the targets."""
        self.named = {k: v for k, v in self.named.items() if k in ("head", "head_bias")}
        self.table = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def row_scales(bank):
    """The scales of all experts of a layer with the factors of their rows."""
    return stored(bank.scales * bank.gain.exp()[..., None])


class Student(Decoder):
    """The token table, the output matrix and the routers rest. Of the experts only the scales learn, by a factor a row. `head` of the original stays
    with it for the scores that it learns from."""

    def __init__(self, old, teacher):
        super().__init__(tune_file.settings(old, teacher.original), old.matrices, teacher.device, torch.float32)
        self.old, self.products, self.aim, self.recompute = old, teacher.dtype, teacher.scores, False
        self.parts, self.norms, self.banks, names = {}, {}, {}, {}
        for name, m in old.matrices.items():
            if name in ("embed", "head") or ".expert_" in name and not name.endswith("_router"):
                continue
            if name in ("cos", "sin"):
                self.named[name] = m.tensor.values()
            else:
                names.setdefault(m.identity if hasattr(m, "identity") else name, []).append(name)
        self.names = {own[0]: own for own in names.values()}
        for name, own in self.names.items():
            m = old.matrices[name]
            if m.shape[0] == 1 and not name.endswith(".shared_gate"):
                made = torch.from_numpy((m.floats() if hasattr(m, "floats") else tune_file.values(m)).copy()).to(self.device)
                if tune_file.learns(name, m):
                    self.norms[name] = made
            elif tune_file.learns(name, m):
                self.parts[name] = Matrix(None, None, m.block, len(own))
                made = Learned(self.parts[name])
            else:
                made = Fixed(self.stored(name))
            self.named |= dict.fromkeys(own, made)
        self.table = self.stored("embed")
        same = old.matrices["embed"].identity == old.matrices["head"].identity
        self.head = self.table if same else self.stored("head")
        if self.original.config.mixture:
            self.add_experts(lambda layer: torch.from_numpy(old.matrices[f"{layer}.expert_bias"].tensor.values().astype("f4").ravel()).to(self.device), self.packed)
        self.load()

    def packed(self, name):
        real = self.original.config.mixture.experts
        matrices = self.old.matrices
        bank = self.banks[name] = tensor_moe.tables_of(matrices[name + "_codes"], matrices[name + "_scales"], self.device, real)
        return bank

    def free(self):
        """What PyTorch itself finds the slopes of: the norms, and the logarithm of a factor for each row of an expert."""
        return self.norms | {name: bank.gain for name, bank in self.banks.items()}

    def stored(self, name):
        from .reading import numbers_of

        m = self.old.matrices[name]
        return on_device(lambda at, n: numbers_of(m, at, n), m.shape, self.dtype, self.device)

    @no_grad
    def load(self):
        for name, matrix in self.parts.items():
            m = self.old.matrices[name]
            matrix.state = dict(codes=torch.from_numpy(tune_file.codes(m)).to(self.device), scales=torch.from_numpy(tune_file.values(m).copy()).to(self.device).float())
            matrix.move = None
        for name, x in self.norms.items():
            x.requires_grad_(False).copy_(torch.from_numpy(tune_file.values(self.old.matrices[name]).copy()))
        for bank in self.banks.values():
            bank.gain.requires_grad_(False).zero_()
        self.moments = {}

    def ready(self, recompute):
        """After the proof in 32 bits, the products take the numbers of the device."""
        self.recompute, self.dtype = recompute, self.products
        same = self.head is self.table
        self.table = self.table.to(self.dtype)
        self.head = self.table if same else self.head.to(self.dtype)
        for part in {id(x): x for x in self.named.values() if isinstance(x, Fixed)}.values():
            part.numbers = part.numbers.to(self.dtype)
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            joined = tune_joined.compiled(self.device)
            for m in self.parts.values():
                m.joined, m.products = joined, self.dtype

    def layers_of(self, name):
        return {int(n.partition(".")[0]) if "." in n else self.old.config.layers - 1 for n in self.names.get(name, [name])}

    @no_grad
    def begin(self, source, group, start, numbers=True):
        """The layers of `group` learn: their factors and norms, and with `numbers` their whole numbers from the original's weights on."""
        for name, matrix in self.parts.items():
            if self.layers_of(name) & set(group):
                weight = source.weights[name]
                matrix.begin(on_device(weight.rows, weight.shape, torch.float32, self.device) if numbers else None, start)
        self.moments = {name: (torch.zeros_like(p), torch.zeros_like(p), p.abs().mean() if name in self.norms else torch.ones_like(p[0, 0]))
                        for name, p in self.free().items() if self.layers_of(name) & set(group)}

    @no_grad
    def finish(self):
        """From here on the numbers are those that the file will hold, so what is measured behind a training is the file."""
        for matrix in self.parts.values():
            if "gain" in matrix.state:
                matrix.finish()
        for bank in self.banks.values():
            bank.scales = row_scales(bank)
            bank.gain.requires_grad_(False).zero_()
        self.moments = {}

    def changes(self):
        """{name: (codes, scales)} as the file holds them, for every layer that reads a matrix."""
        result, moved, total = {}, 0, 0
        for name, matrix in self.parts.items():
            m = self.old.matrices[name]
            codes = matrix.whole().to(torch.int8).cpu().numpy()
            scale = matrix.scale().cpu().numpy().astype(tune_file.values(m).dtype)
            if not np.isfinite(scale).all() or not (scale > 0).all():
                raise Refused(f"The trained scales of {name} must be finite and positive.")
            result |= dict.fromkeys(self.names[name], (tune_file.packed(codes), scale.tobytes()))
            moved += np.count_nonzero(codes != tune_file.codes(m))
            total += codes.size
        for name, p in self.norms.items():
            result |= dict.fromkeys(self.names[name], (p.detach().cpu().numpy().tobytes(), b""))
        for name, bank in self.banks.items():
            scale = row_scales(bank).half().transpose(0, 1).contiguous().cpu().numpy()
            if not np.isfinite(scale).all():
                raise Refused(f"The trained scales of {name} do not fit in 16 bits.")
            table = self.old.matrices[name + "_scales"].tensor
            if table.shape[1] != scale.shape[1]:
                full = table.values().copy()
                full[:, :scale.shape[1], 0] = scale
                scale = full
            result[name + "_scales"] = scale.astype("<f2").tobytes(), b""
        print(f"codes     {moved:,} of {total:,} changed ({moved / total:.3%})", flush=True)
        return result

    def distance(self, pieces, targets, move=None):
        """KL a token over pieces of one length, and its exact score derivative in small slices. No vocabulary-sized graph survives the slice."""
        for name, p in self.free().items():
            p.requires_grad_(bool(move and name in self.moments))
        if move:
            t, rate, gain_rate = move
            numbers = torch.tensor([1 - .9**t, 1 - .99**t, rate, gain_rate], device=self.device).unbind()
        for m in self.parts.values():
            m.move = (*move, numbers) if move and "gain" in m.state else None
        with torch.set_grad_enabled(bool(move)):
            h = self.hidden(torch.tensor(pieces, device=self.device), self.recompute).flatten(0, 1)
        with torch.no_grad():
            back = torch.empty_like(h) if move else None
            loss, target, count = 0., torch.cat(targets).to(self.device), len(h)
            for i in range(0, count, SLICE):
                j = slice(i, i + SLICE)
                a = self.aim(target[j]).float().log_softmax(-1)
                scores = self.scores(h[j]).float()
                b = scores.log_softmax(-1)
                chance = a.exp()
                loss += (chance * (a - b)).sum()
                del a
                if move:
                    delta = b.exp() - chance
                    c = self.original.config
                    if c.logit_cap:
                        delta *= 1 - (scores / c.logit_cap).square()
                    if c.head_bias or c.logit_cap:
                        delta *= c.logit_scale
                    back[j] = (delta.to(self.head.dtype) @ self.head).float() / count
                    del delta
                del scores, b, chance
        if move:
            h.backward(back)
            self.bend(*move)
        return loss.item() / count

    @no_grad
    def bend(self, t, rate, gain_rate):
        loose = self.free()
        for name, (a, v, scale) in self.moments.items():
            p = loose[name]
            a.lerp_(p.grad, .1)
            v.mul_(.99).addcmul_(p.grad, p.grad, value=.01)
            p.addcdiv_(a * scale, (v / (1 - .99**t)).sqrt_().add_(1e-30), value=-gain_rate / (1 - .9**t))
            p.grad = None


@no_grad
def prove(student, tokens, threads):
    """The scores on the device beside those of the same decoder in numpy, which reads the file by itself."""
    old, n, c = student.old, len(tokens), student.original.config
    layout = read_hf.Original("", c, {k: v for k, v in old.matrices.items() if not isinstance(v, StoredRow)}, old.matrices, [], None)
    positions = np.arange(n)
    empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")
    with ThreadPoolExecutor(threads) as pool, np.errstate(over="ignore"):
        numbers = Numbers(File(old.container.source.name), layout, pool, positions, cpu=False)

        def weight(name):
            return old.matrices[name].tensor.values() if name in ("cos", "sin") else numbers(name)

        for scores in reference.decoder(c, weight, numbers.vectors(np.asarray(tokens)), positions, positions, np.tri(n, dtype="?"),
                                        lambda layer, q: empty.copy(), lambda layer: empty.copy(), attention=np.float32, in_32_bits=True,
                                        history=reference.before_a_text(c), between_norm=student.between_norm):
            pass
    mine = student.scores(student.hidden(torch.tensor([tokens], device=student.device))[0]).float().cpu().numpy()
    distance = np.max(np.abs(mine - scores)) / max(np.std(scores), 1e-8)
    print(f"proof     {n} tokens, largest logit difference {distance:.3g} standard deviations (limit {LIMIT})", flush=True)
    return distance <= LIMIT

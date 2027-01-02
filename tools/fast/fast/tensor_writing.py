"""The original writes on a device: many texts at once, each with what it left behind in every layer. Any decoder of reference.py."""
import numpy as np
from .optional_torch import no_grad, torch

from . import progress
from .reference import before_a_text, decoder

NUCLEUS, MOST = .98, 4096  # the part of the chances that a sample is drawn from, and the most tokens that may hold it
ALONE = 32  # prompts of one length that are read together in a memory of their own, beside the memory of all texts


def parts(state):
    return state if isinstance(state, tuple) else (state,)


class Memory:
    """Keys and values, and the states of the layers without attention, for texts of one length. `first`: the position of its first place."""

    def __init__(self, model, texts, length, first=0):
        c = self.c = model.original.config
        self.model, self.end, self.first, self.shape = model, 0, first, (texts, c.kv_heads, length, c.head_dim)
        self.keys, self.values, before = {}, {}, before_a_text(c)
        batch = lambda x: torch.zeros((texts, *x.shape), device=model.device)
        self.states = {i: tuple(map(batch, x)) if isinstance(x := before(i), tuple) else batch(x) for i in getattr(c, "conv_layers", ())}

    def keep(self, layer, found, start):
        if layer in self.states:
            old = self.states[layer]
            rows = old[0] if isinstance(old, tuple) else old
            new = (found[0] if isinstance(found, tuple) else found)[:, -rows.shape[1] :].clone()
            self.states[layer] = (new, found[2]) if isinstance(old, tuple) else new
            found = found[3] if isinstance(found, tuple) and len(found) == 4 else ()
        for bank, x in zip((self.keys, self.values), found):
            self.of(bank, layer)[:, :, start : self.end] = x

    def of(self, bank, layer):
        if layer not in bank:
            bank[layer] = torch.zeros(self.shape, dtype=self.model.dtype, device=self.model.device)  # a hidden place counts zero times, but not when it is no number
        return bank[layer]

    def put(self, rows, other):
        """Texts that were read alone move into these rows."""
        for bank, theirs in ((self.keys, other.keys), (self.values, other.values)):
            for layer, x in theirs.items():
                self.of(bank, layer)[rows, :, other.first : other.first + other.end] = x
        for layer, x in other.states.items():
            for mine, theirs in zip(parts(self.states[layer]), parts(x)):
                mine[rows] = theirs.to(mine.dtype)
        self.end = max(self.end, other.first + other.end)

    def read(self, h, own=None):
        """[texts, tokens, hidden] become the last hidden state of each text. `own` says which places hold a token of the text and not a filling."""
        start, self.end = self.end, self.end + h.shape[1]
        places, stand = np.arange(start, self.end), np.arange(self.end)
        allowed = torch.as_tensor(stand <= places[:, None], device=h.device)
        if own is not None:  # a filling sees itself, because a row that sees nothing has no softmax
            allowed = allowed & own[:, None, None, : self.end] | torch.as_tensor(stand == places[:, None], device=h.device)
        keys, values = (lambda layer, *_, bank=bank: bank[layer][:, :, : self.end].to(h.dtype) for bank in (self.keys, self.values))
        steps = decoder(self.c, self.model, h, places + self.first, places, allowed, keys, values, history=self.states.get, last_only=True,
                        stand=stand + self.first, between_norm=self.model.between_norm, stored=False)
        for layer, found in zip(range(self.c.layers), steps):
            self.keep(layer, found, start)
        return next(steps)[:, -1]


def draw(scores, sample):
    if not sample:
        return scores.argmax(-1)
    chances, tokens = scores.float().softmax(-1).topk(min(MOST, scores.shape[-1]))
    chances = chances * (chances.cumsum(-1) - chances < NUCLEUS)
    return tokens.gather(1, torch.multinomial(chances, 1))[:, 0]


def together(model, length):
    """So many texts at once: what three quarters of a card's free memory hold, or of what --room leaves, 256 at most."""
    if model.device.type != "cuda":
        return 4 if model.device.type == "cpu" else 64
    c = model.original.config
    before, others = before_a_text(c), getattr(c, "conv_layers", ())
    states = sum(4 * part.size for i in others for part in parts(before(i)))
    one = 2 * model.dtype.itemsize * (c.layers - len(others)) * c.kv_heads * c.head_dim * length + 48 * c.vocab + 9 * states // 8
    taken = torch.cuda.memory_allocated()
    free = min(torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved(), model.room) - taken
    return int(max(16, min(256, free * 3 // 4 // one)))  # --room can have a fraction


def opened(model, memory, prompts, n):
    """Read the prompts, which end at place n, and give the last hidden state of each and the places that hold its tokens."""
    device = model.device
    own = torch.arange(memory.shape[2], device=device) >= torch.tensor([[n - len(p)] for p in prompts], device=device)
    if len(lengths := sorted({len(p) for p in prompts})) == 1:
        return memory.read(model.look_up(torch.tensor(prompts, device=device))), None
    if not getattr(model.original.config, "conv_layers", ()):
        return memory.read(model.look_up(torch.tensor([[0] * (n - len(p)) + p for p in prompts], device=device)), own), own
    last = None
    for length in lengths:  # a state without attention would read a filling: only texts of one length are read together
        same = [i for i, p in enumerate(prompts) if len(p) == length]
        for rows in (same[i : i + ALONE] for i in range(0, len(same), ALONE)):
            alone = Memory(model, len(rows), length, n - length)
            found = alone.read(model.look_up(torch.tensor([prompts[i] for i in rows], device=device)))
            last = found.new_empty(len(prompts), found.shape[1]) if last is None else last
            last[rows] = found
            memory.put(rows, alone)
            del alone
    return last, own


@no_grad
def replies(model, prompts, most, ends=(), sample=False):
    """[(prompt and reply, whether it ended)], up to `most` tokens behind each prompt. A sample is another one on every run of a card."""
    found, order = {}, sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    size = together(model, most + max(map(len, prompts), default=0))
    stops = torch.tensor(sorted(ends), device=model.device, dtype=torch.long)
    known = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(known and not sample)  # sampling adds up chances, and CUDA has no repeatable form of that sum
    while order:
        progress.place(len(found) + 1, len(prompts), "text")
        count = min(size, len(order))
        if model.original.config.learned_positions:
            while len(prompts[order[count - 1]]) != len(prompts[order[0]]):
                count -= 1
        part, order = order[:count], order[count:]
        n = max(len(prompts[i]) for i in part)
        memory, tokens = Memory(model, len(part), n + most), []
        last, own = opened(model, memory, [prompts[i] for i in part], n)
        done = torch.zeros(len(part), dtype=torch.bool, device=model.device)
        for step in range(most):
            tokens.append(draw(model.scores(last), sample))
            done |= torch.isin(tokens[-1], stops)
            if step + 1 == most or step % 16 == 15 and done.all():
                break
            last = memory.read(model.look_up(tokens[-1][:, None]), own)
        for i, reply in zip(part, torch.stack(tokens, 1).tolist()):
            end = next((k for k, token in enumerate(reply) if token in ends), None)
            found[i] = prompts[i] + (reply if end is None else reply[: end + 1]), end is not None
        del memory
    torch.use_deterministic_algorithms(known)
    return [found[i] for i in range(len(prompts))]

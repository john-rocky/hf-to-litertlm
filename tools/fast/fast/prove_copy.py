"""Read back both digits and check every draft against an ordinary backward scan."""
import numpy as np


def expected(tokens, count):
    for n in (3, 2, 1):
        for end in range(len(tokens) - 1, n - 1, -1):
            if tokens[end - n:end] == tokens[-n:]:
                return np.resize(tokens[end:], count)
    return np.zeros(count, dtype=int)


def digits(tokens):
    return np.stack(divmod(np.asarray(tokens), 512), axis=1)


def compare(passes, name, at, end, out):
    tokens = passes.tokens[:end]
    cache = out[f"kv_cache_k_{passes.c.layers}"].reshape(-1, 4)
    passes.same("The token digits", name, at, cache[:end, :2], digits(tokens))
    if name == "verify":
        bonus = int(passes.reply.scores[end - 1].argmax())
        passes.words(at, out, expected(tokens + [bonus], passes.drafts))


def boundary(signature, c, at, tokens, live, inputs, wanted, previous=None):
    """Put a known continuation near the end and an equally good one in unused slots."""
    scores = wanted["logits"].reshape(live, c.vocab)
    choices = scores.argmax(axis=1)
    right = next((i for i in range(live - 1) if choices[i] != tokens[i + 1]), live - 1)
    bonus = int(choices[right])
    key = f"kv_cache_k_{c.layers}"
    port = signature.inputs[key]
    history = np.full(port.shape[2], bonus, dtype=int)
    history[:at] = np.arange(at) % c.vocab
    history[1:4] = history[at - 1], tokens[0], bonus
    if at + len(tokens) + 4 < c.cache:
        history[-4:] = [history[at - 1], tokens[0], bonus, (bonus + 1) % c.vocab]
    if previous is not None:
        history = previous
    inputs[port] = np.pad(digits(history), ((0, 0), (0, 2))).astype("f8").reshape(port.shape)
    wanted[key] = np.pad(digits(tokens[:live]), ((0, 0), (0, 2)))[None]
    wanted[f"kv_cache_v_{c.layers}"] = np.zeros((1, live, 4))
    found = expected(history[:at].tolist() + tokens[:right + 1].tolist() + [bonus], len(tokens) - 1)
    rows = np.zeros((live, signature.outputs["activations"].shape[-1]))
    rows[:, :2 * len(found)] = np.stack(divmod(found, 512), axis=1).reshape(-1)
    wanted["activations"] = rows
    history[at:at + len(tokens)] = tokens
    return history

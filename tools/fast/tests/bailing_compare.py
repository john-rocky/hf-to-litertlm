"""Small Bailing checkpoints and cached graph execution for the Bailing and Kimi tests."""
import numpy as np

PROMPTS = [[5], [3, 8, 12, 7, 58, 73, 99], [(j * j + 13*j + 23) % 128 for j in range(35)],
           [(j * 31 + 3) % 128 for j in range(69)], [(j * 17 + 57) % 128 for j in range(17)]]


def prepare(folder):
    from test_original import tensors, write_original
    weights = tensors("bailing_hybrid")
    for name, w in weights.items():
        if name.endswith("e_score_correction_bias"):
            w[:] = [.09, -.07, .021, .05, -.13, .04, -.035, .017]
        elif name.endswith("dt_bias"):
            w[:] = np.linspace(-1.4, .55, len(w))
        elif name.endswith("A_log"):
            w[:] = [-.5, -.2, .3, .6]
        elif w.ndim >= 2 and "conv1d" not in name:
            w *= .55
    write_original(folder, "bailing_hybrid", weights, pad_token_id=1)
    np.savez(folder / "original.npz", **weights)


def rounded(folder, bits):
    from held import with_numbers_of
    return with_numbers_of(folder, folder / f"{bits}.litertlm")


def blocks(n):
    if n == 35:
        return [7, 11, 16, 1]  # Start a new prompt twice after a partially filled block.
    full, extra = divmod(n - 1, 16)
    return [16] * full + ([extra] if extra else []) + [1]


def programs(graph):
    from fast.check_logits import Program

    class Small(Program):
        # Only this tiny graph fits in memory with all its interpreters at once.
        def __init__(self, *args):
            super().__init__(*args)
            self.runners = {}

        def run(self, d, values, threads):
            self.ready = self.runners.get(d, (None, None))
            result = super().run(d, values, threads)
            self.runners[d] = self.ready
            return result

    return {s: Small(graph, s) for s in graph.signatures}


def scores(programs, ids, chunks):
    from fast.check_logits import Text, Question, ask, _keep_rows
    text, pos, result = Text(np.array(ids)), 0, []
    for length in chunks:
        prog = programs["decode" if length == 1 else "prefill_16"]
        q = Question(prog, pos, prog.count, writes=True, filled=length)
        ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        if length == 1:
            result.append(q.answers["logits"])
        pos += length
    return np.array(result)

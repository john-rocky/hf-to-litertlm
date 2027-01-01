"""Quantized Flint fixtures and cached graph execution."""
import numpy as np

IDS = [(7 * i * i + 3 * i + 5) % 128 for i in range(65)]
LONG = np.random.default_rng(25).integers(0, 128, 529).tolist()


def grid(bits):
    """Random matrices that already lie on the file's quantization grid."""
    from test_original import tensors

    data = tensors("flint")
    rng = np.random.default_rng(42)
    for key, x in data.items():
        if x.ndim == 1:
            continue
        fine = bits == 8 or key.endswith(("embed_tokens.weight", ".mlp.gate.weight"))
        maximum, scale = (127, 1 / 1024) if fine else (7, 1 / 64)
        rows = x.reshape(-1, x.shape[-1] if fine else 32)
        rows[:] = rng.integers(-maximum, maximum + 1, rows.shape)
        rows[:, 0] = rng.choice([-maximum, maximum], len(rows))
        rows *= scale
    return data


def graph_scores(file, pieces, tokens=IDS):
    """Run each signature with the preceding call's output cache, without replacing router inputs."""
    from fast.check_logits import Question, Text, ask
    from fast.check_run import Program

    text, results, pos = Text(np.asarray(tokens)), [], 0

    def save(question, name, before, after):
        text.cache[name] = after[:len(tokens)].copy()

    programs = {n: Program(file.decoder, "decode" if n == 1 else f"prefill_{n}") for n in set(pieces)}
    for count in pieces:
        question = Question(programs[count], pos, count, writes=True)
        ask([question], text, 1, save)
        pos += count
        if count == 1:
            results.append(question.answers["logits"])
    return np.stack(results)

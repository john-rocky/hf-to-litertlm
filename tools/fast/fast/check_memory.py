"""Which checks can open the finished decoder, and which only need its text settings."""
import hashlib
import math
from contextlib import contextmanager

from google.protobuf.message import DecodeError

from . import metadata, parallel, progress
from .check_stopped import not_finished
from .container import Container
from .errors import Refused
from .names import test_command
from .report import FOR_TEST

# The runtime can read a smaller file from the disk again for each token, which is slow and ends.
# These checks go through all weights some hundred times.
LARGE = 8_000_000_000
ABOUT, TOKENS, EXECUTOR = "LlmMetadataProto", "HF_Tokenizer_Zlib", "ExecutorMetadataProto"


def shortage(file):
    """Allow for a resident file, the runtime and two sets of states (e.g. a cloned session)."""
    free = parallel.available()
    if free is None or len(file.bytes) < LARGE:
        return
    graph = file.decoder
    inputs = graph.ports("decode")[0]
    tensors = graph.subgraph("decode").tensors
    state = sum(math.prod(map(int, tensors[i].shape)) * 4 for name, i in inputs.items() if name.startswith("kv_cache"))
    need = len(file.bytes) + FOR_TEST + 2 * state
    if need > free:
        return {"available_bytes": free, "runtime_bytes": need}


def stopped(space, folder, path, what, gpu=False):
    retry = test_command(folder, path, gpu=gpu) if path is not None else "the same command"
    text = (f"With {space['available_bytes']:,} bytes free the runtime did not try {what} on the full file"
            f" — run {retry} on a larger computer with at least {space['runtime_bytes']:,} bytes free.")
    line = not_finished(text, again=False)
    return line._replace(details=line.details | space | {"retry": retry})


def with_example(line, path):
    from .next_steps import quoted

    if path is None:
        return line
    retry = line.details["retry"]
    command = f"{retry} --example {quoted(path)}"
    return line._replace(sentence=line.sentence.replace(retry, command), details=line.details | {"retry": command})


class WrongSettings(Refused):
    """A failure of the prompt check, independent of the graph."""


def sections(path):
    """Only these small sections. In particular do not hash or copy the decoder."""
    box = Container(path)
    found = {}
    for part in box.sections:
        if part.kind not in (ABOUT, TOKENS, EXECUTOR):
            if "Tokenizer" in part.kind:
                raise WrongSettings("The finished file has an unexpected tokenizer.")
            continue
        if part.kind in found:
            raise WrongSettings(f"The file repeats {part.kind}.")
        data = bytes(box.data(part))
        digest = part.items.get("sha256")
        if part.duplicate_hash or digest is not None and hashlib.sha256(data).hexdigest() != str(digest).lower():
            raise WrongSettings(f"The stored {part.kind} differs from its hash.")
        found[part.kind] = ({k: v for k, v in part.items.items() if k != "sha256"}, data)
    for kind in (ABOUT, TOKENS):
        if kind not in found:
            raise WrongSettings(f"The file lacks {kind}.")
    return found


@contextmanager
def text_model(path, config, expected, small):
    """Use the written bytes, even when the writer's intended settings are available for comparison."""
    from .check_template import small_config, small_model

    if not small and expected is None:
        yield path
        return
    stored = sections(path)
    if expected is not None:
        for kind, data in expected.items():
            if kind not in stored or stored[kind][1] != data:
                raise WrongSettings(f"The finished {kind} differs from the settings chosen for this model.")
    if not small:
        yield path
        return

    # Only the state ports describe the replacement graph. Keep the history policy of the file.
    if EXECUTOR in stored:
        items, raw = stored[EXECUTOR]
        try:
            executor = metadata.ExecutorMetadata.FromString(raw)
        except DecodeError:
            raise WrongSettings("The file's executor settings cannot be read.") from None
        states = executor.llm_executor_metadata.state_buffers
        del states[:]
        states.extend(metadata.caches(small_config(config.vocab, config.cache)).llm_executor_metadata.state_buffers)
        stored[EXECUTOR] = items, executor.SerializeToString(deterministic=True)
    parts = [(kind, notes, data) for kind, (notes, data) in stored.items()]
    with small_model(None, config, None, sections=parts) as stand_in:
        copied = sections(stand_in)
        if copied != stored:
            raise WrongSettings("The one-layer model does not have the finished file's text settings and tokenizer.")
        yield stand_in


def plain(line, prompts=False):
    if line.details.get("status") == "not run" or not line.details.get("finished", True):
        return line
    if not line.details.get("shown", True) and "status" not in line.details:
        return line._replace(passed=None, details=line.details | {"status": "not run"})
    note = "On a one-layer model with the file's text settings" if prompts else "With the plain decoder reading the weights layer by layer"
    return line._replace(sentence=f"{note}, {line.sentence}", details=line.details | {"reader": "one-layer" if prompts else "plain"})


def estimate(original, threads, tokens, what, *, products=False):
    """Order of magnitude for two readers on a CPU. Count only the experts chosen per token."""
    from .check_products import ENOUGH

    m = original.config.mixture
    work = 0
    for name, matrix in original.weights.items():
        if name == "embed":
            continue
        used = tokens
        if m and name.endswith((".expert_gate", ".expert_up", ".expert_down")):
            used *= m.chosen / m.experts
        # Products compares the original, the stored rows and plain rounding,
        # adding extra inputs for rarely chosen experts.
        visits = used + (3 * max(used, min(ENOUGH, tokens)) if products else used)
        work += math.prod(matrix.shape) * visits
    return estimate_time(work, threads, tokens, what)


def estimate_time(work, threads, tokens, what):
    # Two operations per multiply-add. Assume 10 GFLOP/s per worker, with no disk stalls.
    seconds = 2 * work / (threads * 1e10)
    if seconds > 600:
        progress.say(f"estimate  {what} may take about {progress.in_words(seconds)} for {tokens:,} tokens per reader on this CPU, plus disk reads")
    return seconds


def thread_split(old, new, threads, no_gpu):
    opens = int(not no_gpu)
    if threads < 2 + opens or (free := parallel.available()) is None:
        return None
    if free >= (8 << 30) + 12 * max(len(old.bytes), len(new.bytes)):
        cpu = max(1, threads // 4)
        return threads - opens - cpu, opens, cpu

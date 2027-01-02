"""Take layer matrices from a model file. The new graph decides how to join their rows."""
import json
import re
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from . import blocks, chat_template, line_ends, metadata, pack, progress, spread
from .check_expert_weights import ROW_LIMIT
from .check_rounding import FURTHER, HALF, text_ratios
from .check_template import sample_options, tokens_of
from .container import Container
from .errors import Refused, Unusable
from .expert_weights import Bank
from .layers_tables import take_tables
from .quantize import LEAST_BLOCK_SCALE, signed_codes
from .read_lm import read
from .stored import FirstRows
from .text_inputs import in_pieces, most_pieces, sample_talks

KEYS = "--device", "--bits", "--rounding", "--spread", "--scales", "--text", "--loops"
FIRST_TEXT = "5c289140ba26"  # the sample text of the versions that wrote no note about it


def choices(words):
    """The layer settings as origin.of_a_model writes them, including the fallback for an unnamed set of loops."""
    if "(layers on " in words:
        raise Refused("The layers and output were rounded on different devices, so build without --layers-from.")
    if not words.startswith("model "):
        raise Refused("--layers-from needs a file written by the model command.")
    words = re.sub(r"\(on ([^)]+)\)", r"--loops on-\1", words)
    words = re.sub(r"FILE \(sha256 ([0-9a-f]{64})\)", r"\1", words)
    words = re.sub(r"\(sample text, sha256 ([0-9a-f]{12})\)", r"--text sample-\1", words)
    if "(sample text" in words:
        raise Refused("The made_with note of --layers-from does not name its sample text in a form that this version reads.")
    parts = words.split()
    found = {}
    for key in (*KEYS, "--output-scales"):
        if key in parts:
            i = parts.index(key)
            if parts.count(key) != 1 or key != "--spread" and (i + 1 == len(parts) or parts[i + 1].startswith("--")):
                raise Refused(f"The made_with note of --layers-from has no clear value for {key}.")
            found[key] = True if key == "--spread" else parts[i + 1]
    if found.get("--rounding") == "text":
        found.setdefault("--text", f"sample-{FIRST_TEXT}")
    return found


def device_of(path):
    """The device in the note of an older file. check_origin says what is wrong with a note that cannot be read."""
    try:
        return choices(str(Container(path).system.get("made_with", ""))).get("--device")
    except Refused:
        return None


def check_origin(notes, wanted):
    if notes.get("model_tuned") or str(notes.get("made_with", "")).startswith("tune "):
        raise Refused("--layers-from cannot copy trained matrices without their learned norms. Take the file before tuning.")
    if pack.GRAPH in notes:
        raise Refused("`file` has changed the file for --layers-from since `model` wrote it. Give the file as `model` wrote it.")
    for key in pack.ORIGIN:
        if not isinstance(notes.get(key), str) or not notes[key]:
            raise Refused(f"--layers-from needs the {key} note of a file written by this tool.")
    if not re.fullmatch(r"hf-to-litertlm/tools/fast [^, ]+, sha256 [0-9a-f]{12}", notes["made_by"]):
        raise Refused("The made_by note of --layers-from does not name this tool.")
    old, new = choices(notes["made_with"]), choices(wanted["made_with"])
    folder = notes["made_from"] == "a folder"
    if folder and not notes.get("checkpoint_sha256"):
        raise Refused("The file for --layers-from has no checkpoint digest. Make a fresh file without --layers-from.")
    if not folder and notes["made_from"] != wanted["made_from"]:
        raise Refused("The model or its revision differs from the made_from note of --layers-from.")
    for key in KEYS:
        if old.get(key) != new.get(key):
            other = " The sample text can change with the version of this tool. Make the file anew without --layers-from, or use the version of the tool that wrote it." if key == "--text" else ""
            raise Refused(f"{key} differs from the rounding of --layers-from.{other}")
    if notes["made_by"] != wanted["made_by"]:
        print(f"look at   Another version of this tool wrote the file for --layers-from ({notes['made_by']}).", flush=True)
    return folder


class Ranges:
    """Read from the open file without keeping pages of its mapping resident as the writer goes along."""

    def __init__(self, file):
        self.file, self.name = file, file.name

    def read(self, at, count):
        try:
            self.file.seek(at)
            data = self.file.read(count)
        except OSError as why:
            raise Unusable(f"Cannot read {self.file.name} ({why}).") from None
        if len(data) != count:
            raise Unusable(f"{self.file.name} ended before byte {at + count}.")
        return memoryview(data)


@contextmanager
def open_layers(a, report):
    if not a.layers_from:
        yield None
        return
    path = a.layers_from
    progress.step("checking the file for --layers-from")
    header = Container(path)
    folder = check_origin(header.system, a.origin)
    progress.step("checking the file for --layers-from")
    try:
        file = path.open("rb")
    except OSError as why:
        raise Unusable(f"Cannot read {path} ({why}).") from None
    with file:
        source = header.source = Ranges(file)
        if header.check_hashes() != len(header.sections):
            raise Refused("A section of --layers-from has no SHA-256.")
        try:
            report["layers_from"] = {"path": str(path), "sha256": pack.digest_of(path)}
        except OSError as why:
            raise Unusable(f"Cannot read {path} ({why}).") from None
        try:
            old = read(path)
            if old.config.kv_scales:
                raise Refused("--layers-from cannot reuse layers balanced for an INT8 cache.")
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as why:
            raise Unusable(f"Cannot read the graph of {path} ({why}).") from None
        if old.section.items.get("model_rounding", "plain") != a.rounding:
            raise Refused("The graph of --layers-from differs in --rounding.")
        if bool(old.section.items.get("model_spread")) != a.spread:
            raise Refused("The graph of --layers-from differs in --spread.")
        for matrix in old.matrices.values():
            matrix.source = source
        yield Layers(a, old, folder)


def below_minimum(m):
    """The stored scales of the rows actually carried over, including any reused table."""
    if not m.scale_bits:  # the codes of experts: their scales are a table of their own, and none may lie below
        return 0
    count = 0
    for start in range(0, m.shape[0], 1024):
        rows = min(1024, m.shape[0] - start)
        scales = np.frombuffer(m.scales(start, rows), "<f2" if m.scale_bits == 16 else "<f4")
        count += np.count_nonzero((scales.reshape(rows, -1) < LEAST_BLOCK_SCALE).any(1))
    return count


def report_scales(matrices, report):
    raised, copied, seen = {}, {}, set()
    for name, m in matrices.items():
        key = getattr(m, "identity", id(m))
        if key in seen or m.bits > 8:
            continue
        seen.add(key)
        if hasattr(m, "floor_counts"):
            if count := sum(n for n, _ in m.floor_counts.values()):
                raised[name] = count
        elif count := below_minimum(m):
            copied[name] = count
    if copied:
        n = report["layers_from"]["rows_below_minimum"] = int(sum(copied.values()))
        print(f"look at   {n} rows in --layers-from have a scale below 2^-14, the smallest that a GPU keeps with full precision "
              f"({next(iter(copied))} is the first). A new rounding without --layers-from raises them.", flush=True)
    if raised:
        n = report["rows_raised"] = int(sum(raised.values()))
        print(f"look at   The scales of {n} rows with very small weights were raised to 2^-14, the smallest that a GPU keeps with full precision "
              f"({next(iter(raised))} is the first).", flush=True)


def matches(m, want):
    return m is not None and (m.shape, m.bits, pack.scale_layout(m)) == (want.shape, want.bits, pack.scale_layout(want))


def close_row(x, raw, bits, block, scales, text, minimum=None):
    if bits == 32:
        return np.array_equal(x.ravel(), np.frombuffer(raw, "<f4"))
    if not (np.isfinite(scales) & (scales > 0)).all():
        return False
    if bits == 8:
        codes = np.frombuffer(raw, "i1").reshape(len(scales), -1)
        return (np.abs(x.reshape(codes.shape) / scales[:, None] - codes) <= HALF).all()
    if not text:
        return signed_codes(x, scales.reshape(1, -1), bits, block).tobytes() == raw
    # Rounding by inputs can move individual weights by more than half a step.
    codes = np.frombuffer(raw, "i1")
    pairs = np.stack(((codes << 4) >> 4, codes >> 4), axis=1)
    y = (pairs.reshape(len(scales), -1) * scales[:, None]).reshape(x.shape)
    limit = ROW_LIMIT if minimum is not None else FURTHER
    return text_ratios(block, x, y, minimum, experts=False)[0] <= limit


def sample_rows(original, matrices, text, square, no_test=False):
    """Compare rows in the coordinates of the file. A spread output would need all the rows to turn even one."""
    for name, w in original.weights.items():
        if isinstance(w, Bank):
            table = matrices[name + "_codes"]
            scales = matrices[name + "_scales"]
            dual = not original.config.mixture.gate and name.endswith(".expert_up")
            block = w.each[1] // scales.shape[1]
            stride = table.tensor.shape[1]
            # The checkpoint stores experts together, the file stores rows together.
            samples = {}
            for e in w.order:
                i = e % w.each[0]
                samples[i * stride + e] = w.weights[e].rows(i, 1)
            indices = sorted(samples)
            raw = {j: table.codes(j, 1) for j in indices}
            if dual:
                gate = matrices[name.removesuffix("up") + "gate_scales"]
                gates = {j: np.frombuffer(gate.codes(j, 1), "<f2") for j in indices}
            for index in indices:
                i, expert = divmod(index, stride)
                steps = np.frombuffer(scales.codes(index, 1), "<f2").astype("f4")
                x = samples[index]
                if dual:
                    steps /= square.up
                    if not np.array_equal(steps * square.gate, gates[index]):
                        different(f"{name} of expert {expert}", i)
                if not close_row(x, raw[index], table.bits, block, steps, text, square.minimum if dual else LEAST_BLOCK_SCALE):
                    different(f"{name} of expert {expert}", i)
            continue
        if isinstance(w, spread.Writes) or name not in matrices:
            continue
        m = matrices[name]
        if w.shape != m.shape:
            continue
        for i in np.linspace(0, w.shape[0] - 1, min(16, w.shape[0]), dtype=int).tolist():
            steps = np.frombuffer(m.scales(i, 1), "<f2" if m.scale_bits == 16 else "<f4").astype("f4")
            if not close_row(w.rows(i, 1), m.codes(i, 1), m.bits, m.block, steps, text):
                different(name, i)
    message = "Compared up to 16 rows of each matrix"
    if original.config.mixture:
        message += " and one row of every expert"
    if not no_test:
        message += ". The line weights below compares all of them"
    print(f"layers    {message}.", flush=True)


def different(name, row):
    raise Refused(f"The rows compared with the original folder differ beyond the steps of their scales in {name}, row {row}.")


class Layers:
    def __init__(self, a, old, folder):
        self.a, self.old, self.folder = a, old, folder

    def check_checkpoint(self, digest):
        if self.old.container.system["checkpoint_sha256"] != digest:
            raise Refused("The checkpoint differs from the one used for --layers-from. Make a fresh file without --layers-from.")

    def check_text(self, folder, plan, pieces):
        """A template can change without changing the pieces read for rounding."""
        container = self.old.container
        sections = {s.kind: s for s in container.sections}
        old = [container.data(s) for s in container.sections if s.kind == line_ends.KIND]
        new = [data for kind, _, data in plan.sections if kind == line_ends.KIND]
        if len(old) != 1 or len(new) != 1:
            raise Refused("--layers-from needs one tokenizer in each file for text rounding.")
        try:
            before, after = (json.loads(line_ends.text_of(data)) for data in (old[0], new[0]))
            if not isinstance(before, dict) or not isinstance(after, dict):
                raise ValueError("expected a JSON object")
        except (ValueError, Unusable) as why:
            raise Refused(f"--layers-from cannot compare the tokenizers for text rounding ({why}).") from None
        missing = object()
        for key in ("model", "added_tokens", "normalizer", "pre_tokenizer", "post_processor"):
            if before.get(key, missing) != after.get(key, missing):
                raise Refused(f"The tokenizer field {key} differs from --layers-from. Text rounding needs the same token numbers.")
        if "LlmMetadataProto" not in sections:
            raise Refused("The file for --layers-from has no chat template.")
        meta = metadata.LlmMetadata.FromString(bytes(container.data(sections["LlmMetadataProto"])))
        start = meta.start_token.token_str
        if start != (plan.chat.start if plan.chat.begins else ""):
            raise Refused("The start token for text rounding differs from the one in --layers-from. Use the same template or leave out --layers-from.")
        template = meta.jinja_prompt_template
        if template == plan.chat.template:
            return
        custom = "--template" in container.system["made_with"].split()
        chat = plan.chat if custom else chat_template.Chat(chat_template.read(folder), plan.chat.special,
                                                          one_question=plan.chat.one_question, example=plan.chat.example)
        # Rounding reads the author's template, and a named revision still has the same one. A folder or --template can have another one now.
        # Then the form stored for the runtime is the only record. Other versions of this tool store another form.
        if (custom or self.folder) and chat.template != template:
            def prompt(messages, **context):
                return start + chat_template.render(template, chat_template.parts(messages), **context)

            chat = SimpleNamespace(prompt=prompt)
        talks = tokens_of(folder, plan.config, plan.chat.author, sample_talks(chat, self.a.text), **sample_options(plan))
        if in_pieces(talks, most_pieces(plan.config) if self.a.text else None, plan.config.learned_positions) != pieces:
            if self.a.template:
                raise Refused("--template changes the tokens read for rounding in --layers-from.")
            raise Refused("The chat template stored in the file for --layers-from writes the sample conversations differently. Text rounding needs the same tokens, so leave --layers-from out.")

    def take(self, original, wanted):
        """A missing head asks for one sum. A tied table then gets the same result."""
        a, old, text = self.a, self.old, self.a.rounding == "text"
        progress.step("checking the layers against the checkpoint")
        if old.config.back != original.config.back:
            raise Refused("The matrix back of --layers-from does not match the spread of this model.")
        matrices = old.matrices.copy()
        if original.config.mixture:
            square = take_tables(old, original, wanted, matrices)
            m = original.config.mixture
            for i in original.config.expert_layers:
                # With router.with_gate the dense gate stands behind the routed rows in 8 bits. The checkpoint still has all its digits.
                router, gate = matrices.get(f"{i}.expert_router"), f"{i}.shared_gate"
                if old.experts.parts["decode"][i].choice.real != m.experts:
                    raise Refused("The number of routed experts differs from --layers-from.")
                if router is not None and router.shape[0] != m.experts:
                    matrices[f"{i}.expert_router"] = FirstRows(router, m.experts)
                    if i in original.config.gated_shared and gate not in matrices:
                        matrices[gate] = wanted[gate]
        made, anew = {}, 0
        for name, want in wanted.items():
            if name in ("head", "embed", "back"):
                continue
            m = matrices.get(name)
            if not matches(m, want):
                if m is None or m.shape != want.shape or (m.bits, want.bits) != (4, 8):
                    if m and (m.bits, want.bits) == (8, 4) and a.long_outputs != 8 and "--long-outputs 8" in old.container.system["made_with"]:
                        raise Refused(f"{name} has 8 bits in the file for --layers-from. Give --long-outputs 8 here too, or leave out --layers-from.")
                    raise Refused(f"The shape, bits or block of {name} in --layers-from do not match this model.")
                m, anew = want, anew + 1  # 8 bits come from the numbers alone
            made[name] = m
        if old.config.layers != original.config.layers:
            raise Refused("The number of layers in --layers-from differs from this model.")
        if self.folder:
            sample_rows(original, old.matrices, text, square if original.config.mixture else None, a.no_test)
        print(f"layers    {len(made) - anew} matrices taken from {a.layers_from}" + (f", {anew} rounded anew to 8 bits" if anew else ""), flush=True)
        if "back" in wanted:
            made["back"] = wanted["back"]
        # A single block is stored as a row scale, but the two searches round differently.
        output = choices(old.container.system["made_with"]).get("--output-scales", "32")
        block = 0 if output == "row" else blocks.largest(original.config.hidden, int(output))

        def reuse(name, want):
            return (want.bits != 4 or want.block == block) and matches(matrices.get(name), want)

        head = wanted["head"]
        if reuse("head", head):
            made["head"] = matrices["head"]
        else:
            made["head"] = None if text and head.bits == 4 else head
        table = wanted["embed"]
        if table is head:
            made["embed"] = made["head"]
        else:
            made["embed"] = matrices["embed"] if reuse("embed", table) else table
        return made

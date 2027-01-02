"""Let the numbers of a 4-bit file learn from the original. Write NEW only when the distance on held-back text falls. Repeat the command after a stop."""
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shlex
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import metadata, new_file, origin, pack, progress, read_hf, read_lm, reading, short_questions, spread, text_inputs, tune_file, tune_plan
from .arguments import add_threads
from .chat_template import TemplateError
from .check_file import File
from .container import Container
from .check_original import checkpoint_lines, compare_prompts, file_chat
from .check_rounding import compare_with_original
from .check_template import tokens_of
from .errors import Refused, Unusable
from .find_model import find_model
from .given import opened
from .publish import give_name, is_still, staging_directory
from .report import peak_memory
from .stored import StoredRow

REQUESTS = Path(__file__).with_name("requests.json")


@dataclass(frozen=True)
class Settings:
    length: int = 256
    count: int = 832  # so much text in all that 300 steps read each piece once
    batch: int = 8  # pieces in one step
    own: float = 9 / 13
    asked: int = 1125  # short calculations that the original answers
    told: int = 375  # short conversations that ask for something told before
    replies: int = 1176  # longer replies to requests.json: 18 languages, code, stories and problems
    begun: int = 588  # texts that the original goes on with behind the first words of such a request
    held: int = 384  # pieces that are only measured, at most
    steps: int = 300  # for each group of layers
    rate: float = .002  # of a scale, the largest step of a whole number; zero leaves them alone
    start: float = .9  # how far a number begins from the rounded one toward the original
    gain_rate: float = .0005  # the largest step of a row's factor and of a norm
    interval: int = 180


CARD = Settings()
CPU = Settings(length=32, count=32, batch=1, own=.125, asked=0, told=0, replies=0, begun=0, steps=192, start=.98)
REFUSAL = "Tuning does not know this kind of experts or dory2."


def add_tune_command(parsers):
    p = parsers.add_parser("tune", description=__doc__, epilog="Needs torch. To check NEW later, use test MODEL NEW with a local folder.")
    p.add_argument("old", type=Path, metavar="OLD", help="a 4-bit file from model before any activation changes by file")
    p.add_argument("new", type=Path, metavar="NEW")
    p.add_argument("--original", dest="model", required=True, metavar="MODEL", help="checkpoint folder or name used by model")
    p.add_argument("--text", type=Path, metavar="FILE", help="JSON list of [question, answer] pairs instead of the sample talks")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="where to tune (default cpu)")
    p.add_argument("--room", type=float, metavar="GB", help="available memory in decimal GB: that of the GPU, or the computer's with cpu")
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--minutes", type=float, help="approximate time for training alone, converted to steps by timing the first one")
    duration.add_argument("--steps", type=int, help="fixed steps per group for repeatable runs, zero for the proof alone")
    p.add_argument("--json", metavar="REPORT", help="save the checks of the tuned file in a new report")
    p.add_argument("--no-save", action="store_true", help="keep no state beside NEW. This needs far less disk, but a stop loses the training")
    p.add_argument("--no-test", action="store_true", help="write NEW behind the check of its numbers, without the checks that run its graphs. Run test later")
    add_threads(p, "tuning and checks")
    p.set_defaults(run=run)


def check_type(folder):
    _, _, c = read_hf.read_settings(folder)
    if c.sinks or c.query_rank or getattr(c, "hybrid", None):
        raise Refused("Tuning does not support learned sinks, grouped routing or small hybrids.")
    if c.channels_apart:
        raise Refused("Tuning does not support Olmicro.")
    if c.parts or c.mixture and not c.mixture.gate:
        raise Refused(REFUSAL)


def pieces(talks, length, count, start=()):
    """So many pieces, evenly from the talks behind each other. In front of each stands what every conversation begins with: the start token of the
    runtime, or else the first token of the template. All later tokens look at that place, in some models more than at any other."""
    tokens = [t for talk in talks for t in talk]
    count = min(len(tokens) // length, count)
    if count < 8:
        raise Unusable(f"Tuning needs at least {8 * length} tokens of chat. Give more talks with --text.")
    front, tokens = ([*start], tokens) if start else (tokens[:1], tokens[1:])
    room = length - len(front)
    return [front + tokens[at : at + room] for at in (i * (len(tokens) - room) // (count - 1) for i in range(count))]


def packed(talks, length, start=()):
    """Whole talks behind each other. Every piece begins like a conversation, and its last talk loses what has no room."""
    found, piece = [], [*start]
    for talk in talks:
        piece += talk
        if len(piece) >= length:
            found.append(piece[:length])
            piece = [*start]
    return found


def grown(options, minutes, hidden, steps=None):
    """A longer run reads more of the original's own text, as far as a third of the computer's free memory keeps its hidden states."""
    talks = options.count - round(options.count * options.own)
    pieces = options.count + options.asked // 4 + 2 * (options.replies + options.begun)
    longer = max(round((minutes or 0) / 9), math.ceil((steps or 0) / options.steps))
    times = max(1, min(4, longer, tune_plan.free_memory() // (3 * pieces * options.length * (2 * hidden + 8))))
    own = times * (options.count - talks)
    return replace(options, count=talks + own, own=own / (talks + own), asked=min(times, 2) * options.asked, told=min(times, 2) * options.told,
                   replies=times * options.replies, begun=times * options.begun)


def first_words(text, n):
    """So many words, or twice as many letters where a language writes without spaces."""
    words = text.split(" ")
    return " ".join(words[:n]) if len(words) > n + 1 else text[: 2 * n]


def sample(a, folder, file, c, options):
    """Pieces of the talks, the opening of a user's turn, the short questions, and what the original answers or goes on with at length: requests, and
    their first words. Each of these long ones says whether it is held back: a request in eight is, with all that begins like it."""
    tokenizer = metadata.Tokenizer(folder, c.vocab)
    chat, start = file_chat(file, tokenizer.special, c.vocab), start_of(file, tokenizer)
    texts = text_inputs.sample_talks(chat, a.text)
    try:
        prompt = chat.prompt([{"role": "user", "content": "@@"}], add_generation_prompt=False, strftime_now=text_inputs.DAY.strftime)
        opening = prompt.partition("@@")[0]
    except TemplateError:
        opening = ""
    def prompts(talks):
        try:
            return [chat.prompt(talk, enable_thinking=False, strftime_now=text_inputs.DAY.strftime) for talk in talks]
        except TemplateError:
            return []

    user = lambda text: [{"role": "user", "content": text}]
    asked = prompts(map(user, short_questions.made(options.asked))) + prompts(short_questions.told(options.told))
    lines = [text for texts in json.loads(REQUESTS.read_text(encoding="utf-8")).values() for text in texts] if options.replies else []
    requests = prompts(map(user, lines))
    begun = [opening + first_words(text, n) for n in (1, 2, 3) for text in lines] if opening and options.begun else []
    parts = texts, asked, requests, begun
    front, *found = tokens_of(folder, c, chat.template, [opening, *(text for part in parts for text in part)])
    found = iter(found)
    talks, asked, requests, begun = ([next(found) for _ in part] for part in parts)
    length = min(options.length, opened(c.cache))
    batch = pieces(talks, length, options.count - round(options.count * options.own), start)
    own = round(options.count * options.own)
    asked, requests, begun = ([[*start, *tokens] for tokens in part] for part in (asked, requests, begun))
    front = [*start, *front] if front else batch[0][: len(start) + 1]
    if len(front) >= length:
        print("text      the template opening fills a piece, using the talks alone", flush=True)
        own = 0
    longer = [(some[i % len(some)], i % len(lines) % 8 == 7) for some, n in ((requests, options.replies), (begun, options.begun)) if some for i in range(n)]
    return batch, front, own, asked, longer, start


def saved_text(found):
    """Only a whole record of the pieces written so far belongs to tune."""
    keys = ["wanted", "written", "answers", "longer"]
    if not isinstance(found, dict) or len(found) < 2 or list(found) != keys[:len(found)]:
        return False
    match found["wanted"]:
        case [int(length), int(own), list(front), int(asked), int(longer), str(digest)] if re.fullmatch("[0-9a-f]{64}", digest):
            parts = [found["written"], found.get("answers", []), found.get("longer", [])]
            return (all(isinstance(part, list) for part in parts) and len(parts[0]) == own and len(parts[1]) <= asked
                    and ("longer" not in found or len(parts[2]) == longer) and all(len(row) == length for row in parts[0] if isinstance(row, list))
                    and all(isinstance(row, list) and all(type(t) is int for t in row) for part in ([front], *parts) for row in part))
    return False


def own_text(path, teacher, stops, batch, front, own, asked, longer, options, start=(), original=""):
    """The talks with what the original writes and answers, and how many pieces at the end are held back. The original's text stays beside the state,
    because a graphics card samples another one each time. Another original, or other requests, need a new one."""
    length = len(batch[0])
    about = hashlib.sha256(repr((original, asked, longer)).encode()).hexdigest()
    kept, wanted = Path(f"{path}.json"), [length, own, front, len(asked), len(longer), about]
    previous = kept.lstat() if os.path.lexists(kept) else None
    try:
        found = json.loads(kept.read_text()) if previous and not kept.is_symlink() and kept.is_file() else {}
    except (OSError, ValueError):
        found = {}
    # The state of a stopped run fits these very texts only. Another file of that name is not this tool's to replace.
    if previous and not saved_text(found) or os.path.lexists(path) and found.get("wanted") != wanted:
        raise Unusable(f"{path} or {kept} is there already and does not belong to this run. Use the same inputs, settings and device, with as much free memory "
                       "as at the start, or another NEW.")
    if found.get("wanted") != wanted:
        found = dict(wanted=wanted)
    parts = {"written": ("the original writes texts", lambda: teacher.written(front, length, own)),
             "answers": ("the original gives short replies", lambda: teacher.answered(asked, stops)),
             "longer": ("the original gives long replies", lambda: teacher.answered([tokens for tokens, _ in longer], stops, length, sample=True))}
    for part, (words, make) in parts.items():
        if part not in found:
            progress.step(words)
            found[part] = make()
            from .tune_round import made

            with NamedTemporaryFile("w", dir=kept.parent, delete_on_close=False) as stream:
                made(stream.name, kept)
                json.dump(found, stream)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                saved = os.lstat(stream.name)
                if not previous:
                    give_name(stream.name, kept)
                elif is_still(previous, kept):
                    os.replace(stream.name, kept)
                else:
                    raise Unusable(f"{kept} changed while tuning. Use another NEW.")
                previous = saved
    if asked:
        print(f"answers   the original ended {len(found['answers'])} of {len(asked)} short replies", flush=True)
    learn, held = [], []
    every = lambda rows: [(row, i % 8 == 7) for i, row in enumerate(rows)]
    for rows in every(batch), every(found["written"]):
        learn += [row for row, back in rows if not back]
        held += [row for row, back in rows if back]
    random.Random(3).shuffle(found["answers"])
    for rows in every(found["answers"]), [(row, back) for row, (_, back) in zip(found["longer"], longer, strict=True)]:
        for part, side in ((learn, False), (held, True)):
            chosen = [row[len(start) :] for row, back in rows if back == side]
            random.Random(3).shuffle(chosen)
            part += packed(chosen, length, start)
    held = held if len(held) <= options.held else random.Random(3).sample(held, options.held)
    return learn + held, len(held)


def can_talk(a, folder, file, vocab):
    """A training keeps the chat template of OLD, so what the checks behind it would refuse is refused before it."""
    chat = file_chat(file, metadata.Tokenizer(folder, vocab).special, vocab)
    again = chat.read_again()
    line = compare_prompts(a.old, chat.cases(), again, chat.thought, chat.excluded(again))
    if line.passed is False:
        raise Refused(f"The prompts of OLD fail a check of this version: {line.sentence}. Repeat the command `model` that wrote it, with --layers-from OLD. It keeps the numbers.")


def identity(a, source, digest, batch, plan, options):
    hashes = [pack.digest_of(source.folder / name) for name in ["config.json", *source.read]]
    values = (digest, hashes, batch, plan.groups, plan.checkpoint, a.device, a.threads, a.steps, a.minutes, options)
    return hashlib.sha256(repr(values).encode()).hexdigest()


def notes_of(file):
    data = next(file.bytes[begin:end] for kind, _, begin, end in file.sections if kind == pack.KIND.LlmMetadataProto)
    return metadata.LlmMetadata.FromString(bytes(data))


def stops_of(file):
    return {i for token in notes_of(file).stop_tokens for i in token.token_ids.ids[-1:]}


def start_of(file, tokenizer):
    """What the runtime puts in front of a conversation by itself. The template in the file leaves it out."""
    token = notes_of(file).start_token
    return [tokenizer.ids[token.token_str]] if token.token_str else [*token.token_ids.ids]


def fit(a, source, old, file, engine, room, digest, path):
    from .tune_train import Save, Training

    options = CPU if a.device == "cpu" else grown(CARD, a.minutes, old.config.hidden, a.steps)
    steps = options.steps if a.steps is None else a.steps
    batch, front, own, asked, longer, start = sample(a, source.folder, file, old.config, options)
    length = len(batch[0])
    count = len(batch) + own + len(asked) * short_questions.LENGTH // length + 2 * len(longer)
    plan = tune_plan.choose(old.config, tune_plan.sizes(old.matrices), length, count, old.container.source.size, a.device, room, options.batch, bool(options.rate))
    plan.tell()
    pack.need_room(a.new, 0 if a.no_save else plan.disk - old.container.source.size, old.container.source.size)
    print(f"text      at most {count} pieces of {length} tokens: talks, {own} written by the original, its replies to {len(asked)} short questions, "
          f"{len(longer)} long ones to requests or behind their first words. {options.batch} in one step, about one in eight held back", flush=True)
    print(f"budget    {str(a.minutes) + ' minutes' if a.minutes else str(steps) + ' steps per group'} on {a.device}, plus preparation and checks", flush=True)
    source.get_weights(lambda size: print(f"download  {size}", flush=True))
    progress.step("checking the rounded file against the original")
    line = compare_with_original(file, source.folder, a.threads)
    print(f"weights   {line.sentence}", flush=True)
    if not line.passed:
        raise Refused("The rounded file does not match this original.")
    original = read_hf.read_model(source.folder, opened(old.config.cache))
    progress.step("reading the weights of the original")
    began = time.monotonic()
    teacher = engine.Original(original, a.device, room)
    held = None
    if own or asked or longer:
        batch, held = own_text(path, teacher, stops_of(file), batch, front, own, asked, longer, options, start, reading.identity(source))
    progress.step("reading the text once with the original")
    aims = teacher.targets(batch, options.batch)
    teacher.rest()
    if file.spread:
        original, _ = spread.turned(original)
    print(f"original  {time.monotonic() - began:.1f} seconds, {sum(x.nbytes for x in aims) / 1e6:.1f} MB of hidden states", flush=True)
    save = Save(None if a.no_save else path, identity(a, source, digest, batch, plan, options), options.interval)
    progress.step("comparing the rounded model with the plain decoder")
    student = engine.Student(old, teacher)
    if not engine.prove(student, batch[0][:tune_plan.SLICE], a.threads):
        raise Refused("The PyTorch scores differ from the file.")
    student.ready(plan.checkpoint)
    progress.step("learning whole numbers, scales and norms")
    training = Training(student, original, batch, aims, plan, options, save, held)
    with spread.Writes.in_use(), save.listening():
        before, after, state = training.run(steps, a.minutes)
        if not steps:
            print("no step   The scores agree. Without a step there is nothing to write.")
            return None
        if math.isfinite(after) and after < before and math.isfinite(before):
            save.write(student, state, True)
            return student.changes(), state["steps"] * len(plan.groups), options.rate
    print("FAILED    Held-back KL did not fall. No new model was written.")


def publish(a, source, old, digest, result):
    changes, steps, rate = result
    text = f"FILE (sha256 {pack.digest_of(a.text)})" if a.text else "sample"
    notes = origin.notes(f"{a.old.name}, sha256 {digest}", "tune", steps, "steps, rate", rate, "text", text, "on", a.device)
    notes[pack.GRAPH] = origin.graph_words(old.container.system)
    notes["model_tuned"] = notes["made_with"]
    notes["trained_sha256"] = tune_file.fingerprint(changes)
    if name := origin.named_model(old.container.system):
        notes[origin.NAME] = "@".join(filter(None, name))
    progress.step("writing and checking every byte")
    with staging_directory(a.new, ".tune-") as (folder, install):
        path = Path(folder) / a.new.name
        output = tune_file.write(path, old, changes, notes)
        tune_file.verify(path, old, changes, notes)
        print("numbers   every graph has the tuned codes, scales and norms", flush=True)
        del result, changes
        from .coverage import finish
        checks = []
        report = {"rewrite": "tune", "test": {"checks": checks}}

        def conclude(passed):
            report["exit"] = 0 if passed else 1
            report["test"]["passed"] = passed
            finish(report, a, passed)
            if getattr(a, "json", None):
                new_file.save_report(a.json, report)
            return report["exit"]

        for name, line in checkpoint_lines(source.folder, File(path), False, a.threads, tuned=True):
            if getattr(a, "json", None) and "runtime_bytes" in line.details:
                retry = "the same command without --json or with a new report name"
                line = line._replace(sentence=line.sentence.replace("the same command", retry), details=line.details | {"retry": retry})
            checks.append({"name": name, "passed": line.passed, "sentence": line.sentence} | line.details)
            status = "FAILED" if not line.passed else "ok" if line.details.get("shown", True) else "--"
            print(f"{name:9} {status}  {line.sentence}", flush=True)
            if not line.passed:
                return conclude(False if line.details.get("finished", True) else None)
            if a.no_test and name == "weights":
                print("test      not asked: --no-test", flush=True)
                break
        install(path)
        report["output"] = output | {"path": str(a.new)}
    print(f"written   {a.new}, {output['bytes']} bytes, sha256 {output['sha256']}")
    return conclude(True)


def run(a):
    for name in ("room", "minutes"):
        x = getattr(a, name)
        if x is not None and not (math.isfinite(x) and x > 0):
            raise Unusable(f"--{name} needs a positive number.")
    if a.steps is not None and a.steps < 0:
        raise Unusable("--steps cannot be negative.")
    if a.old.is_file():
        words = origin.graph_words(Container(a.old).system).split()
        if words[:1] == ["file"] and any(word.rpartition(":")[2].startswith("activations.") for word in words):
            raise Refused("Tune the original 4-bit file before changing its activation precision.")
    install = "uv run --with torch fast.py " + shlex.join(sys.argv[1:])
    if importlib.util.find_spec("torch") is None:
        raise Unusable(install)
    new_file.check_names(a.new, a.json)
    if a.json:
        new_file.report_path(a.json, a.new)
        if Path(a.json).resolve() in (Path(f"{a.new}.tune").resolve(), Path(f"{a.new}.tune.json").resolve()):
            raise Unusable("Choose a report name separate from the training state.")
    new_file.need_runtime()
    source = find_model(a.model)
    check_type(source.folder)
    file = File(a.old)
    if file.passes:
        raise Refused(REFUSAL)
    old = read_lm.read(a.old)
    layers = {n: m for n, m in old.matrices.items() if n.partition(".")[0].isdigit() and ".expert_" not in n and not isinstance(m, StoredRow)}
    if not str(old.container.system.get("made_with", "")).startswith("model --bits 4 ") or not layers:
        raise Refused("Tuning takes a 4-bit file written by model.")
    if old.config.kv_scales:
        raise Refused("Tuning does not take a file with an 8-bit cache: its scales were measured with the old numbers.")
    # Matrices in 8 or 32 bits, such as small gates and those that --long-outputs 8 keeps finer, rest as they are.
    if other := [n for n, m in layers.items() if m.bits not in (4, 8, 32)]:
        layer, _, role = other[0].partition(".")
        raise Refused(f"Tuning moves 4-bit numbers, and OLD keeps {len(other)} of its matrices in {layers[other[0]].bits} bits, first of all {role} of layer {layer}.")
    can_talk(a, source.folder, file, old.config.vocab)
    try:
        from . import tune_model as engine
    except ImportError:
        raise Unusable(install) from None
    available = engine.prepare(a.device, a.threads)
    room = min(available, a.room * tune_plan.GB) if a.room else available
    old.container.check_hashes()
    digest = pack.digest_of(a.old)
    path = Path(str(a.new) + ".tune")
    result = fit(a, source, old, file, engine, room, digest, path)
    gc.collect()
    if peak := peak_memory():
        print(f"peak      {peak / tune_plan.GB:.2f} GB in the computer through training", flush=True)
    if a.device == "cuda":
        print(f"peak      {engine.torch.cuda.max_memory_allocated() / tune_plan.GB:.2f} GB on cuda", flush=True)
        engine.torch.cuda.empty_cache()
    status = publish(a, source, old, digest, result) if result else int(a.steps != 0)
    if result is None or status == 0:
        for used in () if a.no_save and os.path.lexists(path) else (path, Path(f"{path}.json")):  # --no-save made no state: that one is another run's
            used.unlink(missing_ok=True)
    return status

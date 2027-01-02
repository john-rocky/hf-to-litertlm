"""Runs the old and the edited file on a CPU: is every cache and state the same to the last bit, and is every answer the same text?

    same_states(old, new)     needs ai-edge-litert, and disk for the graph with all its weights inside, twice
    same_answers(old, new)    needs litert-lm
    run_both(old, new)        the two together
    run_on_gpu(old, new, n)   small tasks on the GPU of this machine, with a cache of up to n tokens

The prompt graphs of a file are called one behind the other, each on what the last one left in the caches, and `decode` behind them.
Both files get the same tokens. An edit of the prompt's end computes the caches with the very operators of the old graph, so nothing
less than equal bits is good enough. Every file runs in a process of its own, so that a crash of the library is an answer too.
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import progress
from .check_inplace import SCORES
from .check_stopped import NotFinished, run_checked
from .container import Container
from .errors import Refused, Unusable
from .fields import open_graph
from .folded import TURN
from .inplace import find_decoder
from .prompt_graphs import called, left_out, not_reached, room_for, sizes_of, text_of, tokens_with
from .regraph import read_tables, written


class NoSuchOperator(Unusable):
    """The library that shows the caches can not run this graph."""


def whole_graph(container):
    """(the tables of the decoder, the places of its numbers) as one model that holds all its weights itself, behind its tables."""
    graph = open_graph(container, find_decoder(container))
    model, places, buffers = read_tables(graph), list(graph.inside), {}
    for g in model.subgraphs:
        for t in g.tensors:
            if t.externalBuffer:
                if t.externalBuffer not in buffers:
                    b = tfl.BufferT()
                    b.offset = b.size = 2
                    buffers[t.externalBuffer] = len(model.buffers)
                    model.buffers.append(b)
                    places.append(graph.outside[t.externalBuffer])
                t.buffer, t.externalBuffer = buffers[t.externalBuffer], 0
    model.externalBuffers = model.externalBufferGroups = None
    return model, places


def given(details, states, start, vocab, made_up):
    """Inputs for one call: a prompt that goes on at position `start`. An input of an unknown name gets random numbers, and is noted."""
    out, draw = {}, np.random.default_rng(start + 1)
    count = next(int(np.prod(d["shape"])) for name, d in details.items() if name in ("input_pos", "positions"))
    for name, d in details.items():
        shape, kind = [int(n) for n in d["shape"]], np.dtype(d["dtype"])
        if name in states:
            value = states[name]
        elif name in ("tokens", "token_ids"):
            value = draw.integers(0, vocab, shape)
        elif name in ("input_pos", "positions"):
            value = np.arange(start, start + count).reshape(shape)
        elif name == "mask":
            allowed = np.arange(shape[-1]) <= np.arange(start, start + count)[:, None]
            allowed = np.broadcast_to(allowed.reshape([1] * (len(shape) - 2) + [count, shape[-1]]), shape)
            value = allowed if kind == bool else np.where(allowed, 0.0, -1e9 if kind == np.float32 else -6e4)
        elif name == "param_tensor":
            value = np.zeros(shape, kind)
            value.reshape(-1)[:3] = start, start + count, start + count
        else:
            made_up.add(name)
            value = draw.standard_normal(shape) * 0.03 if kind.kind == "f" else draw.integers(0, 2, shape)
        out[name] = np.ascontiguousarray(value, kind)
    return out, count


def run_prompt(path, threads, tell, turned=()):
    """Calls every prompt graph and `decode`, and tells the sha256 of each output but the scores of the prompt. The states named in `turned`
    lie the other way in this file, and count as in the old one."""
    from ai_edge_litert.interpreter import Interpreter

    with tempfile.TemporaryDirectory(prefix="fast-states-") as folder:
        with open(Path(folder) / "graph.tflite", "wb") as f:
            f.writelines(written(*whole_graph(Container(path))))
        interpreter = Interpreter(model_path=str(Path(folder) / "graph.tflite"), num_threads=threads)
        ports = interpreter.get_signature_list()
        states, start, made_up = {}, 0, set()
        vocab = int(interpreter.get_signature_runner("decode").get_output_details()[SCORES]["shape"][-1])
        for name in sorted(ports, key=lambda n: (n == "decode", list(ports).index(n))):
            if name != "decode" and not name.startswith("prefill"):
                continue
            runner = interpreter.get_signature_runner(name)
            details = runner.get_input_details()
            own = [n for n in ports[name]["inputs"] if n in ports[name]["outputs"]]
            states = states or {n: np.zeros(details[n]["shape"], details[n]["dtype"]) for n in own}
            length = min((int(max(details[n]["shape"])) for n in details if n == "mask"), default=1 << 30)
            inputs, count = given(details, states, start, vocab, made_up)
            if start + count > length:
                start = 0
                inputs, count = given(details, states, start, vocab, made_up)
            outputs = runner(**inputs)
            before, states = states, {n: outputs[n] for n in own}
            start += count
            tell({
                "signature": name,
                "tokens": count,
                "end": start,
                "outputs": {n: hashlib.sha256((v.transpose(TURN) if n in turned else v).tobytes()).hexdigest() for n, v in sorted(outputs.items()) if name == "decode" or n != SCORES},
                "changed": sum(before[n].tobytes() != states[n].tobytes() for n in own),
                "finite": bool(all(np.isfinite(v).all() for v in states.values() if v.dtype.kind == "f")),
                "made_up": sorted(made_up),
            })  # fmt: skip


LOG = re.compile(r"\s*(INFO|WARNING|[IW]\d{4} )")  # what the runtime tells besides, also behind an error


def lines_of(command, path, threads, turned=()):
    call = [sys.executable, "-m", __name__, command, str(Path(path).absolute()), str(threads), *turned]
    done = run_checked(subprocess.run, call, capture_output=True, cwd=Path(__file__).resolve().parents[1])
    lines = [x for x in done.stdout.splitlines() if x.startswith("{")]
    if done.returncode or not lines:
        if missing := re.search(r"unresolved custom op: (\w+(?:\.\w+)*)", done.stderr):
            raise NoSuchOperator(f"The caches were not compared: ai-edge-litert does not have the operator {missing[1]} of this model.")
        errors = [x for x in done.stderr.splitlines() if x.strip() and not LOG.match(x)] or ["no message"]
        reason = f"{path} does not run on this CPU: {errors[-1][:300]} (exit {done.returncode}, after {len(lines)} graphs)"
        raise Unusable(reason)
    return [json.loads(line) for line in lines]


def same_states(old, new, threads=4, turned=()):
    """Raises Refused where a cache, a state or a score of `decode` differs in a single bit. Returns what was compared. The states named in
    `turned` lie the other way in the new file."""
    a, _, used, how = same_lines("states", old, new, threads, _other_numbers, turned)
    if not all(x["changed"] for x in a if x["signature"] != "decode"):
        raise Refused("A prompt graph of the old file changes none of its caches, so nothing can be learned from a run.")
    return {
        "what": f"every cache and state behind each prompt graph, and the scores of decode, to the last bit, on a CPU{how}",
        "threads": used,
        "graphs": [x["signature"] for x in a],
        "outputs_compared": sum(len(x["outputs"]) for x in a),
        "positions": a[-1]["end"],
        "position_range": [0, max(x["end"] for x in a) - 1],
        "all_finite": all(x["finite"] for x in a),
        "inputs_with_random_numbers": a[-1]["made_up"],
        "passed": True,
    }


def same_lines(command, old, new, threads, difference, turned=()):
    """Runs both files and returns (lines of the old one, those of the new one, threads, words for the report). `difference(a, b)` is what
    to say where they differ, or None.

    With several threads some CPUs do not give one and the same file the same bits twice. With one thread they do. So after a difference
    both files run once more with one thread, and that run counts."""
    for used in dict.fromkeys((threads, 1)):
        a = lines_of(command, old, used)
        try:
            b = lines_of(command, new, used, turned)
        except (NoSuchOperator, NotFinished):
            raise
        except Unusable as why:
            raise Refused(f"The old file runs here, but {why}") from why
        why = "The two files do not give the same number of results." if len(a) != len(b) else difference(a, b)
        if not why:
            again = f", compared with one thread, because with {threads} this CPU does not give the same bits twice" if used != threads else ""
            return a, b, used, again
    raise Refused(why)


def _other_numbers(a, b):
    for x, y in zip(a, b):
        if x["signature"] != y["signature"]:
            return "The two files do not have the same graphs."
        wrong = [n for n in x["outputs"].keys() | y["outputs"].keys() if x["outputs"].get(n) != y["outputs"].get(n)]
        if wrong:
            return f"The new graph {x['signature']} gives other numbers than the old one in {len(wrong)} of {len(x['outputs'])} outputs, first in {sorted(wrong)[0]}."


QUESTIONS = (
    "What is the capital of Italy? Answer with one word.",
    "Name three colours.",
    "Write one sentence about the sea.",
    "What is 17 plus 25?",
    "Translate into French: good morning.",
    "Which planet is the largest in the solar system?",
    "Give two reasons to eat vegetables.",
    "Finish the sentence: The cat sat on the",
)
LONG = "Here is a list. " + " ".join(f"Item {i} lies on shelf {i * 7 % 31}." for i in range(1, 60)) + " On which shelf does item 23 lie?"
ROOM = 2048  # tokens of a conversation, more where a prompt graph takes as many


def answer_all(path, threads, tell):
    """Tells the answers to all questions. Then how a long text goes on, and with all its bits the score of every token of a sentence behind it:
    one text for each prompt graph that no question calls, just long enough for it.

    That speaks for the graphs, and not for each number of the file: with a cache folder the runtime takes the scales of a matrix from the
    first graph for all of them. The proof in check_inplace.py looks at every scale of every graph. Without a cache folder the runtime
    would hold the matrices once for each graph."""
    import litert_lm as lm

    sizes, slots = sizes_of(path)
    room, prompts = room_for(sizes, slots, ROOM), []
    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)

    with tempfile.TemporaryDirectory(prefix="fast-answers-") as cache, lm.Engine(path, backend=lm.Backend.CPU(thread_count=threads), max_num_tokens=room, cache_dir=cache, enable_ynnpack=False, enable_benchmark=True) as engine:
        for question in (*QUESTIONS, LONG):
            with engine.create_conversation(sampler_config=greedy, extra_context={"enable_thinking": False},
                                            filter_channel_content_from_kv_cache=False) as chat:
                reply = chat.send_message({"role": "user", "content": [{"type": "text", "text": question}]}, max_output_tokens=64)
                prompts.append(chat.get_benchmark_info().last_prefill_token_count)  # with all that the template of the file puts around the question
            tell({"question": question[:60], "tokens": len(engine.tokenize(question)), "prompt": prompts[-1], "answer": str(getattr(reply, "contents", reply))})
        # The last text is as long as the questions are short: it goes through the graphs that have not run by then, one text for each.
        longer = [(graph, text) for graph, low, high in left_out(sizes, prompts, room) if (text := text_of(tokens_with(engine), low, high))]
        for graph, text in longer or [("", LONG)]:
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=8) as session:
                session.run_prefill([text])
                prompts.append(session.get_benchmark_info().last_prefill_token_count)
                words = session.run_decode().texts[0]
                scores = session.run_text_scoring([QUESTIONS[2]], store_token_lengths=True).token_scores[0]
            where = f" of {prompts[-1]:,} tokens, for {graph}" if graph else ""
            tell({"question": f"a long text{where}", "graph": graph, "tokens": len(scores), "prompt": prompts[-1], "answer": " ".join([*(float(x).hex() for x in scores), words])})


def same_answers(old, new, threads=4):
    """Raises Refused where the released runtime gives another text for the new file, or a score that differs in a single bit."""
    from .stop_list import returned

    same = returned(old, new)
    lines, _, used, how = same_lines("answers", old, new, threads, partial(_another_answer, same))
    but = " but for the last mark that the old stop list cuts" if same.lost else ""
    texts, behind = [x for x in lines if "graph" not in x], [x for x in lines if "graph" in x]
    graphs = [x["graph"] for x in behind if x["graph"]]
    many = f"each of {len(behind)} long texts" if len(behind) > 1 else "a long text"
    through = f" ({', '.join(graphs)}, which the questions leave out)" if graphs else ""
    return {
        "what": f"greedy answers of the released runtime on a CPU, at most 64 tokens each, letter by letter{but}, and the scores of a sentence behind {many}{through}, bit by bit{how}; the graphs that ran give the same, and the comparison of the numbers speaks for all graphs",
        "threads": used,
        "answers": [x["answer"] for x in texts],
        "backend": "cpu", "old_backend": "cpu",
        "longest_question": max(x["tokens"] for x in texts),
        "prompts": [x["prompt"] for x in lines],
        "graphs_with_a_text_of_their_own": graphs,
        "scores": sum(x["tokens"] for x in behind),
        "passed": True,
    }


def _another_answer(same, a, b):
    for x, y in zip(a, b):
        if x | {"answer": ""} != y | {"answer": ""} or not same(x["answer"], y["answer"]):
            return f"The new file gives another answer to {x['question']!r}: {y['answer'][:80]!r}, and the old one {x['answer'][:80]!r}."


def run_both(old, new, threads=4, turned=(), gpu_only=False):
    """Both CPU checks must see the same verified copies for an INT2 model."""
    from .int2 import NOTE, copies, in_container

    if not in_container(Container(old)):
        return _run_both(old, new, threads, turned, gpu_only)
    progress.step("making and checking the INT4 copies")
    with copies(old, new) as paths:
        try:
            result = _run_both(*paths, threads, turned, gpu_only)
        except NotFinished as why:
            raise NotFinished(f"{NOTE}. {why}", why.again, why.check) from why
        except (Refused, Unusable) as why:
            raise Refused(f"{NOTE}. {why}") from why
    for name in ("states", "answers"):
        line = result[name]
        text = line["what"]
        line["what"] = f"{NOTE}. {text[:1].upper()}{text[1:]}"
        line["int2_copies"] = True
    return result


def _run_both(old, new, threads, turned, gpu_only=False):
    """The library may lack an operator that the runtime brings along itself; then the scores must do for the caches."""
    try:
        progress.step("the check states: every graph of both files runs on this CPU", progress.BY_SIZE)
        states = same_states(old, new, threads, turned)
    except NotFinished as why:
        why.check = "states"
        raise
    except NoSuchOperator as why:
        states = {"what": str(why), "passed": None}
    if gpu_only:
        answers = {"backend": "cpu", "what": "Only a GPU may run this file. The CPU answer check was skipped.", "passed": None}
        return {"states": states, "answers": answers, "passed": True}
    progress.step("the check answers: the released runtime answers with both files on this CPU", progress.BY_SIZE)
    sizes, slots = sizes_of(new)
    answers = same_answers(old, new, threads)
    ran = called(sizes, answers["prompts"], room_for(sizes, slots, ROOM))
    if missing := [name for name in sizes if name not in ran]:
        answers["what"] += f"; {not_reached(missing)}"
    return {"states": states, "answers": answers | {"graphs_not_called": missing}, "passed": True}


def run_on_gpu(old, new, slots, threads=4, old_on_cpu=False, gpu_only=False):
    """Small tasks and the chances of an ordinary text on the GPU of this machine. 16 and 32 bits never give the same bits, so the new file
    has to get right what the old one gets right. "gpu" is False where a software driver took the place of a GPU."""
    from .check_answers import compare_answers

    progress.step("checking answers on the GPU")
    if gpu_only:
        line = compare_answers(old, new, slots, "gpu", threads, gpu_only=True)
    else:
        line = compare_answers(old, new, slots, "gpu", threads, old_on_cpu)
    if not line.details.get("finished", True):
        raise NotFinished(line.sentence, line.details.get("again", True))
    if not line.passed:
        raise Refused(line.sentence)
    return {"what": line.sentence, "passed": True, "gpu": False} | line.details


def _main(command, path, threads, *turned):
    tell = lambda line: print(json.dumps(line), flush=True)
    if command == "states":
        run_prompt(path, int(threads), tell, turned)
    else:
        answer_all(path, int(threads), tell)


if __name__ == "__main__":
    _main(*sys.argv[1:])

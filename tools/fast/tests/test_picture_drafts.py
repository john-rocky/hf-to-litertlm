"""Pictures and drafts through the writer, the plain decoder and the CPU runtime."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import hand_out, pack, places, prove_states
from fast.ask_engine import draft_metrics
from fast.check_file import File
from fast.container import Container, Source
from fast.drafted import write_drafted
from fast.errors import Differs
from fast.graph import INT32, Model, OP
from fast.look_ahead import Look, layer
from fast.old_graph import Model as Read
from fast.prove_drafts import Passes, prove_drafts, stand_ins
from fast.read_lm import read
from tests.draft_fixture import DraftCase, command, draft, model
from tests.picture_model import checkpoint, save
from tests.test_dflash2 import SMALL
from tests.test_draft_kinds import checkpoint as ahead
from tests.test_drafter import DFLASH, DSPARK, write_drafter
from tests.test_late import BASE, weights
from tests.test_lighton import lighton
from tests.test_pictures import png
from tests.test_qwen_pictures import small

QWEN = replace(BASE, vocab=1024, turned=8, places=(2, 1, 1), prefill_input="embeddings", cache=80)


def qwen(folder):
    config, data = small(folder)
    parent = folder / "parent"
    parent.mkdir()
    language = ahead(parent, tied=True)
    for name, value in language.items():
        key = name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name
        data[key] = "F32", value
    config["text_config"].update(vocab_size=1024, mtp_num_hidden_layers=1)
    (folder / "config.json").write_text(json.dumps(config))
    save(folder, data)


class Greedy(Passes):
    def same(self, what, name, at, made, wanted):
        super().same(what, name, at, made, wanted)
        if what == "The scores":
            np.testing.assert_array_equal(made.argmax(-1), wanted.argmax(-1))


class Graph(unittest.TestCase):
    def test_lifted_word_vectors(self):
        # Pictures arrive in the original units. Only the target combines its gain with the undo.
        c = replace(QWEN, token_lift=(10, True), embed_scale=2.)
        d = layer(c, False)
        graph = write_drafted(c, "max", (8,), d, 3)
        numbers = stand_ins(weights(c), d)
        numbers.lookup_power = 10
        prove_drafts(graph, c, d, 3, numbers)

    def test_faults(self):
        c, d = QWEN, layer(QWEN, True)
        begin = places.begin

        def count(call, x):
            h = begin(call, x)
            if call.kind == "verify":
                call.positions = call.g.reshape(call.input_pos, [1, call.t])
            return h

        def stale(call, x):
            h = begin(call, x)
            if call.kind == "verify":
                key = c.place_ports[1]
                call.result(key, call.g.add(call.inputs[key], call.g.number(0)))
            return h

        for obj, name, wrong, error in ((places, "begin", count, "keys and values"), (places, "begin", stale, "picture positions"),
                                        (Look, "successors", lambda call, x: x, "pairs")):
            with self.subTest(error), patch.object(obj, name, wrong):
                graph = write_drafted(c, "max", (8,), d, 3)
                with self.assertRaisesRegex(Differs, error):
                    prove_drafts(graph, c, d, 3, stand_ins(weights(c, True), d))

    def test_turns_and_cuts(self):
        c, d = QWEN, layer(QWEN, True)
        graph = write_drafted(c, "max", (8,), d, 3)
        for starts in ((), (1,), (1, 6), (7,)):
            with self.subTest(starts):
                numbers = stand_ins(weights(c, True), d).quiet(c)
                for i in c.conv_layers:
                    numbers.made[f"{i}.rate"] = -np.exp(numbers(f"{i}.a_log"))
                p = Greedy(Read(Source(graph)), "prefill_8", c, d, 3, numbers)
                p.pictures = prove_states.Pictures(p, (*starts, p.second))
                p.all_of_them()
                self.assertTrue(p.compared)


def scripted(path, output, guesses):
    """Feed chosen proposals to the released verifier. Decode starts with a zero row."""
    file = File(path)
    graph = file.decoder
    outputs = graph.ports("decode")[1]
    sub = graph.subgraph("decode")
    wide, vocab = (int(sub.tensors[outputs[k]].shape[-1]) for k in ("activations", "logits"))
    model = Model()
    g = model.graph("serving_default")
    row = g.tensor([1, 1, 2 * wide], name="activations")
    at = g.tensor([1], INT32, "input_pos")
    pending = g.slice(row, [0, 0, wide], [1, 1, wide])
    count = g.reshape(g.slice(pending, [0, 0, 0], [1, 1, 1]), [1])
    index = g.op(OP.MINIMUM, [g.cast(count, INT32), g.integers([len(guesses)-1])], [1], INT32)
    table = np.eye(vocab, dtype="f4")[guesses]
    scores = g.gather(g.constant(table, table.shape), index)
    model.signature(g, {"activations": row, "input_pos": at},
                    {"logits": g.reshape(scores, [1, 1, vocab]), "projected_activations": g.add(pending, g.number(1))})
    box = Container(path)
    parts = [(s.kind, s.items, lambda s=s: [model.serialize() if s.model_type == hand_out.DRAFTER else box.data(s)]) for s in box.sections]
    pack.write_sections(output, parts, box.system)


def replies(path, talks, on, limit=7):
    import litert_lm as lm

    cpu = lm.Backend.CPU(thread_count=1)
    mode = lm.SpeculativeDecodingMode.ON if on else lm.SpeculativeDecodingMode.OFF
    with tempfile.TemporaryDirectory() as cache, patch.object(lm.ExperimentalFlags, "enable_debugger", True), lm.Engine(
            str(path), backend=cpu, vision_backend=cpu, max_num_images=3, cache_dir=cache, enable_benchmark=True,
            speculative_decoding_config=lm.SpeculativeDecodingConfig(mode=mode)) as engine:
        for turns in talks:
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)) as talk:
                for message in turns:
                    last = talk.send_message(message, max_output_tokens=limit)
                    trace = talk.get_debug_artifacts().trace_log_path.read_text().splitlines()
                    ids = [token for line in trace for token in json.loads(line)["token_ids"][0]]
                    yield ids, draft_metrics(last)


def lent(path):
    """The groups of outside weights that the decoder reads."""
    container = Container(path)
    section = next(s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == "tf_lite_prefill_decode")
    return sorted(g.text(0) for g in Read(container.source, section.begin).table.tables(8))


class Files(DraftCase):
    def base(self, kind):
        source = self.work / kind
        source.mkdir()
        if kind == "qwen":
            qwen(source)
        elif kind == "qwen3":
            lighton(source)
        else:
            checkpoint(source, kind, static=kind == "ministral3")
        old = self.work / "base.litertlm"
        self.ended(model(self.work, source, old, "--bits", 8, "--pictures", "--picture-cells", 12, "--prompt-lengths", 16), 0)
        return old, source

    def add(self, old, kind, source=None):
        output = self.work / (kind + ".litertlm")
        if source is None:
            c = read(old).config
            settings = dict(dflash=DFLASH, dflash2=SMALL, dspark=DSPARK)[kind]
            source = write_drafter(self.work / (kind + "-model"), settings | dict(vocab_size=c.vocab), c)
        result = draft(self.work, old, source, output, "--no-test", "--drafts", 3)
        self.ended(result, 0)
        self.assertIn("tflite_weights:tf_lite_embedder", lent(old))
        self.assertEqual(lent(old), lent(output), "the new decoder stores a table of its own beside the embedder's")
        graph = File(output).decoder
        for name in graph.signatures:
            ports, results = graph.ports(name)
            self.assertIn("embeddings" if name.startswith("prefill") else "tokens", ports)
            if "activations" in results:
                self.assertEqual(graph.subgraph(name).tensors[results["activations"]].shape[-1], 68 if graph.counter(name) else 64)
        return output

    def test_qwen(self):
        old, source = self.base("qwen")
        new = self.add(old, "ahead", source)
        self.assertTrue(File(new).only_on_a_gpu)
        pieces = self.work / "pieces.json"
        pieces.write_text(json.dumps([dict(id="one", kind="text", given="Read", rest=" it.")]))
        for args in (("read", new, pieces, self.work / "scores.json"), ("ask", new, self.work / "out", "--drafts")):
            result = command(self.work, *args, "--cpu", "--threads", 1)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("GPU", result.stderr + result.stdout)
        self.add(old, "dflash2")

    def test_other_decoders(self):
        from tests.original_settings import OWN

        with patch.dict(OWN, llama={}):
            for kind in ("llama", "mistral", "qwen3"):
                with self.subTest(kind), tempfile.TemporaryDirectory(dir=self.work) as folder:
                    with patch.object(self, "work", Path(folder)):
                        old, _ = self.base(kind)
                        self.add(old, "dflash")

    def test_pixtral(self):
        old, _ = self.base("ministral3")
        new = self.add(old, "dflash")
        a, b = png(self.work / "a.png", 112, 56), png(self.work / "b.png", 28, 112)
        text = dict(type="text", text="Read")
        user = lambda *parts: dict(role="user", content=list(parts))
        talks = [[user(text)], [user(a, text), user(b, text)], [user(a, b, text)], [user(a)]]
        expected = [ids for ids, _ in replies(old, talks, False)]
        self.assertTrue(all(ids for ids in expected))
        for output in (new, self.add(old, "dflash2"), self.add(old, "dspark")):
            for on in (False, True):
                with self.subTest(file=output.name, drafts=on):
                    results = list(replies(output, talks, on))
                    self.assertEqual([ids for ids, _ in results], expected)
                    self.assertTrue(all(bool(m["passes"]) == on for _, m in results))
        self.cuts(new, talks[2], expected[-2])
        self.commands(old, new)

    def cuts(self, new, turns, expected):
        for right in range(4):
            guesses = expected[1:4].copy()
            if right < 3:
                guesses[right] = int(guesses[right] == 0)
            path = self.work / f"right-{right}.litertlm"
            scripted(new, path, guesses)
            with self.subTest(right):
                (ids, stats), = replies(path, [turns], True, 4 if right == 3 else 7)
                self.assertEqual(ids, expected[:4] if right == 3 else expected)
                self.assertGreaterEqual(stats["kept"] - stats["passes"], right)

    def commands(self, old, new):
        for args in (("look", new), ("file", new, self.work / "other.litertlm", "--no-test"),
                     ("test", old, new, "--no-gpu"), ("model", new, self.work / "other.litertlm", "--bits", 8, "--pictures")):
            result = command(self.work, *args)
            self.assertIn(result.returncode, (2, 3), result.stdout + result.stderr)
            self.assertIn("draft", result.stderr + result.stdout)
        pieces = self.work / "pieces.json"
        pieces.write_text(json.dumps([dict(id="one", kind="text", given="Read", rest=" it.")]))
        self.ended(command(self.work, "read", new, pieces, self.work / "read.json", "--threads", 1, "--cpu"), 0)
        self.ended(command(self.work, "ask", new, self.work / "out", "--sets", "sums", "--first", 1, "--tokens", 6, "--threads", 1, "--cpu", "--drafts"), 0)

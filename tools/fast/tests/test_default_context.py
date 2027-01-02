"""A routed width can coincide with the default cache length."""
import json
import unittest
from argparse import ArgumentTypeError

from fast import check_checkpoint, prompt_lengths
from fast.arguments import context_length
from fast.check_file import KIND, File
from fast.container import Container
from fast.errors import Unusable
from fast.given import Open, by_itself, largest_room, opened, place_holder
from fast.hf_config import TYPES, choose_context, to_config
from fast.lengths import Unsure, short_cache
from fast.metadata import LlmMetadata
from fast.origin import graph_words
from tests.test_command_forms import cli
from tests.test_original import BASE, OWN, Folder, run_model, write_original


def settings(kind):
    c = BASE | OWN.get(kind, {}) | dict(model_type=kind, architectures=[TYPES[kind].name])
    return {k: v for k, v in c.items() if v is not None}


class DefaultContext(unittest.TestCase):
    def test_small(self):
        defaults = dict.fromkeys(TYPES, 4096)
        # Four query heads share one stored head here, and 4 x 1,024 prompt tokens equal 4,096 slots.
        defaults.update(dict.fromkeys(("minicpm5_moe", "glm4_moe_lite", "deepseek_v2", "deepseek_v3", "mistral4", "bailing_hybrid"), 4032), dory2=512)
        self.assertEqual({kind: to_config(settings(kind)).cache for kind in TYPES}, defaults)

    def test_routed_width(self):
        c = to_config(settings("qwen3_5_moe_text") | dict(moe_intermediate_size=4096))
        self.assertEqual(c.cache, 4096)
        self.assertIsInstance(short_cache(c, 1)[4096], Unsure)


class OpenContext(Folder):
    """A prime in the place of the length: the app that opens the file names the room."""

    def test_the_word(self):
        for word, value in (("1024", 1024), ("4099", 4099), ("open", Open()), ("open:4096", Open(4096)), ("open:8192", Open(8192)), ("open:256", Open(256))):
            self.assertEqual(context_length(word), value)
            self.assertEqual(str(value), word)
        for wrong in ("open:", "open:300", "open:0", "open:-256", "open:x", "opened", "", "4k"):
            with self.assertRaisesRegex(ArgumentTypeError, "open:N.*positive multiple of 256", msg=wrong):
                context_length(wrong)
        for most in range(256, 65537, 256):
            self.assertEqual(opened(place_holder(most)), most)

    def test_a_model_made_for_less(self):
        bound = lambda n: [(n, "The model was made for {} positions")]
        self.assertEqual(choose_context(Open(), bound(40960)), 4099)
        self.assertEqual(choose_context(Open(8192), bound(40960)), 8209)
        self.assertEqual(opened(choose_context(Open(), bound(2048))), 1792)
        for limit in range(256, 8193, 256):
            self.assertLessEqual(largest_room(choose_context(Open(), bound(limit))), limit)
        with self.assertRaisesRegex(Unusable, "open:7936"):
            choose_context(Open(8192), bound(8192))
        self.assertEqual(opened(choose_context(Open(), bound(1000))), 768)
        for asked, longest in ((Open(8192), 4096), (Open(4096), 2048), (Open(), 200)):
            with self.assertRaisesRegex(Unusable, f"made for {longest} positions"):
                choose_context(asked, bound(longest))
        for n in (101, 521, 4099):
            with self.assertRaisesRegex(Unusable, "multiple of 4"):
                choose_context(n, bound(8192))

    def test_refused_before_writing(self):
        new = self.folder / "none.litertlm"
        for word, limit, why in ((4099, 8192, "multiple of 4"), (521, 8192, "multiple of 4"), ("open:4096", 2048, "made for 2048 positions")):
            write_original(self.folder, "llama", max_position_embeddings=limit)
            self.assertIn(why, cli("model", self.folder, new, "--bits", 8, "--context", word, "--no-test", code=2))
            self.assertFalse(new.exists())

    def test_expert_limits(self):
        for kind in ("olmoe", "lfm2_moe", "qwen3_moe", "laguna", "mistral4", "deepseek_v3", "glm4_moe"):
            with self.subTest(kind=kind):
                s = settings(kind) | dict(max_position_embeddings=512)
                c = to_config(s, Open())
                self.assertEqual(c.cache, 257)
                self.assertEqual(check_checkpoint.dimensions(s, c.cache).cache, c.cache)
                for asked in (Open(512), Open(768)):
                    with self.assertRaisesRegex(Unusable, "512 positions.*open:256"):
                        to_config(s, asked)

    def test_rotation_limit(self):
        s = settings("mistral4")
        s["rope_parameters"] = s["rope_parameters"] | dict(original_max_position_embeddings=512)
        c = to_config(s, Open())
        self.assertEqual(check_checkpoint.dimensions(s, c.cache).cache, 257)
        with self.assertRaisesRegex(Unusable, "512 positions.*open:256"):
            to_config(s, Open(512))

    def test_reread(self):
        for kind, most in (("olmoe", 4096), ("lfm2_moe", 512), ("llama", 512)):
            with self.subTest(kind=kind):
                write_original(self.folder, kind, max_position_embeddings=most + 8)
                new = self.folder / f"{kind}.litertlm"
                code, told = run_model(self.folder, new, "--bits", 8, "--threads", 1, "--context", f"open:{most}")
                self.assertEqual(code, 0, told)
                cache = File(new).decoder.slots()
                self.assertEqual(cache, place_holder(most))
                self.assertEqual(check_checkpoint.original(self.folder, cache).config.cache, cache)

    def test_default_prompts(self):
        for n in (256, 1024):
            c = settings("llama")
            prompts = prompt_lengths.of_a_new_file(to_config(c, Open(n)))
            self.assertEqual(prompts, prompt_lengths.of_a_new_file(to_config(c, n)))
            self.assertNotIn(n, prompts)

    def test_open_reports(self):
        write_original(self.folder, "llama", max_position_embeddings=520)
        for word in ("open", "open:512"):
            new = self.folder / f"{len(word)}.litertlm"
            report = new.with_suffix(".json")
            code, told = run_model(self.folder, new, "--bits", 8, "--threads", 1, "--context", word, "--json", report)
            self.assertEqual(code, 0, told)
            self.assertIn("room for 512 tokens", told)
            self.assertEqual(json.loads(report.read_text())["config"]["cache"], 512)
            self.assertEqual(File(new).decoder.slots(), 521)
            origin = graph_words(Container(new).system).split()
            self.assertEqual(origin[origin.index("--context") + 1], word)
            self.assertIn("a cache of 512", cli("look", new))
            looked = json.loads(cli("look", new, "--json"))
            self.assertEqual(looked["config"]["cache"], 521)
            self.assertEqual(looked["room"], 512)
            keys, values = looked["sdpa_before"]["decode"][0]["input_shapes"][1:3]
            self.assertEqual((keys[2], values[3]), (521, 521))

    def test_the_file(self):
        write_original(self.folder, "llama")
        new = self.folder / "new.litertlm"
        code, told = run_model(self.folder, new, "--bits", 8, "--threads", 1, "--context", "open")
        self.assertEqual(code, 0, told)
        file = File(new)
        self.assertEqual(file.decoder.slots(), 4099)
        meta = next(LlmMetadata.FromString(bytes(file.bytes[begin:end])) for kind, _, begin, end in file.sections if kind == KIND.LlmMetadataProto)
        self.assertEqual(meta.max_num_tokens, 4096)  # what an app gets that names no length
        self.assertEqual(by_itself(4099, meta.max_num_tokens), 4096)

    def test_a_finished_file(self):
        """`file` keeps every weight and every number of the graph, and only the length is open afterwards."""
        write_original(self.folder, "qwen3")
        old, new, same = (self.folder / f"{name}.litertlm" for name in ("old", "new", "same"))
        code, told = run_model(self.folder, old, "--bits", 8, "--threads", 1, "--context", 512)
        self.assertEqual(code, 0, told)
        self.assertIn("up to 520 tokens", cli("look", old, "--context", "open"))
        told = cli("file", old, new, "--context", "open", "--threads", 1, "--no-gpu")
        self.assertRegex(told, "logits +ok ")
        self.assertEqual((File(old).decoder.slots(), File(new).decoder.slots()), (512, 521))
        self.assertIn("--context open", graph_words(Container(new).system))  # the note says how it was made
        self.assertIn("can already choose", cli("file", new, same, "--context", "open", code=3))
        self.assertFalse(same.exists())
        self.assertIn("without --in-place", cli("file", old, same, "--context", "open", "--in-place", code=2))

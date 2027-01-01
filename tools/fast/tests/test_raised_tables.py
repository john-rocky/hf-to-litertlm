"""Small files at the boundaries between file, test, look and draft."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from fast import embedder, expert_weights, lift, media, metadata, pack, precision, quantize, read_hf
from fast.check import run_lines
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.decoder import write_graph
from fast.errors import Refused
from fast.plans import plan_for
from tests import draft_fixture as fixture, spark_fixture
from tests.test_drafter import DFLASH, DSPARK, LIBRARY, VOCAB, Folder, write_drafter
from tests.test_original import tensors
from tests.test_precision import changed, small
from tests.test_table_lift import make


def write_language(source, path, inputs):
    """Keep the original small scales, as in files made before the 2^-14 floor."""
    model = read_hf.read_model(source, 256)
    c = replace(model.config, prefill_input=inputs, decode_input=inputs)
    sections = metadata.describe(source, c)[0]
    with ThreadPoolExecutor(1) as pool:
        matrices = model.vectors.copy()
        if c.mixture:
            banks = expert_weights.Tables(c.mixture, pool, 1)
        for name, weight in model.weights.items():
            if isinstance(weight, expert_weights.Bank):
                matrices.update(banks.tables(name, weight))
            else:
                matrices[name] = quantize.Rounded(weight, 8, pool)
        if inputs == "embeddings":
            table = pack.Binder(media.token_graph(c), matrices, inline=True)
            sections.append(("TFLiteModel", dict(model_type=embedder.EMBEDDER), b"".join(table.graph())))
        pack.write_file(path, write_graph(c, "max", (16,)), matrices, sections)


class RaisedDecoder(fixture.DraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        weights = tensors("llama")
        weights["model.layers.0.self_attn.k_proj.weight"] *= 2.**-7
        cls.source = fixture.original_at(cls.folder, "language", weights=weights)
        old, cls.raised = cls.folder / "old.litertlm", cls.folder / "raised.litertlm"
        write_language(cls.source, old, "tokens")
        plan_for(old, [precision.ACCUM]).write(cls.raised)

    def test_checkpoint_rounding(self):
        line = compare_with_original(File(self.raised), self.source, 1)
        self.assertTrue(line.passed, line)

    def test_checkpoint_logits(self):
        lines = dict(run_lines("fast.check_model", self.raised, self.source, 256, 1))
        for name in ("kernels", "logits", "control", "limits"):
            self.assertTrue(lines[name].passed, lines)

    def test_checkpoint_command(self):
        done = fixture.command(self.work, "test", self.source, self.raised, "--no-gpu", "--threads", 1)
        self.ended(done, 0)

    def test_halved_factor(self):
        def halve(model, kind):
            if not kind.endswith("prefill_decode"):
                return False
            t = next(t for sub in model.subgraphs for t in sub.tensors if (t.name or b"").startswith(lift.PREFIX + b"factor"))
            buffer = model.buffers[t.buffer]
            buffer.data = buffer.data.copy()
            buffer.data.view("<f4")[0] /= 2
            return True

        wrong = self.work / "wrong.litertlm"
        changed(self.raised, wrong, halve)
        done = fixture.command(self.work, "test", self.source, wrong, "--no-gpu", "--threads", 1)
        self.ended(done, 1)
        self.assertIn("weights   FAILED", done.stdout)

    def test_look_without_drafts(self):
        done = fixture.command(self.work, "look", self.raised)
        self.ended(done, 3)
        self.assertIn("small scales of this decoder are raised", done.stdout)
        self.assertNotIn("combined graph", done.stdout + done.stderr)
        self.assertIn("it stays as it is", done.stderr)
        self.assertIn("The decoder already asks for 16-bit floats.", done.stderr)


class Drafts(fixture.DraftCase):
    cutoff = "The token table has 3 rows with nonzero codes and a scale below the GPU rewrite's 2^-14 cutoff. "

    def test_table_advice(self):
        old, base = self.work / "old.litertlm", self.work / "BASE.litertlm"
        make(old)
        drafter = write_drafter(self.work / "draft", DSPARK)
        self.refused(self.cutoff + "First run `uv run fast.py file OLD BASE.litertlm --form input.tokens`, then give BASE.litertlm to draft.",
                     old=old, drafter=drafter)
        self.refused(self.cutoff + "Copy needs prompts of token numbers, and this table cannot serve them. Use a trained draft model.",
                     old=old, drafter="copy")
        self.ended(fixture.command(self.work, "file", old, base, "--form", "input.tokens", "--threads", 1, "--no-test"), 0)
        new, _, _ = self.write(base, drafter, "--no-test")
        self.assertIn("verify", File(new).decoder.signatures)

    def test_expert_table_advice(self):
        weights = tensors("qwen3_moe")
        weights["model.embed_tokens.weight"][:3] *= 2.**-7
        source = fixture.original_at(self.work, "language", "qwen3_moe", weights)
        old = self.work / "experts.litertlm"
        write_language(source, old, "embeddings")
        self.refused(self.cutoff + "A draft for a model with experts needs a text-only file without such rows.",
                     old=old, drafter=fixture.drafter_at(self.work, "draft"))

    def test_copy_raised_table(self):
        old, base, full = (self.work / f"{n}.litertlm" for n in ("old", "base", "full"))
        make(old)
        plan_for(old, ["input.tokens"]).write(base)
        changed(base, full, lambda *_: False, "fp32")
        self.refused("The replies of OLD read a raised copy of the token table, which draft checks against the separate lookup of the prompts. "
                     "Copy and models with experts would remove that lookup. Use a trained draft model.", old=full, drafter="copy")

    def test_spark_original(self):
        old = spark_fixture.target(self.work)
        drafter = self.work / "spark"
        spark_fixture.checkpoint(drafter)
        self.refused("Omit --original for a Spark draft model. Its own token table tells nothing about OLD, so nothing would be compared.",
                     "--original", self.work, old=old, drafter=drafter, code=2)

    def test_form_order(self):
        old, raised, base, new = (self.work / f"{n}.litertlm" for n in ("old", "raised", "base", "new"))
        small(old, vectors=True, power=3)
        plan_for(old, [precision.ACCUM]).write(raised)
        done = fixture.command(self.work, "file", raised, new, "--form", "input.tokens", "--threads", 1, "--no-test")
        self.ended(done, 3)
        self.assertIn("decoder already has its small scales raised", done.stderr)
        self.assertIn("first --form input.tokens, then --form activations.fp16_fp32_accum", done.stderr)
        self.assertNotIn("keys of layer", done.stderr)
        self.assertFalse(new.exists())
        plan_for(old, ["input.tokens"]).write(base)
        plan = plan_for(base, [precision.ACCUM])
        plan.write(new)
        self.assertTrue(plan.compare(new)["same"])
        self.assertIn("tokens", File(new).decoder.ports("decode")[0])


class Mask(Folder):
    def test_null_mask(self):
        for config, key in ((DFLASH, "dflash_config"), (LIBRARY, "transformer_layer_config")):
            for outer, inner, expected in ((None, 7, 7), (0, None, 0), (6, 7, "two values for mask_token_id"),
                                           (-1, None, "inside the token table"), (None, VOCAB, "inside the token table"),
                                           (None, None, "--mask-token")):
                settings = config | {"mask_token_id": outer, key: config[key] | {"mask_token_id": inner}}
                with self.subTest(key=key, outer=outer, inner=inner):
                    if isinstance(expected, int):
                        self.assertEqual(self.read(settings).mask, expected)
                    else:
                        with self.assertRaisesRegex(Refused, expected):
                            self.read(settings)

"""Small Idefics3 and SmolVLM checkpoints with the published processor settings."""
import copy
import json
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_docling, check_rounding, docling_eye as eye, docling_graph as graph, metadata, model, pixtral, read_hf
from fast.check_file import File
from fast.errors import Refused, Unusable
from tests.picture_model import checkpoint as byte_model, save
from tests.test_docling_pictures import command, marked_page, read, runtime, settings
from tests.test_original import Folder, tensors

REFERENCE = json.loads(Path(__file__).with_name("idefics.json").read_text(encoding="utf-8"))  # the settings of four public models and the shapes of their tensors
GRANITE = "granite-docling-258m"
MODELS = ("smolvlm-256m", "smolvlm2-500m", "smolvlm2-2.2b", GRANITE)


def write(folder, name, data):
    (folder/(name+".json")).write_text(json.dumps(data))


def checkpoint(folder, name, factor=None):
    source = copy.deepcopy(REFERENCE[name])
    config = source["config"]
    factor = factor or config["scale_factor"]
    granite = name == GRANITE
    names = dict(image_end_token="<global-img>", image_token="<image>", image_break_token="<fake_token_around_image>")
    byte_model(folder, processor=names, static=False)
    template = folder/"chat_template.jinja"
    if granite:
        template.write_text(source[template.name])
    else:
        template.unlink()
        write(folder, "chat_template", source["chat_template"])
    tokenizer = read(folder, "tokenizer")
    vocab = tokenizer["model"]["vocab"]
    for _, word, special in source["added_words"]:
        if word not in vocab:
            tokenizer["added_tokens"].append(tokenizer["added_tokens"][0] | dict(id=len(vocab), content=word, special=special))
            vocab[word] = len(vocab)
    vocab["ĊĊ"] = len(vocab)
    tokenizer["model"]["merges"] = ["Ċ Ċ"]
    write(folder, "tokenizer", tokenizer)
    stop = "<|end_of_text|>" if granite else "<end_of_utterance>"
    write(folder, "tokenizer_config", dict(bos_token="<s>", eos_token=stop, pad_token="<pad>"))
    write(folder, "generation_config", dict(eos_token_id=vocab[stop]))
    config.update(vocab_size=len(vocab), scale_factor=factor, image_token_id=vocab["<image>"])
    if granite:
        config.update(eos_token_id=vocab[stop], pad_token_id=3, bos_token_id=1)
    text = config["text_config"]
    text.update(hidden_size=64, intermediate_size=96, num_hidden_layers=4, head_dim=16, num_attention_heads=4,
                num_key_value_heads=2, vocab_size=len(vocab), pixel_shuffle_factor=factor, pad_token_id=3,
                bos_token_id=1, eos_token_id=vocab[stop] if granite else 2, max_position_embeddings=2048)
    # Leave an incomplete patch along both edges on the 3x model.
    size = 26 if factor == 3 else 32
    config["vision_config"].update(image_size=size, patch_size=4, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=2, max_image_size=dict(longest_edge=size))
    write(folder, "config", config)
    image = source["preprocessor_config"]
    image.update(size=dict(longest_edge=4*size), max_image_size=dict(longest_edge=size))
    write(folder, "preprocessor_config", image)
    write(folder, "processor_config", source["processor_config"] | dict(image_seq_len=4))
    c = settings(folder)
    rng = np.random.default_rng(358)
    text = {key.replace("model.", "model.text_model."): x for key, x in tensors("llama").items()}
    text["model.text_model.embed_tokens.weight"] = rng.normal(0, .055, (len(vocab), 64)).astype("f4")
    if granite:
        del text["lm_head.weight"]
    else:
        text["lm_head.weight"] = rng.normal(0, .055, (len(vocab), 64)).astype("f4")
    weights = {k: rng.normal(1. if len(shape) == 1 and k.endswith("weight") else 0.,
                             .1 if len(shape) == 1 else .7/np.sqrt(np.prod(shape[1:])), shape).astype("f4")
               for k, shape in c.shapes()}
    save(folder, {k: ("F32", x) for k, x in text.items()} | {"model."+k: ("F32", x) for k, x in weights.items()})
    return c, weights


def plain(rgb, weights, c):
    """VisionEmbeddings, two encoder layers and the connector in checkpoint order."""
    w = {k.removeprefix("vision_model."): v.astype("f8") for k, v in weights.items()}

    def linear(x, layer):
        return x @ w[layer+".weight"].T + w.get(layer+".bias", 0)

    def norm(x, layer):
        y = x - x.mean(-1, keepdims=True)
        return y / np.sqrt(x.var(-1, keepdims=True)+1e-6) * w[layer+".weight"] + w[layer+".bias"]

    side = len(rgb)//4
    pixels = (rgb/255. - .5)/.5
    patches = np.stack([pixels[r:r+4, s:s+4] for r in range(0, side*4, 4) for s in range(0, side*4, 4)])
    x = np.einsum("nijc,dcij->nd", patches, w["embeddings.patch_embedding.weight"])
    x += w["embeddings.patch_embedding.bias"]
    x += w["embeddings.position_embedding.weight"]
    for i in range(2):
        layer = f"encoder.layers.{i}."
        y = norm(x, layer+"layer_norm1")
        q, k, v = [linear(y, layer+"self_attn."+a+"_proj").reshape(len(x), 2, 16).transpose(1, 0, 2) for a in "qkv"]
        scores = q @ k.transpose(0, 2, 1) / 4
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        y = (scores / scores.sum(-1, keepdims=True)) @ v
        x += linear(y.transpose(1, 0, 2).reshape(x.shape), layer+"self_attn.out_proj")
        y = linear(norm(x, layer+"layer_norm2"), layer+"mlp.fc1")
        y = .5*y*(1+np.tanh(np.sqrt(2/np.pi)*(y + .044715*y**3)))
        x += linear(y, layer+"mlp.fc2")
    x = norm(x, "post_layernorm")
    factor = c.factor
    x = x.reshape(1, side, side, 32)
    x = x.reshape(1, side, side//factor, 32*factor).transpose(0, 2, 1, 3)
    x = x.reshape(1, side//factor, side//factor, 32*factor**2).transpose(0, 2, 1, 3)
    return linear(x.reshape(-1, 32*factor**2), "connector.modality_projection.proj")


class Idefics(Folder):
    def test_command(self):
        for name in MODELS:
            with self.subTest(name):
                c, _ = checkpoint(self.folder, name)
                with redirect_stdout(StringIO()) as log:
                    status = command(self.folder, name)
                self.assertEqual(status, 0, log.getvalue())
                self.assertIn("4x3 fixed grid, 52 cells per page, other page shapes stretch", log.getvalue())
                self.assertIn("Video is left out", log.getvalue())
                self.assertIn("Convert this page to docling." if name == GRANITE else "ask any question", log.getvalue())
                self.check_prompt(name, c)

    def check_prompt(self, name, c):
        from fast.container import Container
        from tests.test_pictures import png

        path = self.folder/f"result{name}.litertlm"
        box = Container(path)
        meta = metadata.LlmMetadata.FromString(bytes(box.data(box.sections[0])))
        stop = "<end_of_utterance>"
        left, right = "<|im_start|>User:", "<end_of_utterance>\nAssistant:"
        if name == GRANITE:
            stop = "<|end_of_text|>"
            left = "<|start_of_role|>user<|end_of_role|>"
            right = "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
        vocab = read(self.folder, "tokenizer")["model"]["vocab"]
        self.assertIn([vocab[stop]], [list(s.token_ids.ids) for s in meta.stop_tokens])
        picture = png(self.folder/"sample.png", c.image[1], c.image[0])
        message = dict(role="user", content=[picture, dict(type="text", text="Hello")])
        with runtime(path, self.folder) as engine, engine.create_conversation() as talk:
            self.assertEqual(talk.render_message_to_string(message), left+"<|image_pad|>Hello"+right)
            talk.send_message(message, max_output_tokens=1)
            page = "".join("".join(f"<fake_token_around_image><row_{i}_col_{j}>"+"<image>"*4
                                   for j in range(1, 4))+"\n" for i in range(1, 5))
            page += "\n<fake_token_around_image><global-img>"+"<image>"*4+"<fake_token_around_image>"
            self.assertEqual(talk.token_count, len(engine.tokenize(left+page+"Hello"+right))+1)

    def test_text_only(self):
        for name in (MODELS[0], GRANITE):
            with self.subTest(name):
                checkpoint(self.folder, name)
                parser = ArgumentParser()
                model.add_model_command(parser.add_subparsers())
                path = self.folder/(name+".litertlm")
                args = parser.parse_args(["model", str(self.folder), str(path), "--bits", "8", "--threads", "1",
                                          "--path", "cpu", "--no-gpu", "--context", "1024", "--prompt-lengths", "64,8"])
                words = read(self.folder, "config")["vocab_size"] if name == GRANITE else read_hf.DOCLING_VOCAB
                with redirect_stdout(StringIO()) as log, patch.object(read_hf, "DOCLING_VOCAB", words):
                    status = args.run(args)
                self.assertEqual(status, 0, log.getvalue())
                self.assertIn("language part only", log.getvalue())
                self.assertEqual(File(path).activation_note, "fp32" if name == GRANITE else None)

    def test_cells(self):
        from ai_edge_litert.interpreter import Interpreter

        for name in MODELS[:3]:
            with self.subTest(name):
                c, weights = checkpoint(self.folder, name)
                c, marks, _ = marked_page(self.folder, replace(c, grid=(1, 1)))
                packed = graph.encoder(c, weights, marks)
                run = Interpreter(model_content=b"".join(packed.graph()), num_threads=1).get_signature_runner()
                rgb = np.random.default_rng(358).integers(256, size=(*c.image, 3), dtype="u1")
                rows = run(images=rgb[None].astype("f4")/255)["features"][0]
                vocab = read(self.folder, "tokenizer")["model"]["vocab"]
                fake = vocab["<fake_token_around_image>"]
                self.assertEqual(c.page, (fake, vocab["<global-img>"], *[c.image_id]*c.cells, fake))
                want = plain(rgb, weights, c)
                np.testing.assert_allclose(check_docling.reference(c, weights, rgb)[0], want, atol=1e-10)
                self.assertLess(np.linalg.norm(rows[2:-1]-want)/np.linalg.norm(want), .04)

    def test_faults(self):
        c, weights = checkpoint(self.folder, MODELS[2])
        c, marks, expected = marked_page(self.folder, replace(c, grid=(2, 2)))
        embed = read_hf.read_model(self.folder).weights["embed"]
        path = self.folder/"encoder"
        tiles, marked, shuffle, matrix = graph.tiles, graph.marked, graph.shuffle, graph.matrix

        def exchanged(g, c, images):
            return g.gather(tiles(g, c, images), g.integers([1, 0, 2, 3, 4]))

        def first(g, c, images):
            return g.gather(tiles(g, c, images), g.integers([4, 0, 1, 2, 3]))

        def missing(g, c, rows, marks):
            return g.slice(marked(g, c, rows, marks), [0, 1, 0], [1, c.slots-1, c.width])

        def other_order(g, c, x):
            cols = np.arange(c.hidden*c.factor**2).reshape(c.factor, c.factor, -1)
            return g.gather(shuffle(g, c, x), g.integers(cols.swapaxes(0, 1).ravel()), 2)

        def transposed(c, w, name):
            m = matrix(c, w, name)
            return m.T.copy().reshape(m.shape) if name == eye.PROJECTION else m

        for key, wrong, why in [("shuffle", other_order, "vector 0"), ("tiles", exchanged, "vector 0"),
                                ("tiles", first, "vector 0"), ("marked", missing, "page rows"),
                                ("matrix", transposed, "vector 0")]:
            with self.subTest(wrong.__name__), patch.object(graph, key, wrong):
                path.write_bytes(b"".join(graph.encoder(c, weights, marks).graph()))
                with self.assertRaisesRegex(Refused, why):
                    check_docling.verify(c, weights, expected, embed, [path], 1)

    def test_pil_tiles(self):
        from hashlib import sha256
        from ai_edge_litert.interpreter import Interpreter
        from fast.graph import Model

        # Both published PIL split_images methods with Pillow 13 Lanczos on
        # the seeded canvas after the fixed stretch, including the last view.
        expected = {
            (4, 3): "9007ceeca1585b3882204116a9a453c9ffd70baed73df2bb56a6545e9f1f99bf",
            (3, 4): "eb9e85d7f6536937cb2226b208b717e06e5d003a40764eb7a0e43c5ce3a8291d",
            (2, 2): "5a585308562f34ca5ff8e3cce8ac990ef9bb3e33d1687e68a0d8f88e4a88745a",
            (4, 2): "91cc02d54304ada631e98c46455d265986ca2282fe8a8c3c9b111f0fb9343ce4",
        }
        base, _ = checkpoint(self.folder, MODELS[0])
        for grid, digest in expected.items():
            with self.subTest(grid):
                c = replace(base, grid=grid)
                rgb = np.random.default_rng(42).integers(256, size=(*c.image, 3), dtype="u1")
                g = Model().graph("serving_default")
                x = g.tensor([1, *c.image, 3])
                y = graph.tiles(g, c, x)
                g.model.signature(g, {"x": x}, {"tiles": y})
                run = Interpreter(model_content=bytes(g.model.serialize()), num_threads=1).get_signature_runner()
                found = run(x=rgb[None].astype("f4")/255)["tiles"]
                self.assertEqual(sha256(np.rint(found*255).astype("u1").tobytes()).hexdigest(), digest)
                self.assertEqual(sha256(np.stack(list(check_docling.crops(c, rgb))).tobytes()).hexdigest(), digest)

    def test_reference_headers(self):
        from fast import contract
        from fast.minicpm_graph import statistics

        for name in MODELS:
            with self.subTest(name):
                folder = self.folder
                source = REFERENCE[name]
                for part in ("config", "preprocessor_config", "processor_config"):
                    write(folder, part, source[part])
                c = settings(folder)
                text, _, decoder = read_hf.read_settings(folder)
                self.assertEqual((c.grid, c.cells), ((4, 3), 81 if name == MODELS[2] else 64))
                headers = {key.replace("*", str(i)): (t, shape) for key, (t, shape, count) in source["tensors"].items() for i in range(count)}
                pixtral.Weights(c, {k: (folder, t, shape, 0) for k, (t, shape) in headers.items()})
                sizes = read_hf.shapes(decoder)
                for role in sizes:
                    key, _, shape, _ = read_hf.place(role, sizes, read_hf.DECODERS["llama"])
                    if role == "head" and text["tie_word_embeddings"]:
                        self.assertNotIn(key, headers)
                    else:
                        self.assertEqual(tuple(headers[key.replace("model.", "model.text_model.")][1]), shape)
                weights = {k: np.zeros(shape, "f4") for k, shape in c.shapes() if len(shape) == 1 or k == eye.TABLE}
                words = {word: i for i, word in enumerate(dict.fromkeys(c.replacement()))}
                ids = [c.image_id if word.startswith("<image>") else words[word]
                       for word in c.replacement() for _ in range(c.cells if word.startswith("<image>") else 1)]
                c = replace(c, page=tuple(ids))
                marks = {i: np.zeros(c.text, "f4") for i in ids if i != c.image_id}
                g = graph.build(c, weights, marks)
                self.assertEqual(g.shapes[g.sub.outputs[0]], [1, c.slots, decoder.hidden])
                self.assertLessEqual(max(contract.batch_width(g.shapes[op.outputs[0]]) for op in g.sub.operators), contract.WIDEST//2)
                self.assertLessEqual(statistics(g.model.schema)[0]["largest_bytes"], 256 << 20)

    def test_default_sequence_length(self):
        checkpoint(self.folder, GRANITE)
        outer = read(self.folder, "config")
        outer["scale_factor"] = outer["text_config"]["pixel_shuffle_factor"] = 2
        outer["vision_config"].update(scale_factor=2, image_size=364, patch_size=14, max_image_size=dict(longest_edge=364))
        write(self.folder, "config", outer | dict(image_seq_len=169))
        image = read(self.folder, "preprocessor_config")
        write(self.folder, "preprocessor_config", image | dict(max_image_size=dict(longest_edge=364)))
        (self.folder / "processor_config.json").unlink()
        default = settings(self.folder)
        self.assertEqual(default.cells, 169)
        for saved in ({}, dict(processor_class="Idefics3Processor")):
            write(self.folder, "processor_config", saved)
            self.assertEqual(settings(self.folder), default)
        write(self.folder, "processor_config", dict(processor_class="Idefics3Processor", image_seq_len=4))
        with self.assertRaisesRegex(Refused, "image_seq_len"):
            settings(self.folder)

    def test_repeated_settings(self):
        from fast import check_checkpoint

        checkpoint(self.folder, GRANITE)
        config = read(self.folder, "config")
        repeated = dict(hidden_size=128, rope_theta=42, use_resampler=False, qk_layer_norms=False,
                        pixel_shuffle_factor=config["scale_factor"], perceiver_config={}, freeze_lm_head=True)
        write(self.folder, "config", config | repeated)
        self.assertEqual(read_hf.read_settings(self.folder)[2].hidden, 64)
        self.assertEqual(check_checkpoint.decoder(config | repeated)["hidden_size"], 64)
        for key, wrong in (("use_resampler", True), ("qk_layer_norms", True), ("pixel_shuffle_factor", 7)):
            write(self.folder, "config", config | repeated | {key: wrong})
            with self.assertRaisesRegex(Refused, key):
                read_hf.read_settings(self.folder)

    def test_missing_tile_word(self):
        c, _ = checkpoint(self.folder, GRANITE)
        doc = read(self.folder, "tokenizer")
        word = "<row_4_col_2>"
        vocab = doc["model"]["vocab"]
        if word in vocab:
            vocab["unused"] = vocab.pop(word)
            doc["added_tokens"] = [t for t in doc["added_tokens"] if t["content"] != word]
            write(self.folder, "tokenizer", doc)
        tokenizer = metadata.Tokenizer(self.folder, len(vocab))
        page, (letters,) = replace(c, grid=(4, 2)).token_ids(tokenizer, [word])
        self.assertEqual(letters, [vocab[ch] for ch in word])
        self.assertIn(tuple(letters), [page[i:i+len(letters)] for i in range(len(page))])
        self.assertEqual(page.count(c.image_id), 9*c.cells)

    def test_library_names(self):
        from fast.library_names import REMARKS

        c, _ = checkpoint(self.folder, GRANITE)
        config = read(self.folder, "config")
        decoder = read_hf.read_settings(self.folder)[2]
        names = dict.fromkeys(REMARKS - {"architectures"}, "other")
        config["vision_config"].update(names)
        config["text_config"].update(names)
        write(self.folder, "config", config)
        self.assertEqual(read_hf.read_settings(self.folder)[2], decoder)
        self.assertEqual(settings(self.folder), c)

    def test_grid(self):
        self.assertEqual(eye.fitting_grids((4, 3), 81, 1024)[0], (4, 2))
        self.assertEqual(eye.fitting_grids((4, 3), 64, 512)[0], (2, 2))
        self.assertEqual(eye.fitting_grids((4, 3), 64, 192)[0], (1, 1))
        checkpoint(self.folder, MODELS[0])
        image = read(self.folder, "preprocessor_config")
        for split, length, grid in [(False, 128, (1, 1)), (True, 80, (3, 3)), (True, 96, (3, 3)), (True, 64, (2, 2))]:
            write(self.folder, "preprocessor_config", image | dict(do_image_splitting=split, size=dict(longest_edge=length)))
            self.assertEqual(settings(self.folder).grid, grid)
            self.assertEqual(settings(self.folder, (1, 1)).views, 1)

    def test_marks_in_short_context(self):
        from fast.pictures import Pictures

        checkpoint(self.folder, MODELS[0])
        media = Pictures(self.folder)
        # Both sets of cells fit. The marks push the larger one over the limit.
        text, _, decoder = read_hf.read_settings(self.folder)
        a = Namespace(automatic_cells=True, picture_grid=None, picture_bits=8, picture_forms=frozenset())
        decoder = media.configure(text, replace(decoder, cache=102), a)
        metadata.describe(self.folder, decoder, media=media)
        self.assertEqual(media.config.grid, (3, 3))
        self.assertEqual(media.config.slots, 40 + 18 + 3 + 3)
        self.assertLess(media.config.slots, media.context)
        a.picture_grid = (3, 3)
        decoder = media.configure(text, replace(decoder, cache=64), a)
        with self.assertRaisesRegex(Unusable, "--context 96"):
            metadata.describe(self.folder, decoder, media=media)

    def test_one_no_unties_the_output(self):
        checkpoint(self.folder, GRANITE)
        config = read(self.folder, "config")
        for outer, inner, tied in ((True, True, True), (True, False, False), (False, True, False), (False, None, False), (None, True, True)):
            with self.subTest(outer=outer, inner=inner):
                changed = copy.deepcopy(config) | dict(tie_word_embeddings=outer)
                changed["text_config"]["tie_word_embeddings"] = inner
                write(self.folder, "config", changed)
                self.assertIs(bool(read_hf.read_settings(self.folder)[0].get("tie_word_embeddings")), tied)
                if None not in (outer, inner):  # the check of the finished numbers takes the same flags
                    if tied:
                        check_rounding._original(self.folder)
                    else:  # this small checkpoint has no output matrix
                        self.assertRaisesRegex(Refused, "no output matrix", check_rounding._original, self.folder)
        write(self.folder, "config", config | dict(rope_theta=config["text_config"].get("rope_theta", 10000.) * 2))  # CodeFormulaV2: nobody reads the outer one
        read_hf.read_settings(self.folder)

    def test_settings(self):
        checkpoint(self.folder, MODELS[0])
        for file, section, key, value in [
            ("config", None, "new_projection", "other"),
            ("config", "text_config", "use_resampler", True),
            ("config", "text_config", "another_norm", "after"),
            ("config", "text_config", "qk_layer_norms", True),
            ("config", "text_config", "rope_interleaved", True),
            ("config", "text_config", "pixel_shuffle_factor", 3),
            ("config", "vision_config", "hidden_act", "gelu"),
            ("config", "vision_config", "another_factor", 3),
            ("config", "vision_config", "image_size", 28),
            ("processor_config", None, "image_seq_len", 17),
            ("preprocessor_config", None, "resample", 3),
            ("preprocessor_config", None, "do_image_splitting", 1),
            ("preprocessor_config", None, "image_std", [0]*3),
        ]:
            with self.subTest(key):
                before = read(self.folder, file)
                data = read(self.folder, file)
                (data[section] if section else data)[key] = value
                write(self.folder, file, data)
                with self.assertRaisesRegex(Refused, key):
                    settings(self.folder)
                write(self.folder, file, before)

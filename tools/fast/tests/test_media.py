"""Finished graphs for pictures and sound go into the file, and the chat puts their marks where the author's program does."""
import json
from pathlib import Path

import numpy as np

from fast import media, places, wholes
from fast.check_draft_source import check_ports
from fast.container import Container
from fast.errors import Refused
from fast.graph import FLOAT32, OP, Model
from tests.test_original import HIDDEN, Folder, run_model, write_original

GIVEN = {
    "picture": {"encoder": "eye.tflite", "adapter": "adapter.tflite", "height": 4, "width": 4, "mark": "(<image>./</image>)", "text": "<image_id>{number}</image_id>{mark}"},
    "sound": {"encoder": "ear.tflite", "rate": 16000, "frame": 160, "mark": "<audio>./</audio>", "text": "<|audio_start|>{mark}<|audio_end|>"},
    "between": "\n",
}


def through(path, name, given, made):
    """A graph with one step from the shape `given` to the shape `made`."""
    model = Model()
    g = model.graph("serving_default")
    x = g.tensor(given, FLOAT32, name)
    y = g.op(OP.MUL, [g.slice(g.reshape(x, [1, int(np.prod(given))]), [0, 0], [1, 1]), g.constant(np.ones(made[1:]), [1, *made[1:]])], made)
    model.signature(g, {name: x}, {"features": y})
    Path(path).write_bytes(model.serialize())


class Beside(Folder):
    def parts(self, more=places.COLUMNS, eye=24, **changes):
        through(self.folder / "eye.tflite", "images", [1, 4, 4, 3], [1, 7, eye])
        through(self.folder / "adapter.tflite", "features", [1, 7, 24], [1, 9, HIDDEN + more])
        through(self.folder / "ear.tflite", "audio", [1, 30, 160], [1, 5, HIDDEN + more])
        path = self.folder / "parts.json"
        path.write_text(json.dumps(GIVEN | changes))
        return path

    def written(self, *parts, **changes):
        write_original(self.folder, "qwen3_5_moe_text")
        path = self.folder / "new.litertlm"
        code, text = run_model(self.folder, path, "--threads", 1, "--bits", 4, "--context", 112, "--media", self.parts(*parts, **changes), "--no-test")
        return code, text, path

    def graphs(self, path):
        """{the kind of a graph: where the released command runs it, from the first choice on}"""
        return {s.model_type: s.items.get("backend_constraint") for s in Container(path).sections if s.kind == "TFLiteModel"}

    def test_a_file_with_both(self):
        code, text, path = self.written()
        self.assertEqual(code, 0, text)
        first = "gpu, cpu"
        self.assertEqual(self.graphs(path), {"tf_lite_prefill_decode": first, "tf_lite_embedder": None, "tf_lite_vision_encoder": first, "tf_lite_vision_adapter": first,
                                             "tf_lite_audio_encoder_hw": first})
        for drafter in ("copy", "trained"):
            with self.assertRaisesRegex(Refused, "experts need a text-only file"):
                check_ports(Container(path), drafter)

    def test_one_graph_that_looks_at_pictures(self):
        """Without an adapter the encoder makes the vectors of the language model itself."""
        alone = {k: v for k, v in GIVEN["picture"].items() if k != "adapter"}
        code, text, path = self.written(eye=HIDDEN + places.COLUMNS, picture=alone)
        self.assertEqual(code, 0, text)
        self.assertEqual(list(self.graphs(path)), ["tf_lite_prefill_decode", "tf_lite_embedder", "tf_lite_vision_encoder", "tf_lite_audio_encoder_hw"])
        path.unlink()
        with self.assertRaisesRegex(Refused, r"eye.tflite gives vectors of \[24\] numbers"):  # as short as those for an adapter
            self.written(picture=alone)

    def test_a_file_of_somebody_else_stays(self):
        from fast.media import own_file

        for other in (False, True):
            path = self.folder / f"{other}.litertlm"
            path.write_bytes(b"mine")
            with self.assertRaises(ValueError), own_file(path):
                if other:
                    (self.folder / "other").write_bytes(b"theirs")
                    (self.folder / "other").replace(path)
                raise ValueError("a check")
            self.assertEqual(path.exists(), other)

    def test_what_is_said_of_the_model(self):
        self.assertEqual(media.Media(self.parts()).note(wholes.TEXT_ONLY),
                         "The model also looks at pictures. The file gets its language part and the given graphs for pictures and sound.")


if __name__ == "__main__":
    import unittest
    unittest.main()

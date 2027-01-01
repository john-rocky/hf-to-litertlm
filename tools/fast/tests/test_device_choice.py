"""Who reads the text for the rounding when nobody names a device. Runs with and without PyTorch. Run with python -m unittest tests.test_device_choice."""
import argparse
import contextlib
import io
from types import SimpleNamespace
from unittest.mock import patch

from tests import test_layers_from as layers
from tests.test_expert_weights import checkpoint
from tests.test_layers_from import SPREAD, TEXT, small

from fast import device, device_choice, origin
from fast.container import Container
from fast.errors import Unusable

NEED = "Too little device memory. Allow at least 3 GB for one piece and the rounding."


def torch(cuda=False, mps=False):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda), backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))


def options(**changes):
    return SimpleNamespace(**dict(device="auto", rounding="text", bits=4, torch_cpu=False, room=None, layers_from=None) | changes)


class Choice(layers.Layers):
    vars().update({name: None for name in dir(layers.Layers) if name.startswith("test")})  # only its small models and its way to write

    def write(self, path, *args):
        # The shared helper adds --no-gpu. Exercise the automatic device with only the runtime tests turned off.
        from fast.model import add_model_command

        parser = argparse.ArgumentParser()
        add_model_command(parser.add_subparsers())
        a = parser.parse_args(["model", str(self.folder), str(path), "--threads", "1", "--context", "128", "--no-test", *map(str, args)])
        with contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(a.run(a), 0)
        return said.getvalue()

    def settled(self, a, have=None, gpu=False):
        said = io.StringIO()
        with patch.object(device_choice, "torch", have), patch.object(device_choice, "silent_gpu", return_value=gpu), contextlib.redirect_stdout(said):
            device_choice.settle(a)
        return a.device, said.getvalue()

    def test_settle(self):
        self.assertEqual(self.settled(options()), ("cpu", ""))
        self.assertIn("--with torch", self.settled(options(), gpu=True)[1])
        for have, name in ((torch(cuda=True, mps=True), "cuda"), (torch(mps=True), "mps"), (torch(), "cpu")):
            found, said = self.settled(options(), have)
            self.assertEqual((found, name in said), (name, name != "cpu"))
        for plain in (dict(rounding="plain"), dict(bits=8), dict(torch_cpu=True)):
            self.assertEqual(self.settled(options(**plain), torch(cuda=True)), ("cpu", ""))
        named = options(device="mps")
        self.assertEqual(self.settled(named, torch(cuda=True))[0], "mps")
        self.assertFalse(device_choice.processor(named, "of a test"))

    def test_unfit(self):
        good = dict(query_rank=0, sinks=(), parts=(), mixture=None)
        self.assertIsNone(device_choice.unfit(SimpleNamespace(**good), options()))
        for bad in (dict(query_rank=4), dict(sinks=(1,)), dict(mixture=object())):
            self.assertTrue(device_choice.unfit(SimpleNamespace(**good | bad), options()))
        looped = SimpleNamespace(**good | dict(parts=(1, 2)))
        self.assertIsNone(device_choice.unfit(looped, options()))
        self.assertTrue(device_choice.unfit(looped, options(kv_cache="int8")))

    def test_same_file(self):
        """Without a GPU, and with one that is too small, `auto` writes the very file of --device cpu."""
        small(self.folder)
        for n, form in enumerate((TEXT, SPREAD)):
            with self.subTest(form=form):
                self.write(self.old.with_stem(f"old{n}"), *form, "--device", "cpu")
                wanted = self.old.with_stem(f"old{n}").read_bytes()
                with patch.object(device_choice, "usable", return_value=None):
                    self.write(self.new.with_stem(f"new{n}"), *form)
                self.assertEqual(self.new.with_stem(f"new{n}").read_bytes(), wanted)
                with (patch.object(device_choice, "usable", return_value="cuda"), patch.object(device, "check"), patch.object(origin, "reading_words", self.words),
                      patch.object(device, "convert", side_effect=device.TooLittle(NEED))):
                    said = self.write(self.alone.with_stem(f"alone{n}"), *form, "--room", 2)
                self.assertIn("the processor, because the GPU has too little free memory", said)
                self.assertEqual(self.alone.with_stem(f"alone{n}").read_bytes(), wanted)
                self.assertFalse((self.folder / f"alone{n}.litertlm.layers").exists())
        self.assertIn("--device cuda --room 2", self.noted)

    real = staticmethod(origin.reading_words)
    noted = ""

    def words(self, a):
        found = self.real(a)
        self.noted += " ".join(map(str, found)) + "\n"
        return found

    def test_gpu_fills_after_planning(self):
        small(self.folder)
        self.write(self.old, *TEXT, "--device", "cpu")
        with (patch.object(device_choice, "usable", return_value="cuda"), patch.object(device, "check"),
              patch.object(device, "convert", side_effect=RuntimeError("CUDA out of memory"))):
            self.write(self.new, *TEXT)
        self.assertEqual(self.new.read_bytes(), self.old.read_bytes())

    def test_named_device_stops(self):
        small(self.folder)
        with (patch.object(device, "check"), patch.object(device, "convert", side_effect=device.TooLittle(NEED)), self.assertRaisesRegex(Unusable, "at least 3 GB")):
            self.write(self.new, *TEXT, "--device", "cuda")

    def test_experts_stay(self):
        """A chosen GPU gives way for a model with experts until their answers have been counted."""
        checkpoint(self.folder)
        with patch.object(device_choice, "usable", return_value="cuda"), patch.object(device, "check"), patch.object(device, "convert", side_effect=AssertionError):
            said = self.write(self.new, *TEXT, "--scales", "32")
        self.assertIn("the processor, because the experts", said)
        self.assertNotIn("--device", Container(self.new).system["made_with"])

    def test_reused_layers(self):
        """The rest of a file is read where its layers were read."""
        small(self.folder)
        self.write(self.old, *TEXT, "--device", "cpu")
        with patch.object(device_choice, "usable", return_value="cuda"):
            self.write(self.new, *TEXT, "--layers-from", self.old)
        a = options(layers_from=self.old)
        with patch("fast.layers_from.choices", return_value={"--device": "mps"}):
            device_choice.settle(a)
        self.assertEqual(a.device, "mps")

    def test_processor_options(self):
        for change in (dict(no_gpu=True), dict(loops="one")):
            self.assertEqual(self.settled(options(**change), torch(cuda=True))[0], "cpu")
            self.assertEqual(self.settled(options(device="cuda", **change), torch(cuda=True))[0], "cuda")  # the user named it
        self.assertEqual(self.settled(options(path="cpu"), torch(cuda=True))[0], "cuda")

    def test_missing_memory_api(self):
        with patch.object(device, "torch", SimpleNamespace(mps=SimpleNamespace())):
            with self.assertRaises(device.TooLittle):
                device.available("mps")

    def test_broken_torch(self):
        import builtins
        import runpy
        from fast import optional_torch

        load = builtins.__import__

        def broken(name, *args, **kwargs):
            if name == "torch":
                raise OSError("missing library")
            return load(name, *args, **kwargs)

        with patch("builtins.__import__", broken):
            self.assertIsNone(runpy.run_path(optional_torch.__file__, run_name="fast.check_optional")["torch"])

    def test_two_devices(self):
        from fast import layers_from, model_rounding
        from fast.errors import Refused

        a = options(device="cuda", device_chosen=True, origin={"made_with": "model --bits 4 --device cuda"})
        rounding = model_rounding.Rounding(a, [[1]])
        with patch.object(device, "convert", side_effect=device.TooLittle(NEED)), patch.object(model_rounding, "need_room"):
            rounding.on_device(None, None, None, True)
        note = a.origin["made_with"]
        self.assertIn("cuda", note)
        self.assertIn("cpu", note)
        with self.assertRaises(Refused):
            layers_from.choices(note)

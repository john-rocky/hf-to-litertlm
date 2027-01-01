"""Read and rewrite folded attention without the checkpoint settings."""
from fast.check import test_report
from fast.check_file import File
from fast.check_limits import retained
from fast.check_run import Program
from fast.plans import plan_for
from tests.latent_model import CLASSES, checkpoint
from tests.test_original import Folder, run_model


class FoldedFile(Folder):
    def test_round_trip(self):
        for kind in CLASSES:
            with self.subTest(kind=kind):
                settings, _ = checkpoint(self.folder, kind, initializer_range=.02)
                old, new = (self.folder / (kind + suffix + ".litertlm") for suffix in ("", "-new"))
                code, log = run_model(self.folder, old, "--bits", 4, "--context", 256, "--threads", 1,
                                      "--form", "attention.two_products")
                self.assertEqual(code, 0, log)
                look = plan_for(old, preview=True).report()
                self.assertEqual(look["config"]["heads"], settings["num_attention_heads"])
                self.assertEqual(look["config"]["latent"]["rank"], settings["kv_lora_rank"])
                self.assertEqual(look["config"]["latent"]["query"], settings["q_lora_rank"])
                plan = plan_for(old, ["attention.one_operator"])
                plan.write(new)
                self.assertTrue(plan.compare(new)["same"])
                graph = File(new).decoder
                for name in graph.signatures:
                    program = Program(graph, name)
                    widths = retained(program)
                    self.assertEqual(set(widths.values()), {settings["kv_lora_rank"]})
                report = test_report(old, new, threads=1, no_gpu=True)
                self.assertTrue(report["passed"], report["verdict"])
                checks = {line["name"]: line for line in report["checks"]}
                for name in ("weights", "logits", "control", "limits"):
                    self.assertTrue(checks[name]["passed"], checks[name])

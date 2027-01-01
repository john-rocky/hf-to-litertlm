"""Run a real prompt and greedy answer on the CPU, with token zero inside the prompt."""
import tempfile

import numpy as np

from fast.inkling_stored import decoder
from fast.read_hf import read_settings
from inkling_fixture import checkpoint
from test_original import Folder, run_model


PIECES = ["word7<unk>word4<|start|>word2", "word3<|start|>word4", "word5<|start|>word6"]


def check_runtime(test, path, config):
    import litert_lm as lm

    greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
    with tempfile.TemporaryDirectory() as cache, lm.Engine(
        str(path), backend=lm.Backend.CPU(thread_count=2), cache_dir=cache, max_num_tokens=config.cache
    ) as engine:
        with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=112) as session:
            prompt = []
            for part in PIECES:
                prompt.extend(engine.tokenize(part))
                session.run_prefill([part])
            words = session.run_decode().texts[0].split()
            answer = [engine.tokenize(word)[0] for word in words]
            test.assertEqual(len(answer), 112)
            test.assertGreater(len(set(answer)), 20)

        def score(parts):
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=8) as session:
                for part in parts:
                    session.run_prefill([part])
                return np.array(session.run_text_scoring([f"word{i}" for i in range(config.output-3)]).scores)

        parts = [PIECES[0], "<|start|>" + PIECES[1]]
        whole = "".join(parts)
        ids = engine.tokenize(whole)
        runtime = score(parts)
        np.testing.assert_allclose(runtime, score([whole]), atol=2e-5, rtol=0)

    # Recompute every decision in one causal pass, without the runtime's caches.
    reference = decoder(path, config)
    scores = reference.run(prompt + answer[:-1])
    rows = scores[len(prompt)-1:]  # a random model has near ties, and processors round differently
    np.testing.assert_array_less(rows.max(1) - rows[np.arange(len(answer)), answer], .02)
    last = decoder(path, config).run(ids)[-1]
    expected = last[3:] - np.log(np.exp(last).sum())
    np.testing.assert_allclose(runtime, expected, atol=.05, rtol=0)


class Written(Folder):
    def test_cpu(self):
        checkpoint(self.folder, separated=True)
        path = self.folder / "model.litertlm"
        code, log = run_model(self.folder, path, "--threads", 2, "--bits", 8, "--prompt-lengths", 8, "--context", 256)
        self.assertEqual(code, 0, log)
        self.assertIn("every byte as computed", log)
        check_runtime(self, path, read_settings(self.folder, 256)[2])

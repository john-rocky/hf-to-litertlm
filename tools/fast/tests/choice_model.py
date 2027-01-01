"""Small random byte-language models for CPU comparisons and timing."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fast import forms, metadata, pack
from fast.decoder import write_graph
from fast.expert_weights import Tables
from fast.quantize import GatedRouter, Kept, rounded
from fast.read_hf import shapes
from fast.record import ExpertConfig, Mixture
from tests.test_dense_inside import matrix
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import write_original
from tests.test_plain_mixtures import bank


def config(n=16, h=64, f=32, cache=256):
    layers = (0, 1)
    return ExpertConfig(layers=2, hidden=h, heads=4, kv_heads=2, head_dim=h // 4, ffn=f, vocab=259, cache=cache, theta=10000., norm_eps=1e-6,
                        prefill_input="tokens", expert_layers=layers, shared_layers=layers, gated_shared=layers, shared_width=f,
                        mixture=Mixture(n, 8, f, bits=4, block=32))


def write(folder, c, cases, prompt_logits=False):
    with TemporaryDirectory() as temp:
        place = write_original(Path(temp), "llama", vocab_size=c.vocab)
        byte_tokenizer(place / "tokenizer.json")
        sections = metadata.describe(place, c)[0]
    rng = np.random.default_rng(42)
    plain, banks, vectors = {}, {}, {}
    for name, shape in shapes(c).items():
        value = rng.normal(1. if name.endswith("norm") else 0., .3 / np.sqrt(c.hidden), shape).astype("f4")
        if value.ndim == 3:
            banks[name] = bank(name, value, folder)
        elif value.ndim == 1:
            vectors[name] = Kept(matrix(name, value[None], folder))
        else:
            plain[name] = matrix(name, value, folder)

    with ThreadPoolExecutor(1) as pool:
        tables = Tables(c.mixture, pool, 1)
        weights = dict(rounded(plain, 4, pool, output=8)) | vectors
        for name, b in banks.items():
            weights.update(tables.tables(name, b))
        for filename, switches in cases.items():
            form, _ = forms.choose(c, "", 4, switches=switches)
            form["prompt"].pop("prompt", None)
            if prompt_logits:
                form["prompt"]["end"] = "logits"
            graph = write_graph(c, form, (64, 16, 1))
            matrices = weights.copy()
            if "router.with_gate" in switches:
                for i in c.expert_layers:
                    name = f"{i}.expert_router"
                    matrices[name] = GatedRouter(weights[name], matrices.pop(f"{i}.shared_gate"))
            pack.write_file(folder / filename, graph, matrices, sections, runtime=forms.EXPERT_RUNTIME)

"""Regenerate dash_logits.json from the makers' CPU functions without loading their model."""
import ast
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests.dash_oracle import original_logits
from tests.test_ocr_dash import SOURCE, small


def load(file, *names):
    """Import just the inference functions, without the GPU and transformers imports."""
    path = SOURCE/(file+".py")
    tree = ast.parse(path.read_text())
    if "_Entmax15" in names:
        tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Entmax15")
        names = ("forward",)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            exec(compile(ast.Module([node], []), str(path), "exec"), globals())


def inputs(w, mark):
    rng = np.random.default_rng(546)
    ids = rng.integers(3, 250, size=504)
    ids[0], ids[1], ids[2:275] = 0, 268, 2
    if mark:
        ids[mark] = 268
    rows = w["model.embed_tokens.weight"][ids]
    rows[2:275] = rng.normal(0, .1, (273, 64))
    return ids, rows


def sample(w, mark):
    ids, rows = inputs(w, mark)
    page = SimpleNamespace(page_token_id=268, image_token_id=2, block_size=32, per_page_image_tokens=273,
                           q_proj=SimpleNamespace(weight=torch.zeros(1)), rope_page_span=0, _page_rope_diag_logged=True)
    page._page_rope_offsets = lambda *a: _page_rope_offsets(page, *a)
    cache = SimpleNamespace()
    prompt = torch.tensor(ids[None, :500])
    _uocr_dash_decode_allow(page, prompt, cache)
    domain = torch.ones(1, len(ids), 16, dtype=torch.bool)
    for i in range(500, len(ids)):
        cache.get_seq_length = lambda: i
        domain[:, i] = _uocr_dash_decode_allow(page, torch.tensor(ids[None, i:i+1]), cache)

    def phases(n, answer):
        tok, pg = _build_page_rope_pos(page, torch.tensor(ids[None]), n)
        return np.column_stack((tok.numpy()[0, :, None]/10000**(np.arange(7)/7), pg.numpy()[0]))

    def route(q, k, cls, answer):
        router = SimpleNamespace(block_size=32, local_blocks=4, stage0="head_cls", q_chunk=2048, head_cls=torch.tensor(cls))
        raw = _block_scores_infer(router, torch.tensor(q[None]), torch.tensor(k[None]), torch.arange(len(k))[None], 16)
        p = dict(idx_scale=32., topm=16, K=12, floor=.0001, sigma=1.)
        index, bias, valid = _infer_route_select(raw, domain, p)
        blocks = np.full((len(k), 16), -np.inf)
        np.put_along_axis(blocks, index.numpy()[0], np.where(valid.numpy()[0], bias.numpy()[0], -np.inf), 1)
        slots = np.arange(len(k))
        return np.where(slots > slots[:, None]-128, 0., blocks[:, slots//32])

    scores = original_logits(w, rows, mark, phases, route, guard=False)
    state = dict(scanned=0, marker_cum=0, page_len=0)
    result = {}
    for i in (127, 255, 498, 499, 500, 501, 502, 503):
        logits = torch.tensor(scores[i])
        _uocr_page_count_guard(logits, ids[500:i+1].tolist(), 1, 268, 1, 0, state)
        result[i] = [round(float(x), 6) if np.isfinite(x) else None for x in logits.numpy()]
    return result


def generate():
    global _ACT_CLAMP, _SCORE_NEG, _ENTMAX_NEG, _entmax15
    _ACT_CLAMP, _SCORE_NEG, _ENTMAX_NEG = 1e4, -1e9, -1e4
    load("_sparse_base_impl", "_build_page_rope_pos", "_page_rope_offsets")
    load("modeling_unlimitedocr", "_uocr_dash_decode_allow", "_uocr_page_count_guard")
    load("modeling_deepseekv2", "_block_scores_infer", "_infer_route_select")
    load("dash_attention", "_make_ix_like", "_entmax_threshold_and_support")
    load("dash_attention", "_Entmax15")
    ctx = SimpleNamespace(save_for_backward=lambda y: None)
    _entmax15 = lambda x, dim: forward(ctx, x, dim)
    with tempfile.TemporaryDirectory() as folder:
        _, w, _ = small(Path(folder))
    data = {str(mark): sample(w, mark) for mark in (None, 501)}
    Path(__file__).with_name("dash_logits.json").write_text(json.dumps(data, allow_nan=False)+"\n")


if __name__ == "__main__":
    try:
        import torch
        import torch.nn.functional as F
    except ModuleNotFoundError:
        from tests.dash_numpy import torch, F

    generate()

#!/usr/bin/env python3
"""Export a pinned text encoder as fixed-length LiteRT signatures."""
import argparse
import csv
import hashlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "embedding_engine_work"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(ROOT / "granite_embed_work"))
from embedding_engine_common import Lookup
from encoder_split import engine_text_parts, require_prefix
from convert_granite_embedding_r2 import Embedder as ModernBertClsEmbedder


def read(root, name, default=None):
    path = root / name
    return json.loads(path.read_text()) if path.is_file() else default


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_card(card, spec):
    """Cross-check explicit card declarations; comparisons in benchmark tables have other subjects."""
    intro = re.split(r"(?im)^#{1,3} (?:results|evaluation|benchmarks?)\b", card)[0]
    facts = {}
    if spec["kind"] in ("dense", "static", "wemm"):
        if re.search(r"\b(?:unnormalized|un-normalized) (?:output )?embeddings\b", intro, re.I):
            require(not spec["normalize"], "card declares unnormalized embeddings")
            facts["normalize"] = False
        for mode in re.findall(r"\b(cls|mean|last[ -]token) pooling\b", intro, re.I):
            mode = mode.lower().replace(" ", "").replace("-", "")
            require(mode == spec["pooling"], f"card declares {mode} pooling, config declares {spec['pooling']}")
            facts["pooling"] = mode
        for n in re.findall(r"(?:max(?:imum)? (?:sequence|input) length)\s*[:|=]\s*(\d+)", intro, re.I):
            require(int(n) == spec["max_length"], "card and encoder input length disagree")
            facts["max_length"] = int(n)
        for n in re.findall(r"(?:output dimensionality|embedding dimension)\s*[:|=]\s*(\d+)", intro, re.I):
            require(int(n) == spec["dimension"], "card and encoder output dimension disagree")
            facts["dimension"] = int(n)
        match = re.search(r"([\d,]+)\s*[×x]\s*(\d+) token embedding table", intro, re.I)
        if match:
            facts["table_rows"], dim = map(lambda n: int(n.replace(",", "")), match.groups())
            require(dim == spec["dimension"], "card and config disagree on token table width")
            facts["dimension"] = dim
        if re.search(r"\b(?:L2[- ]normalized|unit[- ]norm) (?:output )?embeddings\b", intro, re.I):
            require(spec["normalize"], "card declares normalized embeddings, config omits Normalize")
            facts["normalize"] = True
    else:
        for key in ("logit_shift", "position_top_k", "vocab_fold"):
            match = re.search(rf"\b{key}\s*=\s*([\w.]+)", card)
            require(match and match[1] == str(spec[key]), f"card/config disagreement for {key}")
            facts[key] = spec[key]
        limits = re.search(r"Max lengths[^\n]*?query\s+(\d+),\s*document\s+(\d+)", card, re.I)
        if not limits:
            shared = re.search(r"Maximum sequence length\s*\|\s*([\d,]+)", card, re.I)
            require(shared and int(shared[1].replace(",", "")) == spec["query_max_length"] == spec["max_length"],
                    "card and role-specific length limits disagree")
            facts.update(query_max_length=spec["query_max_length"], document_max_length=spec["max_length"])
            return facts
        require(tuple(map(int, limits.groups())) == (spec["query_max_length"], spec["max_length"]),
                "card and custom role-specific length limits disagree")
        facts["query_max_length"], facts["document_max_length"] = map(int, limits.groups())
    return facts


def read_contract(root, kind):
    cfg = read(root, "config.json")
    modules = read(root, "modules.json", [])
    types = [m["type"].split(".")[-1] for m in modules]
    card = (root / "README.md").read_text()
    st_config = read(root, "config_sentence_transformers.json", {})
    prompts = st_config.get("prompts", {})
    spec = dict(kind=kind, prompts=prompts, default_prompt_name=st_config.get("default_prompt_name"),
                modules=types)
    if kind == "select":
        pool = read(root, "pooling_config.json", {})
        require(cfg.get("model_type") == "modernbert" and pool.get("pooling") == "attention"
                and "SentenceCompressor.from_checkpoint" in card, "unsupported selector")
        return dict(kind=kind, author_revision=LEAN_REV, pooling="multi-head sentence attention", max_sentences=26,
                    max_length=512, lengths=[256, 512], num_heads=pool["num_heads"])
    if kind == "static":
        require(cfg["model_type"] == "model2vec" and types in (
            [], ["StaticEmbedding"], ["StaticEmbedding", "Normalize"]
        ), "expected a model2vec lookup and optional Normalize")
        if types:
            require(("Normalize" in types) == cfg["normalize"], "conflicting normalization")
        require("staticmodel" in card.lower(), "card does not identify a StaticModel")
        spec.update(pooling="mean", normalize=cfg["normalize"], dimension=cfg["hidden_dim"],
                    max_length=cfg["max_length"])
    elif kind == "wemm":
        spec.update(pooling="lasttoken", normalize=True, dimension=cfg["embedding_dimension"],
                    max_length=cfg["embedding_inference"]["max_tokens"],
                    bos_ids=WEMM_BOS, eos_ids=WEMM_EOS)
    elif kind == "dense":
        require(all(m["type"] == "sentence_transformers.models." + t
                    and not Path(m["path"]).is_absolute() and ".." not in Path(m["path"]).parts
                    for m, t in zip(modules, types)), "unsupported sentence-transformers module path")
        require(types in (["Transformer", "Pooling"], ["Transformer", "Pooling", "Normalize"]),
                f"No supported sentence pooling stack: modules={types}, backbone={cfg.get('architectures')}, "
                f"token width={cfg.get('hidden_size')}, max_position_embeddings={cfg.get('max_position_embeddings')}, "
                f"prompts={prompts}. Sentence normalization and output size are undeclared. "
                "Token states alone do not declare a sentence vector.")
        pool = read(root / modules[1]["path"], "config.json")
        flags = [k[13:].removesuffix("_tokens").removesuffix("_token")
                 for k, v in pool.items() if k.startswith("pooling_mode_") and v]
        mode = pool.get("pooling_mode", flags)
        modes = [mode] if isinstance(mode, str) else mode
        require(not flags or flags == list(modes), "conflicting pooling config fields")
        require(pool.get("word_embedding_dimension", pool.get("embedding_dimension", cfg["hidden_size"])) == cfg["hidden_size"],
                "pooling and backbone dimensions disagree")
        require(len(modes) == 1 and modes[0] in ("cls", "mean", "lasttoken"),
                f"unsupported pooling declaration: {modes}")
        require(not any(prompts.values()) or pool.get("include_prompt", True),
                "pooling excludes a host-supplied prompt and needs its length")
        limits = [cfg["max_position_embeddings"]]
        for fn, key in [("sentence_bert_config.json", "max_seq_length"),
                        ("tokenizer_config.json", "model_max_length")]:
            if n := read(root, fn, {}).get(key):
                limits.append(n)
        spec.update(pooling=modes[0], normalize="Normalize" in types, max_length=min(limits),
                    dimension=cfg["hidden_size"])
    else:
        require(cfg.get("auto_map", {}).get("AutoModel") == "modeling_splade.SpladeModel"
                and cfg["vocab_fold"] == "case_space", "unrecognized SPLADE head or fold")
        require(types == ["SpladeSTModule"] and modules[0]["type"] == "custom_st.SpladeSTModule",
                "unexpected SPLADE module stack")
        for key in ("query", "document"):
            require(prompts.get(key) == cfg[key + "_prefix"] and prompts[key] in card,
                    f"conflicting {key} prefix")
        spec.update(pooling="position top-k then max", normalize=False, dimension=cfg["vocab_size"],
                    max_length=cfg["doc_max_length"], query_max_length=cfg["query_max_length"],
                    add_prefix_space=cfg.get("add_prefix_space", False), logit_sigma=cfg.get("logit_sigma", 1),
                    logit_shift=cfg["logit_shift"], position_top_k=cfg["position_top_k"],
                    vocab_fold=cfg["vocab_fold"])
    truncation = read(root, "tokenizer.json").get("truncation") or {}
    spec["tokenizer_segment_limit"] = truncation.get("max_length")
    spec["card"] = check_card(card, spec)
    return spec


class Pool(nn.Module):
    def __init__(self, spec, body=None, validity_column=False):
        super().__init__()
        self.body = body
        self.mode = spec["pooling"]
        self.normalize = spec["normalize"]
        self.validity_column = validity_column

    def forward(self, embeddings, input_mask):
        mask = input_mask.bool().unsqueeze(-1)
        rows = torch.where(mask, embeddings, 0.)
        if self.validity_column:
            mask = mask & (rows[..., -1:] > 0)
            rows = rows[..., :-1]
        if self.body is not None:
            attention = input_mask.int()
            if self.body.config.model_type == "bert":
                attention = torch.where(input_mask[:, None, None, :].bool(), 0., -10000.)
            rows = self.body(inputs_embeds=rows, attention_mask=attention).last_hidden_state
        if self.mode == "mean":
            out = torch.where(mask, rows, 0.).sum(1) / mask.sum(1).clamp_min(1)
        elif self.mode == "lasttoken":
            pos = (input_mask.sum(1).int() - 1).clamp_min(0)
            out = torch.index_select(rows[0], 0, pos)
        else:
            out = rows[:, 0]
        return F.normalize(out, dim=-1) if self.normalize else out


class Fused(nn.Module):
    def __init__(self, table, encoder):
        super().__init__()
        self.table = table
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        return self.encoder(self.table(input_ids), attention_mask)


def special_ids(root, kind):
    if kind == "wemm":
        return WEMM_BOS, WEMM_EOS
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    if kind == "static":  # StaticModel disables post-processing.
        return [], []
    raw = tok.encode("test", add_special_tokens=False).ids
    e = tok.encode("test")
    start = e.special_tokens_mask.index(0)
    require(e.ids[start:start + len(raw)] == raw, "unsupported tokenizer post-processor")
    require(e.special_tokens_mask.count(0) == len(raw), "tokenizer inserts interior special tokens")
    return e.ids[:start], e.ids[start + len(raw):]


def engine_tokenizer(root, directory):
    source = root / "tokenizer.json"
    config = read(root, "tokenizer.json")
    padding = config.get("padding") or {}
    if not isinstance(padding.get("strategy"), dict) and not padding.get("pad_to_multiple_of"):
        return source
    # The HF reference disables fixed batch padding for single texts. Otherwise
    # the engine inserts its EOS *after* those PADs and attends to every one.
    config["padding"] = None
    target = directory / "engine-tokenizer.json"
    write_json(target, config)
    return target


def pack(root, out, embedder, encoder, kind, bundle):
    tokenizer = engine_tokenizer(root, out)
    bos, eos = special_ids(root, kind)
    require(kind == "wemm" or (len(bos) <= 1 and len(eos) <= 1), "unsupported multi-token boundary")
    meta = "embedding_model_type { generic_model {} }\n"
    for key, ids in [("bos", bos), ("eos", eos)]:
        if ids:
            fields = " ".join(f"ids: {i}" for i in ids)
            meta += f"{key}_token {{ token_ids {{ {fields} }} }}\n"
    path = out / "embedding_metadata.textproto"
    path.write_text(meta)
    subprocess.run(["bash", str(ENGINE / "pack_granite_embedding_r2.sh"), str(out),
                    str(embedder), str(encoder), str(tokenizer), str(bundle),
                    str(path)], check=True, env={**os.environ, "BUILDER_PY": sys.executable})
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    sections = read_litertlm_header(str(bundle), sys.stdout).SectionMetadata()
    with bundle.open("rb") as stream:
        for i in range(sections.ObjectsLength()):
            section = sections.Objects(i)
            if section.DataType() == AnySectionDataType.HF_Tokenizer_Zlib:
                stream.seek(section.BeginOffset())
                actual = stream.read(section.EndOffset() - section.BeginOffset())
                require(zlib.decompress(actual[8:]) == tokenizer.read_bytes(), "tokenizer bytes changed")
                return
    raise ValueError("bundle lacks HF tokenizer")


def export(module, signatures, path):
    import litert_torch
    converter = litert_torch
    for name, kw in signatures:
        converter = converter.signature(name, module.eval(), sample_kwargs=kw)
    converter.convert().export(str(path))
    print(path.name, path.stat().st_size, flush=True)


def samples(lengths):
    for s in lengths:
        ids = torch.ones(1, s, dtype=torch.int32)
        mask = ids.clone()
        mask[:, s // 2:] = 0
        yield s, ids, mask


def export_pair(root, out, spec, table, enc, lengths):
    lookup = Lookup(table)
    fused = Fused(table, enc)
    if (isinstance(enc, Pool) and type(enc.body).__name__ == "ModernBertModel"
            and enc.mode == "cls" and enc.normalize):
        fused = ModernBertClsEmbedder(enc.body, enc.body.config.sliding_window)
    plain = out / "plain-fp32.tflite"
    export(fused, [(f"embed_{s}", dict(input_ids=i, attention_mask=m))
                   for s, i, m in samples(lengths)], plain)
    embedder = out / "embedder-fp32.tflite"
    encoder = out / "encoder-fp32.tflite"
    export(lookup, [("embedder", dict(token=torch.ones(1, dtype=torch.int32)))], embedder)
    export(enc, [(f"encoder_{s}", dict(embeddings=lookup(i[0, :1]).detach().expand(1, s, -1).contiguous(), input_mask=m.float()))
                     for s, i, m in samples(lengths)], encoder)
    pack(root, out, embedder, encoder, spec["kind"], out / "fp32.litertlm")


def convert(root, out, spec, lengths):
    if spec["kind"] == "wemm":
        export_wemm(root, out, lengths, "fp32")
    elif spec["kind"] == "static":
        from model2vec import StaticModel
        model = StaticModel.from_pretrained(str(root))
        require(model.dim == spec["dimension"] and model.normalize == spec["normalize"]
                and model.max_length == spec["max_length"]
                and len(model.embedding) == spec["card"].get("table_rows", len(model.embedding)),
                "StaticModel and repo disagree")
        weights = torch.from_numpy(model.embedding.copy()).float()
        require(model.token_mapping is None and model.weights is None,
                "weighted or clustered token tables are unsupported")
        unk = model.unk_token_id
        validity = unk is not None and not model.normalize
        if unk is not None:
            weights[unk] = 0  # StaticModel discards unknown IDs.
        enc = Pool(spec, validity_column=validity)
        if validity:
            flag = torch.ones(len(weights), 1)
            flag[unk] = 0
            weights = torch.cat((weights, flag), 1)
        table = nn.Embedding.from_pretrained(weights)
        export_pair(root, out, spec, table, enc, lengths)
    else:
        convert_transformer(root, out, spec, lengths)


def modern_masks(attention_mask, window):
    positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
    distance = (positions - positions[:, None]).abs()
    valid = attention_mask.bool()[:, None, None, :]
    local = (valid & (distance <= window)) | (distance == 0)
    return {"full_attention": torch.where(valid, 0., float("-inf")),
            "sliding_attention": torch.where(local, 0., float("-inf"))}


def block_attention(module, query, key, value, attention_mask, scaling, **kwargs):
    """Split queries while preserving the complete key set permitted by each layer."""
    length = query.shape[-2]
    if length <= 512:
        result = F.scaled_dot_product_attention(query, key, value, attention_mask, scale=scaling)
        return result.transpose(1, 2).contiguous(), None
    chunks = []
    for start in range(0, length, 512):
        end = min(start + 512, length)
        left, right = 0, length
        mask = attention_mask
        if module.sliding_window is not None:
            radius = module.config.sliding_window
            left, right = max(0, start - radius), min(length, end + radius)
            q = torch.arange(start, end, device=query.device)[:, None]
            k = torch.arange(left, right, device=query.device)
            mask = (attention_mask[..., left:right] & ((q-k).abs() <= radius)) | (q == k)
        bias = torch.where(mask, 0., float("-inf"))
        chunks.append(F.scaled_dot_product_attention(query[:, :, start:end], key[:, :, left:right],
                                                     value[:, :, left:right], bias, scale=scaling))
    return torch.cat(chunks, dim=2).transpose(1, 2).contiguous(), None


class ModernBertRows(nn.Module):
    """Let the author's MLM head consume gathered embeddings and explicit SDPA masks."""
    def __init__(self, body):
        super().__init__()
        self.body = body
        self.window = body.config.sliding_window

    def forward(self, input_ids, attention_mask, **kwargs):
        if input_ids.shape[1] > 512:
            valid = attention_mask.bool()[:, None, None, :]
            masks = {"full_attention": valid, "sliding_attention": valid}
        else:
            masks = modern_masks(attention_mask, self.window)
        return self.body(inputs_embeds=input_ids, attention_mask=masks, **{
            k: v for k, v in kwargs.items() if k != "inputs_embeds"})


class PrefixTable(nn.Module):
    def __init__(self, table, prefix_ids):
        super().__init__()
        self.table = table
        self.query_id, self.doc_id = prefix_ids

    def forward(self, ids):
        marker = (ids == self.query_id) | (ids == self.doc_id)
        return torch.cat((self.table(ids), marker.unsqueeze(-1).float()), dim=-1)


class SparseRows(nn.Module):
    def __init__(self, model, split_prefix_length):
        super().__init__()
        self.model = model
        self.split_prefix_length = split_prefix_length

    def forward(self, embeddings, input_mask):
        valid = input_mask.bool()
        rows = torch.where(valid.unsqueeze(-1), embeddings, 0.)
        # Both added prefixes include their trailing space. A following lstrip
        # token can consume that space and split the prefix. The author's offset
        # test then excludes the split prefix AND that first overlapping token.
        end = torch.where(rows[:, 1, -1:] > 0, 1, self.split_prefix_length)
        pos = torch.arange(rows.shape[1], device=rows.device)
        keep = valid & ((pos == 0) | (pos > end))
        if rows.shape[1] <= 512:
            weights = self.model._token_weights(rows[..., :-1], input_mask)
            return torch.where(keep.unsqueeze(-1), weights, 0.).amax(1)
        # Vocabulary logits occupy over 1.5 GiB at 8192 tokens. Max pooling
        # commutes with a max across consecutive blocks of token positions.
        hidden = self.model.model(rows[..., :-1], input_mask).last_hidden_state
        cfg = self.model.config
        blocks = []
        for start in range(0, rows.shape[1], 256):
            stop = start + 256
            logits = self.model.decoder(self.model.head(hidden[:, start:stop]))
            weights = torch.log1p(F.relu(logits - cfg.logit_shift) / cfg.logit_sigma)
            cutoff = weights.topk(cfg.position_top_k, dim=-1).values[..., -1:]
            active = keep[:, start:stop, None] & (weights >= cutoff)
            blocks.append(torch.where(active, weights, 0.).amax(1))
        return torch.stack(blocks).amax(0)


def convert_transformer(root, out, spec, lengths):
    from transformers import AutoModel
    sparse = spec["kind"] == "splade"
    model = AutoModel.from_pretrained(str(root), trust_remote_code=sparse, dtype=torch.float32,
                                      attn_implementation="sdpa" if sparse else "eager").cpu().eval()
    table = model.get_input_embeddings()
    if sparse:
        from litert_torch import fx_infra
        from litert_torch.backend.experimental import torch_tfl
        # Use LiteRT TOPK_V2. The default JAX lowering leaves STABLEHLO_SORT,
        # which the CPU interpreter cannot execute.
        op = torch.ops.aten.topk.default
        fx_infra.decomp.update_pre_lower_decomp({op: torch_tfl.decomps[op]})
        tokenizer = model._get_tokenizer()
        prefixes = list(spec["prompts"].values())
        ids = [tokenizer.encode(p, add_special_tokens=False) for p in prefixes]
        require(len(ids) == 2 and all(len(row) == 1 for row in ids),
                "prefix offset mask needs single added prefix tokens")
        fallback = [tokenizer(p + tokenizer.mask_token, return_offsets_mapping=True,
                              return_special_tokens_mask=True) for p in prefixes]
        excluded = [[i for i, ((start, _), special) in enumerate(zip(
            e.offset_mapping, e.special_tokens_mask)) if start < len(p) and not special]
                    for p, e in zip(prefixes, fallback)]
        require(excluded[0] == excluded[1] and excluded[0] == list(range(1, len(excluded[0])+1)),
                "unsupported split prefix offsets")
        table = PrefixTable(table, [x[0] for x in ids])
        if max(lengths) > 512:
            from transformers import AttentionInterface
            AttentionInterface.register("encoder_block_sdpa", block_attention)
            model.config._attn_implementation = "encoder_block_sdpa"
        model.model = ModernBertRows(model.model)
        encoder = SparseRows(model, len(excluded[0]))
        np.save(out / "fold-index.npy", model.vocab_fold_index.cpu().numpy())
    else:
        encoder = Pool(spec, model)
    export_pair(root, out, spec, table, encoder, lengths)


def export_wemm(root, out, lengths, form):
    from wemm_writer import write_graphs
    write_graphs(root, out, lengths, form)
    pack(root, out, out / f"embedder-{form}.tflite", out / "encoder-fp32.tflite",
         "wemm", out / f"{form}.litertlm")


def quantize_pair(root, out, spec):
    if spec["kind"] == "wemm":
        export_wemm(root, out, spec["lengths"], "int8")
        return
    from ai_edge_quantizer import qtyping
    from embedding_engine_common import quantize

    sparse = spec["kind"] == "splade"
    # For mean-pooled BERT, store the largest table in int8 and retain the
    # encoder precision. Small errors in every token state enter that mean.
    lookup_only = spec["kind"] == "static" or (spec["kind"] == "dense" and spec["pooling"] == "mean")

    def recipe(manager):
        op = qtyping.TFLOperationName
        if not lookup_only:
            manager.add_weight_only_config(regex=fc_scope, operation_name=op.FULLY_CONNECTED, num_bits=8)
        if not sparse:
            manager.add_dynamic_config(regex=".*", operation_name=op.EMBEDDING_LOOKUP, num_bits=8,
                                       granularity=qtyping.QuantGranularity.CHANNELWISE)

    names = ["plain"]
    if not sparse:
        names.append("embedder")
    if not lookup_only:
        names.append("encoder")
    for name in names:
        fc_scope = sparse_fc_scope(out / f"{name}-fp32.tflite", spec["dimension"]) if sparse else ".*"
        quantize(str(out / f"{name}-fp32.tflite"), str(out / f"{name}-int8.tflite"), recipe)
    encoder = out / ("encoder-fp32.tflite" if lookup_only else "encoder-int8.tflite")
    pack(root, out, out / ("embedder-fp32.tflite" if sparse else "embedder-int8.tflite"), encoder, spec["kind"], out / "int8.litertlm")



def sparse_fc_scope(path, vocab):
    """Select FC outputs by graph shape, including generated or anonymous op names."""
    import mmap
    from ai_edge_litert import schema_py_generated as fb
    names, decoders = set(), set()
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = fb.Model.GetRootAsModel(buf, 0)
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            found = False
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != fb.BuiltinOperator.FULLY_CONNECTED:
                    continue
                tensor = graph.Tensors(op.Outputs(0))
                name = tensor.Name().decode()
                if tensor.Shape(tensor.ShapeLength() - 1) == vocab:
                    decoders.add(name)
                    found = True
                else:
                    names.add(name)
            require(found, "cannot identify vocabulary decoder in signature")
    require(names and names.isdisjoint(decoders), "ambiguous FC scopes")
    return "^(?:" + "|".join(re.escape(n) for n in sorted(names)) + ");$"


def audit_int8(path, sparse_vocab=None):
    """Inspect stored weights. A float-only rewrite cannot qualify as int8."""
    import mmap
    from ai_edge_litert import schema_py_generated as fb

    counts = dict(int8_fc=0, float_fc=0, int8_lookup=0, float_lookup=0, float_decoder=0)
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = fb.Model.GetRootAsModel(buf, 0)
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            dequant = {}
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
                if code == fb.BuiltinOperator.DEQUANTIZE:
                    dequant[op.Outputs(0)] = op.Inputs(0)
                if code not in (fb.BuiltinOperator.FULLY_CONNECTED, fb.BuiltinOperator.EMBEDDING_LOOKUP):
                    continue
                weight = graph.Tensors(dequant.get(op.Inputs(1), op.Inputs(1)))
                integer = weight.Type() == fb.TensorType.INT8
                if code == fb.BuiltinOperator.EMBEDDING_LOOKUP:
                    counts["int8_lookup" if integer else "float_lookup"] += 1
                    require(not sparse_vocab or weight.Type() == fb.TensorType.FLOAT32,
                            "sparse token table must remain float")
                else:
                    counts["int8_fc" if integer else "float_fc"] += 1
                    output = graph.Tensors(op.Outputs(0))
                    if output.Shape(output.ShapeLength() - 1) == sparse_vocab:
                        require(weight.Type() == fb.TensorType.FLOAT32, "sparse decoder must remain float")
                        counts["float_decoder"] += 1
    require(counts["int8_fc"] + counts["int8_lookup"] > 0, "no int8 weights in candidate")
    if sparse_vocab:
        require(counts["float_decoder"] and counts["int8_fc"], "incomplete FC-only recipe")
    return counts


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Reviewed single-turn framing at aa20360939990e711569a70294d68fe2ddef4094.
WEMM_BOS = [248045, 846, 198]  # <|im_start|>user\n
WEMM_EOS = [248046, 248077]    # <|im_end|><embedding>
WEMM_FILES = read(ROOT / "encoder_work", "wemm-reviewed.json")


def verify_wemm(root):
    for name, digest in WEMM_FILES.items():
        require((root / name).is_file() and file_hash(root / name) == digest,
                f"unreviewed WeMM file: {name}")


def detect_kind(root):
    cfg = read(root, "config.json", {})
    modules = [m["type"].split(".")[-1] for m in read(root, "modules.json", [])]
    if cfg.get("model_type") == "qwen3_5" and "WeMMTransformer" in modules:
        verify_wemm(root)
        return "wemm"
    if cfg.get("model_type") == "model2vec":
        return "static"
    if cfg.get("auto_map", {}).get("AutoModel") == "modeling_splade.SpladeModel":
        # A config or class name alone cannot authorize execution of downloaded Python.
        reviewed = {
            ("e2ef6d430566bad1f290ed1f431c129e58a46fa684187ce1307280a5e45e2863",
             "ccb743ace9b264ee762b3eb65027c9d57ea3124dedaa59c3421d5153491e9fcf"),
            ("58771906fd70f37ccb33abf85a5e780dbdca25874cae424e057c2a90b205be6e",
             "cdfc1b9367da88f59dfda59502ee6f209fb279a61f0f8431e75503aaa49aa456"),
        }
        require((file_hash(root / "modeling_splade.py"), file_hash(root / "custom_st.py")) in reviewed
                and cfg["auto_map"] == {"AutoModel": "modeling_splade.SpladeModel",
                                        "AutoConfig": "modeling_splade.SpladeConfig"},
                "unreviewed custom SPLADE code")
        return "splade"
    if "Pooling" in modules:
        return "dense"
    if cfg.get("model_type") == "modernbert" and all((root / name).is_file() for name in
            ("pooling_config.json", "pooling_head.pt", "classifier.pt")):
        # The pinned reference loads both state dictionaries without an explicit weights_only argument.
        reviewed_heads = {
            ("ee05f2daac2338897c8757fc98034a566b2aaea92cdd905a1ffd2e8fa06c33a2",
             "21c2979399d2bbf1b8e688f89d58b582bb0320c43aa253b799e028a1aa9178f4"),
            ("bd352d8c190a2e5a733a131b1d8ecdae4585c1d500f9e421b71a159aa9403e91",
             "c24245ed6fa3b4611df7e52bf222388ae59886a3cde44a83abdbcfcf04d3f4a9"),
        }
        require((file_hash(root / "classifier.pt"), file_hash(root / "pooling_head.pt")) in reviewed_heads,
                "unreviewed LEAN selector heads")
        return "select"
    raise ValueError(f"unsupported encoder contract: model_type={cfg.get('model_type')}, modules={modules}")


@dataclass
class Case:
    item: int
    text: str
    ids: list
    truncated: list
    ref: np.ndarray
    role: str
    prefix: str
    unfolded: np.ndarray | None = None
    insert_special_tokens: bool = True


def prepare_texts(spec, rows):
    texts = []
    for row in rows:
        role, text = row["role"], row["text"]
        prefix = spec["prompts"].get(role, spec["prompts"].get(spec["default_prompt_name"]))
        require(prefix is not None or not any(spec["prompts"].values()),
                f"no declared prompt for role {role!r}")
        prefix = prefix or ""
        prepared = prefix + (" " if spec.get("add_prefix_space") and not text.startswith(" ") else "") + text
        supplied = row.get("prepared_text", prepared)
        require_prefix(supplied, prefix)
        require(prepared == supplied, "prepared text differs from the declared role formatting")
        texts.append((role, text, prepared, prefix))
    require(texts, "validation corpus is empty")
    return texts


# Match splitlines() boundaries, treating CRLF as one line break.
LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def wemm_input(text, tokenizer, *, preformatted=False):
    """Return engine text, plain graph IDs, and whether the engine supplies framing."""
    prefix, suffix = "<|im_start|>user\n", "<|im_end|>"
    if preformatted:
        turn = text.lstrip("\n")
        require(turn.startswith(prefix), "expected a single WeMM user turn")
        turn = turn.removeprefix(prefix).removesuffix("<embedding>")
        require(turn.endswith((suffix, suffix + "\n")), "expected a single WeMM user turn")
        text = turn.removesuffix("\n").removesuffix(suffix)
        for expanded, marker in (
            ("<|vision_start|><|video_pad|><|audio_pad|><|vision_end|>", "<video_audio>"),
            ("<|vision_start|><|video_pad|><|vision_end|>", "<video>"),
            ("<|vision_start|><|image_pad|><|vision_end|>", "<image>"),
            ("<|audio_start|><|audio_pad|><|audio_end|>", "<audio>"),
        ):
            text = text.replace(expanded, marker)
    # With no attached media the processor consumes these placeholders and
    # trims each remaining text fragment before concatenation.
    parts = re.split(r"<(?:image|multi_images|audio|video|video_audio)>", text)
    body = "".join(p.strip() for p in parts)
    rendered = prefix + body + suffix + "\n"
    # The author's processor decodes its first pass (including <embedding>),
    # then encodes it again without the tokenizer postprocessor.
    serialized = tokenizer.decode(tokenizer.encode(rendered).ids, skip_special_tokens=False)
    ids = tokenizer.encode(serialized, add_special_tokens=False).ids
    if WEMM_BOS + tokenizer.encode(body, add_special_tokens=False).ids + WEMM_EOS == ids:
        return body, ids, True
    # E.g. an empty user turn: terminal newline normalization removes the
    # newline after "user". Send the exact serialized turn with framing off.
    return serialized, ids, False


def wemm_cases(root, spec, texts, raw, phone_skipped):
    # Keep the author in a separate process. Stage only the reviewed loader
    # inputs and the safetensors checkpoint, including for local directories.
    todo = []
    for item, (role, text, _, _) in enumerate(texts, 1):
        body, ids, insert_specials = wemm_input(text, raw)
        if phone_skipped is not None and len(ids) > max(spec["lengths"]):
            phone_skipped.append(dict(item=item, tokens=len(ids), reason="exceeds largest exported signature"))
            continue
        require(len(ids) <= max(spec["lengths"]), "gate text exceeds exported context")
        if phone_skipped is not None and LINE_BREAK.search(text):
            phone_skipped.append(dict(item=item, reason="contains a line break"))
        todo.append((item, role, text, body, ids, insert_specials))
    require(todo, "no WeMM check text fits the exported context")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        source = scratch / "reviewed_wemm"
        source.mkdir()
        for name in [*WEMM_FILES, "model.safetensors"]:
            (source / name).symlink_to(root / name)
        write_json(scratch / "texts.json", [row[2] for row in todo])
        subprocess.run(["uv", "run", "--frozen", "--with", "sentence-transformers==6.3.0",
                        "--with", "transformers==5.11.0", "--with", "qwen-vl-utils==0.0.14",
                        "--with", "soundfile==0.13.1", "--with", "av==13.1.0", "--with", "torchcodec==0.10.0",
                        "python", str(ROOT / "scripts/wemm_reference.py"), str(source), str(scratch)],
                       cwd=ROOT, check=True)
        vectors = np.load(scratch / "vectors.npy", allow_pickle=False)
        require(vectors.shape == (len(todo), spec["dimension"]) and vectors.dtype == np.float32,
                "invalid author WeMM vectors")
        cases = []
        for row, author_ids, vec in zip(todo, read(scratch, "ids.json"), vectors, strict=True):
            item, role, _, body, ids, insert_specials = row
            require(ids == author_ids, f"WeMM host framing differs from author for item {item}")
            cases.append(Case(item, body, author_ids, ids, vec.astype(np.float64), role, "",
                              insert_special_tokens=insert_specials))
        return cases, raw


def reference_cases(root, spec, texts, phone_skipped=None):
    from tokenizers import Tokenizer
    from transformers import AutoModel, AutoTokenizer

    packed = Tokenizer.from_file(str(root / "tokenizer.json"))
    if spec.get("fixed_padding_removed"):
        packed.no_padding()
    raw = Tokenizer.from_file(str(root / "tokenizer.json"))
    raw.no_padding()
    raw.no_truncation()
    kind = spec["kind"]
    if kind == "wemm":
        return wemm_cases(root, spec, texts, raw, phone_skipped)
    bos, eos = special_ids(root, kind)
    if kind == "static":
        from model2vec import StaticModel
        model = StaticModel.from_pretrained(str(root))
    elif kind == "dense":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(str(root), device="cpu", trust_remote_code=False).float().eval()
    else:
        model = AutoModel.from_pretrained(str(root), trust_remote_code=True, dtype=torch.float32).cpu().eval()
        tokenizer = AutoTokenizer.from_pretrained(str(root))
        if phone_skipped is not None:
            # Keep encode's pooled vector, then apply the author's fold for the parity check.
            model.config.vocab_fold = None

    cases = []
    for item, (role, text, prepared, prefix) in enumerate(texts, 1):
        if phone_skipped is not None:
            # The author and the bundle must both see the line that the phone will read.
            prefix = LINE_BREAK.sub(" ", prefix)
            prepared = LINE_BREAK.sub(" ", prepared)
            text = prepared[len(prefix):]
        limit = spec.get("query_max_length", spec["max_length"]) if role == "query" else spec["max_length"]
        if kind == "static":
            ids = raw.encode(prepared, add_special_tokens=False).ids
        elif kind == "dense":
            ids = model.tokenizer.encode(prepared)
        else:
            require(role in ("query", "document"), f"invalid sparse input role {role}")
            ids = tokenizer.encode(prepared)
        if phone_skipped is not None and len(ids) > max(spec["lengths"]):
            phone_skipped.append(dict(item=item, tokens=len(ids), reason="exceeds largest exported signature"))
            continue
        unfolded = None
        if kind == "static":
            ref = model.encode([prepared])[0]
        elif kind == "dense":
            ref = model.encode([text], prompt=prefix)[0]
        else:
            author_ids, _, _, _ = model._tokenize([text], prefix, limit)
            require(ids == author_ids[0].tolist(), "host and author prefix or length handling disagree")
            encoded = model.encode([text], kind=role)
            if phone_skipped is not None:
                unfolded = encoded[0].numpy()
                encoded, _ = model._fold(encoded)
            ref = encoded[0].numpy()
        require(len(ids) <= min(limit, max(spec["lengths"])), "gate text exceeds exported context")
        require(ref.shape == (spec["dimension"],), "unexpected author output dimension")
        truncated = bos + packed.encode(prepared, add_special_tokens=False).ids + eos
        cases.append(Case(item, prepared, ids, truncated, ref.astype(np.float64), role, prefix, unfolded))
    return cases, raw


class TokenId(nn.Module):
    def forward(self, token):
        return token.float().reshape(1, 1, 1)


class Echo(nn.Module):
    def forward(self, embeddings, input_mask):
        return torch.where(input_mask.bool(), embeddings[:, :, 0], -1.)


def make_probe(root, out, spec):
    embedder, encoder = out / "lookup.tflite", out / "echo.tflite"
    export(TokenId(), [("embedder", dict(token=torch.ones(1, dtype=torch.int32)))], embedder)
    export(Echo(), [(f"encoder_{s}", dict(embeddings=torch.ones(1, s, 1), input_mask=m.float()))
                    for s, _, m in samples(spec["lengths"])], encoder)
    pack(root, out, embedder, encoder, spec["kind"], out / "probe.litertlm")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def parity(vec, ref, fold, form):
    from encoder_fold import fold_vocab

    vec = np.asarray(vec, dtype=np.float64)
    if fold is not None:
        vec = fold_vocab(vec, fold)
    require(vec.shape == ref.shape and np.all(np.isfinite(vec)) and np.all(np.isfinite(ref)),
            "unexpected output shape or nonfinite vector")
    norm = np.linalg.norm(ref)
    denom = np.linalg.norm(vec) * norm
    diff = vec - ref
    cosine = float(vec @ ref / denom) if denom else float(np.array_equal(vec, ref))
    absolute = float(np.max(np.abs(diff)))
    relative = float(np.linalg.norm(diff) / max(norm, np.finfo(float).eps))
    tol = (0.05, 0.045) if form == "int8" else (0.001, 0.001)
    floor = 0.999 if form == "int8" or fold is not None else 0.9999
    result = dict(cosine=cosine, max_abs=absolute, relative_l2=relative,
                  passed=cosine >= floor and absolute <= tol[0] and relative <= tol[1])
    if fold is not None:
        expected = np.argsort(-ref, kind="stable")[:20].tolist()
        actual = np.argsort(-vec, kind="stable")[:20].tolist()
        result.update(expected=expected, actual=actual, passed=result["passed"] and expected == actual)
    return result


def host_split_message(info):
    return (f"Apply the role prefix, load {info['tokenizer']}, call no_truncation() and no_padding(), "
            f"and pass engine_text_parts(text, tokenizer, {info['segment_limit']}) to one compute_embedding "
            "call with normalize=False, insert_special_tokens=True and InputOverflowStrategy.ERROR.")


def require_signature_coverage(spec, rows):
    measured = {row["length"] for row in rows if row["runtime"] == "tflite"}
    missing = set(spec["lengths"]) - measured
    require(not missing, f"unexercised TFLite signature lengths: {sorted(missing)}")


def check_engine(engine, probe, opts, case, text, fold, form):
    row = dict(passed=False, token_ids_equal=False, expected_ids=case.ids)
    try:
        vector = engine.compute_embedding(text, opts).embedding
        echo = np.asarray(probe.compute_embedding(text, opts).embedding)
        ids = echo[echo >= 0].tolist()
        require(all(v.is_integer() for v in ids), "nonintegral token ID in engine probe")
        ids = list(map(int, ids))
        row.update(engine_ids=ids, token_ids_equal=ids == case.ids)
        row.update(parity(vector, case.ref, fold, form))
        row["passed"] &= row["token_ids_equal"]
    except (RuntimeError, ValueError) as exc:
        row.update(error=str(exc), passed=False)
    return row


def check_form(out, spec, form, cases, raw, probe_path):
    from ai_edge_litert.interpreter import Interpreter
    from litert_lm import Backend
    from litert_lm.embedding_engine import EmbeddingEngine, EmbeddingOptions, InputOverflowStrategy

    fold = np.load(out / "fold-index.npy") if spec["kind"] == "splade" else None
    interpreter = Interpreter(model_path=str(out / f"plain-{form}.tflite"), num_threads=1)
    opts = EmbeddingOptions(normalize=False, insert_special_tokens=True,
                            input_overflow_strategy=InputOverflowStrategy.ERROR)
    rows = []
    accepted = []
    with tempfile.TemporaryDirectory() as cache:
        kwargs = dict(backend=Backend.CPU(thread_count=1), cache_dir=cache)
        with EmbeddingEngine(str(out / f"{form}.litertlm"), **kwargs) as engine, EmbeddingEngine(
                str(probe_path), **kwargs) as probe:
            for case in cases:
                require_prefix(case.text, case.prefix)
                size = next(s for s in spec["lengths"] if s >= len(case.ids))
                context = dict(item=case.item, text=case.text, role=case.role, length=size)
                options = opts if case.insert_special_tokens else EmbeddingOptions(
                    normalize=False, insert_special_tokens=False, input_overflow_strategy=InputOverflowStrategy.ERROR)
                one = dict(check_engine(engine, probe, options, case, case.text, fold, form),
                           runtime="engine-one", **context)
                if not case.insert_special_tokens:
                    one["insert_special_tokens"] = False
                rows.append(one)
                print(f"{form} text {case.item} one string: {'PASS' if one['passed'] else 'FAIL'} "
                      f"ids={one['token_ids_equal']} cosine={one.get('cosine')} {one.get('error', '')}", flush=True)
                tokens = np.zeros((1, size), dtype=np.int32)
                tokens[0, :len(case.ids)] = case.ids
                mask = np.zeros_like(tokens)
                mask[0, :len(case.ids)] = 1
                output = interpreter.get_signature_runner(f"embed_{size}")(input_ids=tokens, attention_mask=mask)
                plain = parity(next(iter(output.values()))[0], case.ref, fold, form)
                rows.append(dict(plain, runtime="tflite", item=case.item, length=size))
                chosen = one
                limit = spec["tokenizer_segment_limit"]
                if (not one["token_ids_equal"] and limit and limit < spec["max_length"]
                        and "error" not in one and one.get("engine_ids") == case.truncated and len(case.truncated) < len(case.ids)):
                    parts = engine_text_parts(case.text, raw, limit)
                    chosen = dict(check_engine(engine, probe, opts, case, parts, fold, form),
                                  runtime="engine-split", segments=len(parts), **context)
                    rows.append(chosen)
                accepted.append(plain["passed"] and chosen["passed"])
    write_json(out / f"check-{form}.json", rows)
    limit = spec["tokenizer_segment_limit"]
    top = min(spec["max_length"], max(spec["lengths"]))
    split = any(r["runtime"] == "engine-split" for r in rows)
    require(limit is None or limit >= top or split,
            f"packed tokenizer segment limit {limit} is below exported top {top} without an engine-split row")
    require_signature_coverage(spec, rows)
    verdict = "FAIL" if not all(accepted) else (
        "PASS-with-host-split" if split else "PASS")
    print(form, verdict, flush=True)
    return verdict


def length_document(spec, tokenizer, target):
    # Count the formatted document, including the role prefix and model-specific specials.
    words = "the river rose above the gate and the ferry took the long way home".split()

    def candidate(count):
        text = " ".join((words * ((count + len(words) - 1) // len(words)))[:count])
        prepared = prepare_texts(spec, [dict(role="document", text=text)])[0][2]
        if spec["kind"] == "wemm":
            _, ids, _ = wemm_input(prepared, tokenizer)
            size = len(ids)
        else:
            size = len(tokenizer.encode(prepared, add_special_tokens=spec["kind"] != "static").ids)
        return text, size

    low, high = 1, 2 * target
    while low <= high:
        middle = (low + high) // 2
        text, size = candidate(middle)
        if size == target:
            return text
        if size < target:
            low = middle + 1
        else:
            high = middle - 1
    raise ValueError(f"could not generate a {target}-token document with the packed tokenizer")


def default_texts(spec, packed_tokenizer):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(packed_tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    # Exercise both roles, punctuation, Unicode, code, and context-length selection.
    pairs = [
        ("Where did the tide turn?", "The tide turned beneath the eastern bridge."),
        ("When does the ferry return?", "The pilot returns by noon on market days."),
        ("Which seed germinated first?", "The barley broke through before the rye."),
        ("Who wound the clock?", "The keeper wound it after the last bell."),
        ("Comment lire la carte ?", "Une étoile marque la source de la rivière."),
        ("日本の首都は？", "東京から東へ向かう列車です。"),
        ("What did the surveyor measure?", "She recorded four lengths and two angles."),
        ("Which jar held the dye?", "The large jar with a broken seal held indigo."),
        ("What is f(2)?", "def f(x): return x * x"),
        ("¿Dónde está el faro?", "Los marineros vieron la luz sobre el cabo."),
        ("How were the books sorted?", "The index lists places before surnames."),
        ("Where did the swallows nest?", "Two nests hung from the old mill eaves."),
        ("Which road flooded?", "Water crossed the lower road after midnight."),
        ("Was the seal intact?", "A small tear ran across the red wax."),
        ("Why was the gate closed?", "The river rose beyond the gate."),
    ]
    rows = [dict(role=role, text=text) for pair in pairs for role, text in zip(("query", "document"), pair)]
    for size in spec["lengths"]:
        rows.append(dict(role="document", text=length_document(spec, tokenizer, size - 4)))
    return rows


LEAN_REV = "b7993885c7c6421451df610ce7be87e23f2c621c"


def selector_items():
    # Each group asks five different questions about the same passage.
    passages = [
        ("The mill", [
            "A wheel of oak turned beside the mill.", "A narrow sluice fed the wheel.",
            "The miller raised the gate before sunrise."],
         ["What was the wheel made of?", "Who raised the gate?", "When did the mill open?",
          "How did water reach the wheel?", "Where was the wheel?"]),
        ("The chart room", [
            "The coast survey kept its charts in a stone room.", "The western wall faced the harbour.",
            "A brass weight held each sheet flat.", "At noon the clerk entered the depth beside each sounding."],
         ["What held the sheets flat?", "Where were charts kept?", "What did the clerk enter?",
          "Which wall faced the harbour?", "When were the entries made?"]),
        ("The orchard", [
            "Late frost spared the pears on the high ground.", "Down by the stream the apple blossom turned brown.",
            "Two bee skeps stood against the southern hedge.", "The gardener mended their covers with straw.",
            "By harvest the pears filled six baskets."],
         ["Which fruit survived the frost?", "Where were the bees kept?", "What covered the skeps?",
          "How many baskets were filled?", "Where did the frost damage the flowers?"]),
        ("The observatory", [
            "The first stars showed above the ridge.", "A student set the transit instrument on its stone pier.",
            "Her companion opened the eastern shutter.", "A clock ticked in a wooden case.",
            "Cloud soon hid the lower stars.", "They recorded three crossings before the rain."],
         ["How many crossings were observed?", "What hid the lower stars?", "Where was the instrument placed?",
          "Which shutter was opened?", "What contained the clock?"]),
        ("The tide ledger", [
            "A pilot left his boat at the foot of the quay.", "He took the ledger from a dry box.",
            "Every page had ruled columns for wind and water.", "His daughter watched the marks on a copper staff.",
            "The top mark disappeared just before midday.", "A gull rested on the nearest buoy.",
            "They signed the page and carried the ledger home."],
         ["Where did the pilot keep his ledger?", "What did the daughter watch?", "When did the top mark disappear?",
          "What was resting on the buoy?", "Which observations had their own columns?"]),
        ("The winter road", [
            "When the first cart reached the old stone bridge before the light had quite cleared the low ridge, the carrier stopped his horses beside the wall and walked down to the stream to see how fast the water was rising.",
            "Under the nearest arch he found a willow branch caught across the pale mark which the road keeper had cut in the stone after the great flood, and saw little scraps of bark turning slowly in the eddy behind it.",
            "He sent the youngest rider back along the lane with word for the next wagon to turn at the smithy and wait on the high common until a messenger should bring a report from the bridge.",
            "A woman from the cottage brought a lantern and a length of cord, which she tied to the iron ring set in the parapet so that they could lower a weight into the dark water below.",
            "While she held the lantern above the rail the carrier marked the wet cord with a knot and wrote the hour and the depth on a clean slip taken from the pocket where he kept his bills.",
            "Across the stream a shepherd called that the upper ford was already covered and that he had moved the sheep from the low meadow to the old quarry, where the bank rose sharply above the winter road.",
            "The road keeper came on foot with his long staff, read the mark again, and sent the lantern to the turn by the chapel so that strangers would see the warning before they entered the narrow lane.",
            "By the time the light had reached the top of the bare elms the stream had ceased to rise, but the keeper waited for another reading because a darker line of water still showed under the middle arch.",
            "At last he laid two planks across the broken edge of the approach and guided the empty cart over on the sound side, listening to each wheel as it passed from the gravel onto the paving stones.",
            "A boy crossed the bridge with a note from the farmer whose field lay between the ford and the lane.",
            "The note said that a second cart could stand under cover in the barn if the rain returned, provided that its horses were led round by the upper gate and kept away from the flooded path.",
            "The loaded wagons spent that morning on the common, and the carrier returned to the smithy with his written measure of the flood and a request for two fresh boards to mend the rail before evening."],
         ["Where did the loaded wagons wait?", "Who brought the cord?", "Why was a lantern sent to the chapel turn?",
          "Where were the sheep moved?", "How did the carrier record the depth?"]),
    ]
    return [dict(question=q, title=title, sentences=sentences)
            for title, sentences, questions in passages for q in questions]


def selector_reference(root, spec, corpus, scratch):
    from transformers import AutoTokenizer

    checkout = scratch / "LEAN"
    subprocess.run(["git", "clone", "--quiet", "--no-checkout",
                    "https://github.com/dltmddbs100/LEAN", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", LEAN_REV], check=True)
    sys.path.insert(0, str(checkout))
    from src.models.compressor import SentenceCompressor
    from src.sft.dataset import tokenize_passage
    from src.utils.text import prepend_title

    model = SentenceCompressor.from_checkpoint(root, dtype=torch.float32).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(str(root))
    items = [json.loads(line) for line in corpus.read_text().splitlines()] if corpus else selector_items()
    require(items, "selector corpus is empty")
    cases = []
    with torch.inference_mode():
        for item in items:
            sentences = prepend_title(item["sentences"], item["title"])
            count = len(sentences)
            require(0 < count <= spec["max_sentences"], "sentence count outside selector contract")
            enc = tokenize_passage(tokenizer, item["question"], sentences, max_seq_len=512)
            batch = {k: v.unsqueeze(0) for k, v in enc.items()}
            ref = model(**batch, num_sentences=count)[0].numpy().copy()
            size = 256 if int(enc["attention_mask"].sum()) <= 256 else 512
            inputs = {k: v[:, :size].numpy().astype(np.int32) for k, v in batch.items()}
            cases.append((item, inputs, ref))
    return cases, model


class Selector(nn.Module):
    def __init__(self, model, max_sentences):
        super().__init__()
        self.model = model
        self.max_sentences = max_sentences

    def forward(self, input_ids, attention_mask, sentence_ids):
        masks = modern_masks(attention_mask, self.model.encoder.config.sliding_window)
        hidden = self.model.encoder(input_ids=input_ids, attention_mask=masks).last_hidden_state
        _, length, width = hidden.shape
        heads = self.model.num_heads
        rows = hidden.reshape(length, heads, width // heads).transpose(0, 1)
        scores = (rows * self.model.attn_query[:, None, :]).sum(-1) / ((width // heads) ** 0.5)
        belongs = sentence_ids == torch.arange(self.max_sentences, device=hidden.device)[:, None]
        weights = torch.where(belongs, scores[:, None, :], -1e30).softmax(dim=-1)
        pooled = (torch.where(belongs, weights, 0.) @ rows).transpose(0, 1).reshape(1, self.max_sentences, width)
        return self.model.classifier(self.model.out_proj(pooled))


def export_selector(out, spec, model, form):
    if form == "fp32":
        signatures = [(f"select_{s}", dict(input_ids=i, attention_mask=m, sentence_ids=i-1))
                      for s, i, m in samples(spec["lengths"])]
        export(Selector(model, spec["max_sentences"]), signatures, out / "plain-fp32.tflite")
    else:
        from ai_edge_quantizer import qtyping
        from embedding_engine_common import quantize

        def recipe(manager):
            manager.add_weight_only_config(regex=".*", operation_name=qtyping.TFLOperationName.FULLY_CONNECTED,
                                           num_bits=8)
        quantize(str(out / "plain-fp32.tflite"), str(out / "plain-int8.tflite"), recipe)


def check_selector(out, spec, cases, form):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(out / f"plain-{form}.tflite"), num_threads=1)
    rows = []
    for n, (item, inputs, ref) in enumerate(cases, 1):
        size = inputs["input_ids"].shape[1]
        output = interpreter.get_signature_runner(f"select_{size}")(**inputs)
        logits = next(iter(output.values()))
        require(logits.shape == (1, spec["max_sentences"], 2), "invalid selector output shape")
        logits = logits[0, :len(ref)]
        require(np.isfinite(logits).all() and np.isfinite(ref).all(), "nonfinite selector logits")
        absolute = float(np.max(np.abs(logits - ref)))
        decisions = np.array_equal(logits.argmax(-1), ref.argmax(-1))
        rows.append(dict(item=n, runtime="tflite", length=size, tokens=int(inputs["attention_mask"].sum()),
                         **item, reference_logits=ref.tolist(), logits=logits.tolist(), max_abs=absolute,
                         decisions_equal=decisions, passed=decisions and absolute <= (0.001 if form == "fp32" else 0.1)))
    write_json(out / f"check-{form}.json", rows)
    require_signature_coverage(spec, rows)
    return "PASS" if all(r["passed"] for r in rows) else "FAIL"


def gate_summary(out, form):
    groups = {}
    for row in read(out, f"check-{form}.json", []):
        groups.setdefault(row["runtime"], []).append(row)
    summary = {}
    for name, rows in groups.items():
        group = dict(items=len(rows), passed=sum(r["passed"] for r in rows),
                     max_abs=max((r["max_abs"] for r in rows if "max_abs" in r), default=None))
        measured = [r for r in rows if "cosine" in r]
        if measured:
            group.update(min_cosine=min(r["cosine"] for r in measured),
                         median_cosine=float(np.median([r["cosine"] for r in measured])),
                         relative_l2=max(r["relative_l2"] for r in measured))
        if "token_ids_equal" in rows[0]:
            group["token_id_matches"] = sum(r["token_ids_equal"] for r in rows)
        if "decisions_equal" in rows[0]:
            group["decision_matches"] = sum(r["decisions_equal"] for r in rows)
        summary[name] = group
    return summary


def file_record(out, path):
    return dict(path=str(path.relative_to(out)), bytes=path.stat().st_size, sha256=file_hash(path))


def write_phone_refs(out, spec, cases, skipped, form):
    split = {r["item"] for r in read(out, f"check-{form}.json") if r["runtime"] == "engine-split"}
    excluded = {row["item"] for row in skipped}
    vectors = []
    texts = out / "phone-texts.txt"
    reference = out / "phone-reference.npy"
    with texts.open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            if case.item in excluded:
                continue
            if not case.insert_special_tokens:
                skipped.append(dict(item=case.item, reason="requires preformatted turn with insert_special_tokens=False"))
                continue
            if case.item in split:
                skipped.append(dict(item=case.item, reason="requires host split"))
                continue
            stream.write(case.text + "\n")
            vectors.append(case.ref if case.unfolded is None else case.unfolded)
    np.save(reference, np.asarray(vectors, dtype=np.float32).reshape(-1, spec["dimension"]))
    write_json(out / "phone-texts.skipped.json",
               dict(count=len(skipped), items=sorted(skipped, key=lambda r: r["item"])))
    return dict(files=[file_record(out, path) for path in (texts, reference)])


def inventory(out):
    return [file_record(out, p)
            for p in sorted(out.rglob("*")) if p.suffix in (".tflite", ".litertlm", ".npy")
            or p.name in ("tokenizer.json", "engine-tokenizer.json", "phone-texts.txt", "phone-texts.skipped.json")]


def main():
    from huggingface_hub import ModelCard, snapshot_download

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hf_repo")
    p.add_argument("--kind", choices=["dense", "static", "splade", "select", "wemm"])
    p.add_argument("--revision")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--texts", type=Path, help="embedding TSV (role,text) or selector JSONL")
    p.add_argument("--phone-refs", action="store_true", help="save single-string check texts and source vectors")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    require(not any(out.iterdir()), "choose an empty output directory")
    report = dict(repo=args.hf_repo, revision=args.revision, licence=None, kind=None, forms={}, rejected_forms=[], host_split=None,
                  verdict="INCOMPLETE", stage="snapshot")
    with (out / "verdict.json").open("x") as stream:
        json.dump(report, stream)
    try:
        root = Path(args.hf_repo)
        if root.is_dir():
            require(not args.revision, "--revision applies to Hub IDs")
            root = root.resolve()
            report["revision"] = root.name if re.fullmatch(r"[a-f0-9]{40}", root.name) else None
        else:
            root = Path(snapshot_download(args.hf_repo, revision=args.revision,
                        allow_patterns=["*.json", "modeling_splade.py", "custom_st.py", "*.safetensors", "*.model",
                                        "README.md", "*.txt", "classifier.pt", "pooling_head.pt"],
                        ignore_patterns=["onnx/*", "openvino/*"]))
            report["revision"] = root.name
            if any(m.get("type") == "modeling_st_wemm.WeMMTransformer" for m in read(root, "modules.json", [])):
                snapshot_download(args.hf_repo, revision=root.name, allow_patterns=[*WEMM_FILES, "LICENSE"])
        report["stage"] = "contract"
        report["licence"] = ModelCard.load(root / "README.md").data.license
        kind = detect_kind(root)
        report["kind"] = kind
        if args.phone_refs and kind == "select":
            report["phone_refs"] = dict(ignored="selectors do not produce embeddings")
        require(not args.kind or args.kind == kind, f"declared contract is {kind}, override disagrees")
        spec = read_contract(root, kind)
        if kind != "select":
            lengths = [64, 128, 256, 512]
            if kind == "splade" and spec["max_length"] > 512:
                lengths.append(spec["max_length"])
            spec["lengths"] = sorted({min(s, spec["max_length"]) for s in lengths})
        spec.update({k: report[k] for k in ("repo", "revision", "licence")})
        spec["tokenizer_sha256"] = file_hash(root / "tokenizer.json")
        if kind != "select":
            tokenizer = engine_tokenizer(root, out)
            spec["packed_tokenizer_sha256"] = file_hash(tokenizer)
            spec["fixed_padding_removed"] = tokenizer.parent == out
        write_json(out / "encoder.json", spec)
        print(json.dumps(spec, indent=2), flush=True)
        report["stage"] = "author reference"
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            if kind == "select":
                cases, selector = selector_reference(root, spec, args.texts, scratch)
            else:
                if args.texts:
                    with args.texts.open() as stream:
                        rows = [dict(r, role=r.get("role", "document"))
                                for r in csv.DictReader(stream, delimiter="\t")]
                else:
                    rows = default_texts(spec, tokenizer)
                phone_skipped = [] if args.phone_refs else None
                cases, raw = reference_cases(root, spec, prepare_texts(spec, rows), phone_skipped)
                report["stage"] = "token probe"
                make_probe(root, scratch, spec)
            for form in ("fp32", "int8"):
                report["stage"] = f"{form} export"
                write_json(out / "verdict.json", report)
                if kind == "select":
                    export_selector(out, spec, selector, form)
                    if form == "fp32":
                        selector = None
                elif form == "fp32":
                    convert(root, out, spec, spec["lengths"])
                else:
                    quantize_pair(root, out, spec)
                if form == "int8":
                    audit = {path.name: audit_int8(path, spec["dimension"] if kind == "splade" else None)
                             for path in sorted(out.glob("*-int8.tflite"))}
                    write_json(out / "quantization.json", audit)
                report["stage"] = f"{form} gate"
                write_json(out / "verdict.json", report)
                result = (check_selector(out, spec, cases, form) if kind == "select"
                          else check_form(out, spec, form, cases, raw, scratch / "probe.litertlm"))
                if result == "PASS-with-host-split" and report["host_split"] is None:
                    if tokenizer.parent != out:
                        shutil.copyfile(tokenizer, out / tokenizer.name)
                    report["host_split"] = dict(tokenizer=tokenizer.name, sha256=spec["packed_tokenizer_sha256"],
                                                segment_limit=spec["tokenizer_segment_limit"])
                report["forms"][form] = dict(verdict=result, gate=gate_summary(out, form))
                require(result != "FAIL", f"{form} parity failed; see check-{form}.json")
                if args.phone_refs and result.startswith("PASS") and "phone_refs" not in report:
                    report["stage"] = "phone references"
                    report["phone_refs"] = write_phone_refs(out, spec, cases, phone_skipped, form)
        report["verdict"] = ("PASS-with-host-split" if any(f["verdict"] == "PASS-with-host-split"
                             for f in report["forms"].values()) else "PASS")
        report["stage"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(error=str(exc), verdict="FAIL")
        if report["stage"].startswith("int8 ") and "fp32" in report["forms"]:
            report["verdict"] = report["forms"]["fp32"]["verdict"]
        form = report["stage"].split()[0]
        if form in ("fp32", "int8"):
            report["forms"].setdefault(form, dict(verdict="FAIL", gate=gate_summary(out, form)))
            report["rejected_forms"].append(form)
            rejected = out / "rejected"
            rejected.mkdir(exist_ok=True)
            for path in out.glob(f"*{form}*"):
                if path.suffix in (".tflite", ".litertlm"):
                    path.replace(rejected / path.name)
    report["artifacts"] = inventory(out)
    for name, form_report in report["forms"].items():
        shared = set()
        if form_report["verdict"].startswith("PASS"):
            if report["kind"] == "splade":
                shared.add("fold-index.npy")
            if report["kind"] == "wemm" and name == "int8":
                shared.add("encoder-fp32.tflite")
            if form_report["verdict"] == "PASS-with-host-split":
                shared.add(report["host_split"]["tokenizer"])
        form_report["files"] = [a for a in report["artifacts"] if name in Path(a["path"]).name or a["path"] in shared]
    write_json(out / "verdict.json", report)
    print(report["verdict"], report.get("error", ""),
          host_split_message(report["host_split"]) if report["verdict"] == "PASS-with-host-split" else "", flush=True)
    return 0 if report["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())

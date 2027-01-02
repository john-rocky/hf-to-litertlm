"""Write the settings of a local fixture as a Transformers 5 save."""
import json


def rotation(text):
    theta = text.pop("rope_theta", text.pop("rotary_emb_base", None))
    share = text.pop("partial_rotary_factor", text.pop("rotary_pct", None))
    rope = text.pop("rope_scaling", None) or text.get("rope_parameters") or {}
    if text.get("model_type") in ("falcon", "gpt_neox") and theta is None:
        theta = 10000.
    if theta is None and not rope and share is None:
        return
    if not rope.keys() & {"full_attention", "sliding_attention"}:
        kind = rope.get("type", "default")
        rope.setdefault("rope_type", {"su": "longrope", "mrope": "default"}.get(kind, kind))
        if kind == "su":
            del rope["type"]
        if theta is not None:
            rope.setdefault("rope_theta", theta)
        if share is not None:
            rope.setdefault("partial_rotary_factor", share)
        if rope["rope_type"] in ("llama3", "yarn", "longrope"):
            before = "original_max_position_embeddings"
            rope.setdefault(before, text.get(before, text.get("max_position_embeddings")))
    text["rope_parameters"] = rope


def save(folder):
    path = folder / "config.json"
    outer = json.loads(path.read_text())
    kind = outer["model_type"]
    dtype = outer.get("text_config", {}).get("dtype", "float32")
    outer["transformers_version"] = "5.20.1"
    for key in (None, "text_config", "llm_config", "language_config", "vision_config"):
        c = outer if key is None else outer.get(key)
        if not isinstance(c, dict):
            continue
        c["dtype"] = c.pop("torch_dtype", c.get("dtype", outer.get("dtype", dtype)))
        if key != "vision_config":
            rotation(c)
            if key:
                outer.setdefault("tie_word_embeddings", c.get("tie_word_embeddings", False))
                c.setdefault("tie_word_embeddings", kind == "qwen3_vl_moe" or outer["tie_word_embeddings"])
                if kind == "qwen3_vl_moe" and "num_experts" in c:
                    c["num_local_experts"] = c.pop("num_experts")
        elif kind in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl_moe"):
            c["model_type"] = kind + "_vision"
            c.setdefault("rope_parameters", dict(rope_type="axial", rope_theta=10000.))
        elif kind in ("minicpmv4_6", "minicpmv4_7", "minicpm_ocr"):
            outer.update(merger_times=1, merge_kernel_size=[2, 2], patch_size=c["patch_size"])
    path.write_text(json.dumps(outer))

    old = folder / "preprocessor_config.json"
    if old.exists():
        image = json.loads(old.read_text())
        if kind == "kimi_vl":
            image.setdefault("image_processor_type", "KimiVLImageProcessor")
            image.setdefault("processor_class", "KimiVLProcessor")
        if "image_processor_type" in image:
            image["image_processor_type"] = image["image_processor_type"].removesuffix("Fast")
        path = folder / "processor_config.json"
        spec = json.loads(path.read_text()) if path.exists() else {}
        if "AutoProcessor" in image.get("auto_map", {}):
            spec.setdefault("auto_map", {"AutoProcessor": image["auto_map"]["AutoProcessor"]})
        if "processor_class" in image:
            spec.setdefault("processor_class", image.pop("processor_class"))
        path.write_text(json.dumps(dict(spec, image_processor=image)))
        old.unlink()

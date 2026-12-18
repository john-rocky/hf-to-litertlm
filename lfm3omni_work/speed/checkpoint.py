"""Extract the rewritten Omni tower and check its FP32 scores against the original class."""
import json
from pathlib import Path
import shutil
import sys

from safetensors import safe_open

SRC = Path("src")
TEXT = Path("text")
PREFIX = "model.language_model."
SMOOTH = Path("smooth/model.safetensors")


def extract():
    from safetensors.torch import save_file

    config = json.loads((SRC / "config.json").read_text())["text_config"]
    assert config["tie_word_embeddings"] and config["model_type"] == "lfm3"
    config.update(architectures=["Lfm3ForCausalLM"])
    TEXT.mkdir(exist_ok=True)
    with safe_open(SMOOTH, framework="pt", device="cpu") as f:
        assert "lm_head.weight" not in f.keys()
        weights = {"model." + k.removeprefix(PREFIX): f.get_tensor(k)
                   for k in f.keys() if k.startswith(PREFIX)}
        assert len(weights) == 286 and weights["model.embed_tokens.weight"].shape == (128000, 2048)
        spec = {k: [str(v.dtype), list(v.shape)] for k, v in weights.items()}
        Path("records/text-keys.json").write_text(json.dumps(spec, indent=2))
        save_file(weights, str(TEXT / "model.safetensors"), metadata={"format": "pt"})
    (TEXT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for name in ("LICENSE", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        shutil.copyfile(SRC / name, TEXT / name)
    print(config, len(weights), "tensors", (TEXT / "model.safetensors").stat().st_size, "bytes")


def compare(role):
    import torch
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(SRC / "tokenizer.json"))
    prompt = ("What is the capital of France? Answer in one word. Then describe the location "
              "of the city and name a famous river that flows through it. Give a brief explanation.")
    ids = torch.tensor([tk.encode(prompt, add_special_tokens=False).ids[:32]])
    assert ids.shape == (1, 32)
    print(tk.decode(ids[0].tolist()), ids)
    with torch.inference_mode():
        if role == "reference":
            # Use the actual Transformers class instantiated as model.language_model by the Omni checkpoint.
            sys.path.insert(0, str(Path.cwd()))
            from src.modeling_lfm3 import Lfm3Model, Lfm3Config
            from safetensors.torch import load_file
            cfg = Lfm3Config(**json.loads((SRC / "config.json").read_text())["text_config"])
            cfg._attn_implementation = "eager"
            lm = Lfm3Model(cfg).float().eval()
            weights = load_file(SMOOTH, device="cpu")
            lm.load_state_dict({k.removeprefix(PREFIX): v for k, v in weights.items() if k.startswith(PREFIX)}, strict=True)
            del weights
            hidden = lm(input_ids=ids, use_cache=False).last_hidden_state
            scores = torch.nn.functional.linear(hidden, lm.embed_tokens.weight)
            torch.save((ids, scores), "records/reference.pt")
        else:
            from litert_torch.generative.export_hf.model_ext.lfm3.extension import Lfm3Extension, Lfm3ForCausalLM
            with Lfm3Extension().patch_context():
                lm, info = Lfm3ForCausalLM.from_pretrained(
                    str(TEXT), dtype=torch.float32, local_files_only=True, output_loading_info=True)
                print(info)
                assert not any(info.values()), info
                assert lm.model.embed_tokens.weight.data_ptr() == lm.lm_head.weight.data_ptr()
                scores = lm.eval()(input_ids=ids, use_cache=False).logits
            old_ids, old = torch.load("records/reference.pt", map_location="cpu", weights_only=True)
            assert torch.equal(ids, old_ids)
            delta = float((old - scores).abs().max())
            print("max_abs_diff", delta, "threshold < 0.001")
            assert delta < 1e-3
            Path("records/logits.json").write_text(json.dumps(dict(max_abs_diff=delta, ids=ids.tolist())))
        assert scores.dtype == torch.float32 and scores.shape == (1, 32, 128000) and torch.isfinite(scores).all()
        print(role, scores.shape, scores.dtype, scores.device, scores.argmax(-1))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract()
    else:
        compare(sys.argv[1])

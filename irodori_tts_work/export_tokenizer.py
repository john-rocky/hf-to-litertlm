"""Write the tokenizer files the runner reads, through the upstream tokenizer loader."""
import json

from environment import CHECKPOINT, OUT

from irodori_tts.checkpoint import (
    load_tokenizer, read_export_header, read_v5_model_config, split_export_config,
)


def main():
    _, flat_config, _ = read_export_header(CHECKPOINT)
    model_config, _ = split_export_config(flat_config)
    cfg = read_v5_model_config(model_config)
    tokenizer = load_tokenizer(CHECKPOINT, cfg)
    token_dir = OUT / "tokenizer"
    token_dir.mkdir(parents=True, exist_ok=True)
    backend = tokenizer.tokenizer.backend_tokenizer
    backend.no_padding()
    backend.no_truncation()
    backend.save(str(token_dir / "tokenizer.json"))
    (token_dir / "tokenizer_config.json").write_text(json.dumps({
        "add_bos": tokenizer.add_bos, "bos_token_id": tokenizer.bos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "special_token_ids": {name: backend.token_to_id(name)
                              for name in cfg.text_special_tokens_resolved},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Run the reviewed author's code in its required Transformers environment."""
import json
from pathlib import Path
import sys

import numpy as np
from sentence_transformers import SentenceTransformer
import torch


def main(root, scratch):
    model = SentenceTransformer(str(root), device="cpu", trust_remote_code=True,
                                model_kwargs={"dtype": torch.float32}).eval()
    if model[0].model.get_input_embeddings().weight.dtype != torch.float32:
        raise ValueError("WeMM reference weights must be float32")
    tokens, vectors = [], []
    with torch.inference_mode():
        for text in json.loads((scratch / "texts.json").read_text()):
            features = model[0].preprocess([{"text": text}])
            tokens.append(features["input_ids"][0].tolist())
            vector = model.encode([{"text": text}])[0]
            if vector.dtype != np.float32:
                raise ValueError("WeMM reference output must be float32")
            vectors.append(vector)
    (scratch / "ids.json").write_text(json.dumps(tokens))
    np.save(scratch / "vectors.npy", np.stack(vectors))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

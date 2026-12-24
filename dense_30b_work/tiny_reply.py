"""Ask for up to four generated tokens from a random checkpoint."""
import json
import sys
from importlib.metadata import version

import litert_lm as lm

TABLE_SIZE = 512


def main():
    if version("litert-lm") != "0.21.0":
        raise RuntimeError("Install litert-lm 0.21.0.")

    with lm.Engine(sys.argv[1], backend=lm.Backend.CPU(), cache_dir=":nocache") as runtime:
        # The session accepts text. Verify its exact token IDs before prefill.
        for token_id in range(2, TABLE_SIZE):
            try:
                prompt = runtime.detokenize([token_id])
            except UnicodeDecodeError:
                continue
            if not prompt.strip() or not prompt.isprintable() or runtime.tokenize(prompt) != [token_id]:
                continue
            with runtime.create_session(apply_prompt_template=False, max_output_tokens=4,
                                        sampler_config=lm.SamplerConfig(top_k=1)) as session:
                session.run_prefill([prompt])
                reply = session.run_decode()
            answer = next((text for text in reply.texts if text), None)
            if answer is not None:
                print(json.dumps({"input_ids": [token_id], "answer": answer}))
                return
    raise RuntimeError("No short reply from an input ID within the random token table.")


if __name__ == "__main__":
    main()

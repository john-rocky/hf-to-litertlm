"""Use a new conversation per prompt. The shell runs each model in a fresh process."""
from importlib.metadata import version
import json
import re
import sys

PROMPTS = [
    ("What is 17 * 23? Answer with the number only.", "391"),
    ("Name the capital of France in one word.", "Paris"),
    ("In one sentence, what does a camera do in Three.js?", None),
    ("List three primary colors.", None),
]


def passed(reply, expected):
    if not isinstance(reply, str) or "\ufffd" in reply or re.search(r"(.)\1{7,}", reply, re.S):
        return False
    answer = re.sub(r"^\s*<think>.*?</think>", "", reply, flags=re.S).strip()
    if not answer or "<think>" in answer or not all(c.isprintable() or c.isspace() for c in answer):
        return False
    if expected:
        return answer.strip(" \n\t.*!`#$\\(){}").casefold() == expected.casefold()
    return len(set(c.casefold() for c in answer if c.isalpha())) >= 3


def run(path):
    from litert_lm import engine, interfaces
    for name in ("litert-lm", "litert-lm-api", "litert-lm-builder"):
        assert version(name) == "0.20.1", (name, version(name))
    print(path, "litert-lm 0.20.1 CPU greedy max_output_tokens=128")
    runtime = engine.Engine(path, backend=interfaces.Backend.CPU(thread_count=4),
                            cache_dir=":nocache", max_num_tokens=4096)
    results = []
    try:
        for prompt, expected in PROMPTS:
            conv = runtime.create_conversation(sampler_config=interfaces.SamplerConfig(top_k=1))
            try:
                response = conv.send_message(prompt, max_output_tokens=128)
                text = response.get("content", "")
                if isinstance(text, list):
                    text = "".join(x.get("text", "") for x in text if x.get("type") == "text")
                ok = passed(text, expected)
            except Exception as error:
                text, ok = repr(error), False
            finally:
                conv.close()
            print(json.dumps(dict(model=path, prompt=prompt, reply=text, passed=ok), ensure_ascii=False), flush=True)
            results.append(ok)
    finally:
        runtime.close()
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if run(sys.argv[1]) else 1)

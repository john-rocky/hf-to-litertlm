#!/usr/bin/env python3
"""litert-mac-verify's command line on the litert-lm CLI, for `scripts/verify_quality.py --verifier`.

    litert_lm_cli_verifier.py <model.litertlm> <prompt> [--max-tokens N] [--backend cpu|gpu]

The same contract as litert-mac-verify's --backend path: one engine per call, the KV cache sized to
--max-tokens (max_num_tokens is the whole context in both), greedy sampling, and one line
`OUTPUT: [<answer, newlines as ⏎>]` on stdout, the answer without the CLI's channel blocks (the
thought of a thinking model), as litert-mac-verify's response carried no thought channel either.
verify_quality.py scores that line as before.
The CLI is $LITERT_LM_CLI, else the litert-lm next to this interpreter, else litert-lm on PATH.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bundle import strip_channels  # noqa: E402


def main(argv):
    positional, max_tokens, backend = [], 256, "cpu"
    max_output_tokens = None
    i = 0
    while i < len(argv):
        if argv[i] in ("--max-tokens", "-n") and i + 1 < len(argv):
            max_tokens = int(argv[i + 1]); i += 2
        elif argv[i] == "--backend" and i + 1 < len(argv):
            backend = argv[i + 1]; i += 2
        elif argv[i] == "--max-output-tokens" and i + 1 < len(argv):
            max_output_tokens = int(argv[i + 1])
            i += 2
        else:
            positional.append(argv[i]); i += 1
    if len(positional) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    model, prompt = positional
    if max_output_tokens is not None:
        # The CLI's --max-num-tokens sizes the entire context. Use its runtime
        # API for a separate decode limit, with the same templated string message.
        import litert_lm

        with litert_lm.Engine(model, backend=litert_lm.Backend.CPU(), cache_dir=":nocache") as engine:
            with engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1),
                                            max_output_tokens=max_output_tokens) as conversation:
                reply = conversation.send_message(prompt)
        print(json.dumps({"text": str(reply)}))
        return 0
    here = Path(sys.executable).parent / "litert-lm"
    cli = (os.environ.get("LITERT_LM_CLI") or (str(here) if here.exists() else None)
           or shutil.which("litert-lm"))
    if not cli:
        print("FAILED: litert-lm CLI not found", file=sys.stderr)
        return 127
    # CPU runs keep the compiled weights in memory: with --cache no, XNNPACK packs the weights again
    # for every signature, and a 27.3 GB Qwen3.6-27B int8 bundle was killed by the kernel at 125 GB
    # RSS on a 126 GiB host. With --cache memory the same question peaked at 27.5 GB and answered the
    # same (--cache disk also 27.5 GB, but it writes a 25.7 GB file beside the bundle). The GPU backend
    # has no memory mode.
    cache = "memory" if backend == "cpu" else "no"
    try:
        proc = subprocess.run(
            [cli, "run", model, "--prompt", prompt, "--backend", backend,
             "--max-num-tokens", str(max_tokens), "--top-k", "1", "--cache", cache],
            capture_output=True, text=True)
    except OSError as e:
        print(f"FAILED: could not start litert-lm CLI: {e}", file=sys.stderr)
        return 127
    sys.stderr.write(proc.stderr)
    if proc.returncode == 127:
        print("FAILED: litert-lm command could not start (exit 127)", file=sys.stderr)
        return 127
    text = strip_channels(proc.stdout).rstrip("\n")
    if proc.returncode != 0 and not text.strip():
        print(f"FAILED: litert-lm exit {proc.returncode}")
        return 1
    # a run that filled the cache still hands back what it generated, as litert-mac-verify does
    print("OUTPUT: [" + text.replace("\n", "⏎") + "]")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

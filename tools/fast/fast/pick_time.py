"""One isolated process per observation, including when a device command does the timing."""
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .errors import Refused, Unusable
from .pick_search import Expired, METRICS


def rates(output):
    try:
        result = json.loads(output)
        if all(type(result[k]) in (int, float) and math.isfinite(result[k]) and result[k] > 0 for k in METRICS):
            return {k: result[k] for k in METRICS}
    except (ValueError, KeyError, TypeError, OverflowError):
        pass
    raise Refused('The timer must print JSON with positive numbers for "reply" and "prompt".')


def execute(command, limit, env):
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, start_new_session=os.name == "posix")
    except OSError as e:
        raise Unusable(f"Cannot start {command[0]} ({e}).") from None
    try:
        out, err = process.communicate(timeout=limit)
    except BaseException:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()
        raise
    if process.returncode:
        lines = (err or out).decode(errors="replace").strip().splitlines()
        reason = next((line for line in reversed(lines) if "DestroyAccelerator" not in line), "")
        raise Refused(f"The timer exited with code {process.returncode}. {reason[:300]}")
    return rates(out)


class Timer:
    def __init__(self, a, slots, folder, deadline):
        self.deadline, self.folder = deadline, folder
        self.env = os.environ.copy()
        self.env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[1]), self.env.get("PYTHONPATH"))))
        if a.time_with is not None:
            try:
                self.command = shlex.split(a.time_with)
            except ValueError as e:
                raise Unusable(f"Cannot read --time-with ({e}).") from None
            if not self.command:
                raise Unusable("Give a command with --time-with.")
            self.custom = True
        else:
            reply = min(128, max(1, slots - 66))
            long = min(1024, slots - reply - 2)
            if long < 2:
                raise Unusable("The cache is too short for a prompt and reply.")
            short = min(64, long)
            print(f"Time {short} and {long} prompt tokens with {reply} greedy reply tokens each. Give both lengths equal weight.")
            self.command = [sys.executable, "-m", "fast.pick_time", a.path, str(a.threads), str(short), str(long), str(reply), str(Path(folder) / "prompts.json")]
            self.custom = False

    def check_time(self):
        if time.monotonic() >= self.deadline:
            raise Expired

    def __call__(self, path):
        with tempfile.TemporaryDirectory(dir=self.folder) as cache:
            command = self.command + ([] if self.custom else [cache]) + [str(path)]
            self.check_time()
            left = self.deadline - time.monotonic()
            try:
                return execute(command, min(900, left), self.env)
            except subprocess.TimeoutExpired:
                if left <= 900:
                    raise Expired from None
                raise Refused("The timer did not finish in 15 minutes.") from None


def benchmark(backend, threads, short, long, reply, prompts, cache, path):
    import litert_lm as lm
    from litert_lm._ffi import call_checked

    class Engine(lm.Engine):
        # Benchmark.run fixes the decode count but has no sampler argument.
        # Apply its engine settings to a session with an explicit greedy sampler.
        def _configure_engine_settings(self, settings, enable_benchmark):
            super()._configure_engine_settings(settings, enable_benchmark)
            call_checked(self._lib, "litert_lm_engine_settings_set_num_decode_tokens", settings, int(reply))
            if backend != "cpu":
                call_checked(self._lib, "litert_lm_engine_settings_set_gpu_wait_for_weight_uploads", settings, True)

    device = lm.Backend.CPU(thread_count=int(threads)) if backend == "cpu" else lm.Backend.GPU()
    samples = []
    with Engine(path, backend=device, cache_dir=cache, enable_benchmark=True) as engine:
        sizes = int(short), int(long)
        prompts = Path(prompts)
        if prompts.exists():
            texts = json.loads(prompts.read_text())
            with engine.create_session(apply_prompt_template=False) as warmup:
                warmup.run_prefill(["a"])
        else:
            from .prompt_graphs import text_of, tokens_with

            count = tokens_with(engine)
            texts = [text_of(count, size, size + 1) for size in sizes]
            if not all(texts):
                raise ValueError("The tokenizer could not make both prompt lengths.")
            prompts.write_text(json.dumps(texts))
        for size, prompt in zip(sizes, texts, strict=True):
            sampler = lm.SamplerConfig(top_k=1, seed=0)
            with engine.create_session(apply_prompt_template=False, sampler_config=sampler, max_output_tokens=int(reply)) as session:
                session.run_prefill([prompt])
                session.run_decode()
                info = session.get_benchmark_info()
                if info.last_prefill_token_count != size or info.last_decode_token_count != int(reply):
                    raise ValueError(f"The runtime read {info.last_prefill_token_count} tokens and returned {info.last_decode_token_count}.")
                samples.append(dict(reply=info.last_decode_tokens_per_second, prompt=info.last_prefill_tokens_per_second))
    return {m: math.sqrt(samples[0][m] * samples[1][m]) for m in METRICS}


if __name__ == "__main__":
    print(json.dumps(benchmark(*sys.argv[1:])))

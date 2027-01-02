"""Do both files say the same about one picture or one sound? Each file runs in a process of its own."""
import json
import re
import struct
import sys
import tempfile
import zlib
from pathlib import Path

QUESTION = "What is this?"


def picture(side=224):
    """A PNG: a dark square on a light ground with a ramp of red."""
    rows = bytearray()
    for y in range(side):
        rows.append(0)
        for x in range(side):
            rows += bytes((40, 40, 60) if side // 4 < x < side // 2 and side // 4 < y < 3 * side // 4 else (x * 255 // side, 220, 230))
    part = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">2I5B", side, side, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(bytes(rows))) + part(b"IEND", b"")


def sound(rate=16000):
    """A WAV: one second that goes up and down 440 times."""
    wave = b"".join(struct.pack("<h", 8000 if (i * 880 // rate) % 2 else -8000) for i in range(rate))
    return b"RIFF" + struct.pack("<I", 36 + len(wave)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, 2 * rate, 2, 16) + b"data" + struct.pack("<I", len(wave)) + wave


def cpu_refused(fault):
    if re.search(r"exit -|signal |crash|segmentation fault", fault, re.I):
        return False
    return re.search(r"no CPU .*kernel|(?:unimplemented|unsupported)[: ]+.*\b(?:op|operator|kernel|graph|CPU)s?\b|"
                     r"CPU (?:backend )?does not support|not supported (?:by|on) (?:the )?CPU|could not find (?:a )?kernel|no (?:registered )?kernel for", fault, re.I)


def compare(old, new, threads, moved, *, gpu=False, details=None):
    """A sentence, or Refused. `moved` maps each moved kind to whether a CPU rounds its products more."""
    from .check_original import in_own_process
    from .check_stopped import NotFinished
    from .errors import Refused
    from .stop_list import returned

    kinds = [kind for kind in ("image", "audio") if kind in moved]
    for backend in ("cpu", "gpu") if gpu else ("cpu",):
        where = "a CPU" if backend == "cpu" else "the GPU backend"
        before, fault = in_own_process("fast.check_media", old, threads, backend, *kinds)
        if not fault:
            after, fault = in_own_process("fast.check_media", new, threads, backend, *kinds)
        if not fault:
            break
        if backend == "cpu" and cpu_refused(fault):
            if gpu:
                continue
            side = "OLD" if before is None else "NEW"
            raise NotFinished(f"{side} cannot run the picture or sound graph on a CPU ({fault}).", check="media")
        if before is None:
            raise NotFinished(f"OLD gives no answer on {where} ({fault}), so no runtime has read the new file. Its numbers are those of OLD. "
                              "Ask it about one of your own pictures or sounds.", again=False)
        raise Refused(f"OLD runs on {where} and the new file does not ({fault}).")
    if not len(kinds) == len(before) == len(after):
        raise Refused("A reply is missing.")
    if details is not None:
        details["backend"] = backend
    same = returned(old, new)
    before = [b if same(a, b) else a for a, b in zip(before, after)]
    return " ".join(verdict(kind, a.strip(), b.strip(), moved[kind] and backend == "cpu", where) for kind, a, b in zip(kinds, before, after))


def verdict(kind, a, b, rounds, where):
    from .errors import Refused

    if a == b:
        return f"On {where} both files say the same about one {kind}." if a else f"On {where} both files run with one {kind}, and both say nothing about it."
    if not rounds:
        raise Refused(f"The two files do not say the same about one {kind}: {a!r} and {b!r}.")
    if not b:
        raise Refused(f"The new file says nothing about one {kind}. OLD says {a!r}.")
    return f"About one {kind} OLD says {a!r} on a CPU, and the new file {b!r}. A CPU rounds more in the file that holds these matrices outside. Try some of your own."


def main(path, threads, backend, *kinds):
    import litert_lm as lm

    device = lm.Backend.GPU() if backend == "gpu" else lm.Backend.CPU(thread_count=int(threads))
    more = dict(vision_backend=device, max_num_images=1) if "image" in kinds else {}
    if "audio" in kinds:
        more["audio_backend"] = device
    replies = []
    with tempfile.TemporaryDirectory(prefix="fast-media-") as folder, lm.Engine(path, backend=device, cache_dir=":nocache", **more) as engine:
        for kind in kinds:
            file = Path(folder) / ("a.png" if kind == "image" else "a.wav")
            file.write_bytes(picture() if kind == "image" else sound())
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                reply = talk.send_message({"role": "user", "content": [{"type": kind, "path": str(file)}, {"type": "text", "text": QUESTION}]}, max_output_tokens=16)
            replies.append("".join(part.get("text", "") for part in reply["content"]))
    print(json.dumps(replies))


if __name__ == "__main__":
    main(*sys.argv[1:])

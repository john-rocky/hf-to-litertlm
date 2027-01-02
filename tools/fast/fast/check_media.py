"""Do both files say the same about one picture and one sound? Each file runs in a process of its own, on a CPU."""
import json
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


def compare(old, new, threads=4, rounds=()):
    """A sentence, or Refused. `rounds` names the kinds for which a CPU now computes some products less exactly, so that a reply may change."""
    from .check_original import in_own_process
    from .check_stopped import NotFinished
    from .container import Container
    from .errors import Refused
    from .outside_weights import is_media

    types = " ".join(s.model_type for s in Container(new).sections if is_media(s))
    kinds = [kind for kind, word in (("image", "vision"), ("audio", "audio")) if word in types]
    before, fault = in_own_process("fast.check_media", old, threads, *kinds)
    if fault:
        raise NotFinished(f"OLD gives no answer on this CPU ({fault}), so no runtime has read the new file. Its numbers are those of OLD. "
                          "Ask it about one of your own pictures or sounds.", again=False)
    after, fault = in_own_process("fast.check_media", new, threads, *kinds)
    if fault:
        raise Refused(f"OLD runs on this CPU and the new file does not ({fault}).")
    if not len(kinds) == len(before) == len(after):
        raise Refused("A reply is missing.")
    return " ".join(verdict(kind, a.strip(), b.strip(), kind in rounds) for kind, a, b in zip(kinds, before, after))


def verdict(kind, a, b, rounds):
    from .errors import Refused

    if a == b:
        return f"On a CPU both files say the same about one {kind}." if a else f"On a CPU both files run with one {kind}, and both say nothing about it."
    if not rounds:
        raise Refused(f"The two files do not say the same about one {kind}: {a!r} and {b!r}.")
    if not b:
        raise Refused(f"The new file says nothing about one {kind}. OLD says {a!r}.")
    return f"About one {kind} OLD says {a!r} on a CPU, and the new file {b!r}. A CPU rounds more in the file that holds these matrices outside. Try some of your own."


def main(path, threads, *kinds):
    import litert_lm as lm

    cpu = lm.Backend.CPU(thread_count=int(threads))
    more = dict(vision_backend=cpu, max_num_images=1) if "image" in kinds else {}
    if "audio" in kinds:
        more["audio_backend"] = cpu
    replies = []
    with tempfile.TemporaryDirectory(prefix="fast-media-") as folder, lm.Engine(path, backend=cpu, cache_dir=":nocache", **more) as engine:
        for kind in kinds:
            file = Path(folder) / ("a.png" if kind == "image" else "a.wav")
            file.write_bytes(picture() if kind == "image" else sound())
            with engine.create_conversation(sampler_config=lm.SamplerConfig(top_k=1)) as talk:
                reply = talk.send_message({"role": "user", "content": [{"type": kind, "path": str(file)}, {"type": "text", "text": QUESTION}]}, max_output_tokens=16)
            replies.append("".join(part.get("text", "") for part in reply["content"]))
    print(json.dumps(replies))


if __name__ == "__main__":
    main(*sys.argv[1:])

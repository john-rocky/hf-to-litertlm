"""Offline checks for recipes that embed Jinja instead of structured prefixes."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from chat_template_dual import messages, render_native
from verify_quality import QUESTIONS, SUFFIX

SPARK = (ROOT / "templates/spark25_think.jinja").read_text()
START, END = "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
SYSTEM = START + "<|System|>\nyou are a helpful assistant."


def check_forms(template, turns, expected, generate=True, extra=None):
    chat = messages(turns, "string")
    assert render_native(template, chat, generate, extra).encode() == expected.encode()
    for message in chat:
        text = message["content"]
        message["content"] = [{"type": "text", "text": text[:2]},
                              {"type": "text", "text": text[2:]}]
    assert render_native(template, chat, generate, extra).encode() == expected.encode()


@pytest.mark.parametrize("question", [q + SUFFIX for _, q, _ in QUESTIONS])
def test_spark_prompt(question):
    expected = SYSTEM + END + START + "<|User|>" + question + END + START + "<|Bot|><think>"
    check_forms(SPARK, [("user", question)], expected)


@pytest.mark.parametrize("generate,thinking", [(False, True), (True, True), (True, False)])
def test_spark_history(generate, thinking):
    turns = [("system", " Be brief.\n"), ("user", "  café?"), ("assistant", "Oui.\n"),
             ("system", "Now translate"), ("user", " ありがとう ")]
    expected = (SYSTEM + "\n\n Be brief.\n" + END + START + "<|User|>  café?" + END
                + START + "<|Bot|></think>Oui.\n" + END + START + "<|System|>\nNow translate" + END
                + START + "<|User|> ありがとう " + END)
    if generate:
        expected += START + "<|Bot|>" + ("<think>" if thinking else "</think>")
    check_forms(SPARK, turns, expected, generate, {"enable_thinking": thinking})


def test_spark_preface_and_empty_content():
    assert render_native(SPARK, [], False) == SYSTEM + END
    chat = [{"role": "system", "content": ""}, {"role": "user", "content": []}]
    assert render_native(SPARK, chat, False) == SYSTEM + "\n\n" + END + START + "<|User|>" + END


def test_s1_mini():
    template = (ROOT / "s1mini_work/s1mini_bundle.jinja").read_text()
    system = render_native(template, [], False)
    assert system.startswith("<|im_start|>system\nYou are a text normalizer")
    check_forms(template, [("system", "ignored"), ("user", "one two"), ("assistant", "One two.")],
                system + "<|im_start|>user\none two<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\nOne two.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_minicpm5_prepares_checkpoint_template(tmp_path, monkeypatch):
    # Cache a string-only template and capture what the recipe hands the exporter.
    recipe = Path("minicpm_work/convert_minicpm5_2b.sh")
    (tmp_path / recipe.parent).mkdir()
    shutil.copyfile(ROOT / recipe, tmp_path / recipe)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "chat_template_dual.py").symlink_to(ROOT / "scripts/chat_template_dual.py")
    (scripts / "export_simple_template.py").write_text("""
import sys
from pathlib import Path
out, template = map(Path, sys.argv[2:4])
out.mkdir()
(out / "model.litertlm").write_bytes(template.read_bytes())
""")
    source = ("{%- for message in messages -%}"
              "{{- message.content if message.content is string else '' -}}"
              "{%- endfor -%}")
    cached = tmp_path / "chat_template.jinja"
    cached.write_text(source)
    monkeypatch.setenv("OUT", str(tmp_path))
    monkeypatch.setenv("PY", sys.executable)
    monkeypatch.setenv("RECIPES", "int8")
    subprocess.run(["bash", recipe], cwd=tmp_path, check=True)
    assert cached.read_text() == source
    template = (tmp_path / "MiniCPM5-2B_int8.litertlm").read_text()
    check_forms(template, [("system", "First "), ("user", "second")], "First second")

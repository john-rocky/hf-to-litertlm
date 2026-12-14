from hf_to_litertlm import cli


def test_help_names_sam3_outputs(capsys):
    assert cli.main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert "SAM 3" in help_text and ".tflite graphs" in help_text and "pair comparison" in help_text

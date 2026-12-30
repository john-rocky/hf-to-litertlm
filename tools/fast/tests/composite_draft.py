"""One small random DFlash layer with the width and vocabulary of a local decoder."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_drafter import DFLASH, write_drafter
from fast.read_lm import read


def make(old, folder):
    config = read(old).config
    settings = DFLASH | dict(num_hidden_layers=1, hidden_size=config.hidden, vocab_size=config.vocab,
                             layer_types=["full_attention"], intermediate_size=128, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=32)
    return write_drafter(folder, settings, config)


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))

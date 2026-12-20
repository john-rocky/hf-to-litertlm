"""Strict CPU reference. Imported only in an isolated worker with approved sources."""

import json
import sys
from types import ModuleType

import torch
from torch import nn
from safetensors.torch import load_file


def unused(*args, **kwargs):
    raise RuntimeError("Unexpected training dependency in inference")


def build(src):
    PACK = src / "checkpoints/float32/en-es-it-pt"
    C = json.loads((PACK / "config.json").read_text())["runtime_config"]
    sys.path.insert(0, str(src / "train/zipformer_v9a"))
    for name in ("k2", "icefall", "icefall.utils", "lhotse", "lhotse.dataset"):
        sys.modules[name] = ModuleType(name)
    sys.modules["k2"].RaggedTensor = object  # type annotation
    sys.modules["lhotse.dataset"].SpecAugment = unused
    utils = sys.modules["icefall.utils"]
    utils.add_sos = utils.time_warp = unused
    utils.torch_autocast = lambda **kw: torch.autocast("cpu", **kw)
    utils.make_pad_mask = lambda n: torch.arange(n.max())[None, :] >= n[:, None]

    import scaling

    # Standalone activations use the same pure PyTorch formulas as the fused layers.
    scaling.SwooshL.forward = lambda self, x: scaling.SwooshLForward(x)
    scaling.SwooshR.forward = lambda self, x: scaling.SwooshRForward(x)
    from model import AsrModel
    from zipformer import Zipformer2
    from subsampling import Conv2dSubsampling
    from decoder import Decoder
    from joiner import Joiner

    state = load_file(str(PACK / "model.safetensors"), device="cpu")
    fields = (
        "num_encoder_layers downsampling_factor feedforward_dim num_heads encoder_dim "
        "query_head_dim value_head_dim pos_head_dim cnn_module_kernel"
    ).split()
    stacks = {k: tuple(C[f"{k}.{i}"] for i in range(C["n_stacks"])) for k in fields}
    first, width = stacks["encoder_dim"][0], max(stacks["encoder_dim"])
    vocab, d = C["vocab"], C["decoder_dim"]
    if any(k.startswith(("decoder.lstm", "joiner.duration_linear")) for k in state):
        raise ValueError("LSTM and duration heads are unsupported")
    encoder = Zipformer2(
        **stacks,
        output_downsampling_factor=2,
        pos_dim=C["pos_dim"],
        encoder_unmasked_dim=(192, 192, 256, 256, 256, 192),
        causal=True,
        chunk_size=(-1,),
        left_context_frames=(-1,),
    )
    encoder._force_chunk = (-1, -1)
    model = AsrModel(
        Conv2dSubsampling(80, first),
        encoder,
        Decoder(vocab, d, C["blank"], C["context"]),
        Joiner(width, d, C["joiner_dim"], vocab),
        encoder_dim=width,
        decoder_dim=d,
        vocab_size=vocab,
    )
    model.lang_embed = nn.Embedding(16, first)  # train.py, even with four active languages
    print(
        "strict load",
        len(state),
        "keys",
        "missing",
        sorted(set(model.state_dict()) - state.keys()),
        "unexpected",
        sorted(set(state) - model.state_dict().keys()),
    )
    model.load_state_dict(state, strict=True)
    print("parameters", sum(p.numel() for p in model.parameters()))
    return model.eval().requires_grad_(False)


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.dec = model.decoder

    def forward(self, ctx):
        return self.dec(ctx, need_pad=False)[:, 0]


def models(model, fixed=False):
    if fixed:
        from .fixed import Fixed

        encoder = Fixed(model).eval()
    else:

        def encoder(x, n, lang):
            model._v5_lang = lang
            return model.forward_encoder(x, n)

    def numpy_call(fn):
        @torch.no_grad()
        def call(*xs):
            out = fn(*(torch.from_numpy(x) for x in xs))
            if isinstance(out, tuple):
                return tuple(v.numpy() for v in out)
            return out.numpy()

        return call

    return tuple(map(numpy_call, (encoder, DecoderStep(model).eval(), model.joiner)))

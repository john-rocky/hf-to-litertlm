"""Export the pinned English Phonon checkpoint as three static, built-in LiteRT graphs."""

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from safetensors.torch import load_file
from transformers import GradiumPhononTTSForConditionalGeneration

LM_CONTEXT = 512
MIMI_HISTORY = 250
WIDTH = 512
HEADS = 8
HEAD_DIM = 64


def spec(shape, name):
    return tf.TensorSpec(shape, tf.float32, name=name)


def linear(x, weights, name):
    y = tf.matmul(x, weights[name + ".weight"], transpose_b=True)
    bias = weights.get(name + ".bias")
    return y if bias is None else y + bias


def norm(x, weights, name, eps):
    mean = tf.reduce_mean(x, -1, keepdims=True)
    centered = x - mean
    y = centered * tf.math.rsqrt(tf.reduce_mean(centered**2, -1, keepdims=True) + eps)
    if name:
        y = y * weights[name + ".weight"] + weights[name + ".bias"]
    return y


def transformer(x, kv, cos, sin, mask, weights, prefix, layers, layer_scale):
    """Consume a chunk. Return just its new K/V rows, leaving history storage to the host."""
    chunk = x.shape[0]
    delta = []

    def heads(t):
        return tf.transpose(tf.reshape(t, [chunk, HEADS, HEAD_DIM]), [1, 0, 2])

    def rotary(t):
        first, second = tf.split(t, 2, axis=-1)
        return t * cos + tf.concat([-second, first], -1) * sin

    # Slice with explicit extents and reshape. Integer indexing emits a
    # STRIDED_SLICE shrink_axis_mask that the WebGPU delegate refuses.
    history_shape = kv.shape.as_list()[1:]

    def history(i):
        return tf.reshape(tf.slice(kv, [i, 0, 0, 0], [1, *history_shape]), history_shape)

    for i in range(layers):
        p = f"{prefix}.{i}."
        h = norm(x, weights, p + "input_layernorm", 1e-5)
        q, k, v = [heads(linear(h, weights, p + "self_attn." + key + "_proj")) for key in "qkv"]
        q, k = rotary(q), rotary(k)
        delta.extend([k, v])
        keys = tf.concat([history(2 * i), k], 1)
        values = tf.concat([history(2 * i + 1), v], 1)
        scores = tf.matmul(q, keys, transpose_b=True) * (HEAD_DIM**-0.5)
        attended = tf.matmul(tf.nn.softmax(scores + mask), values)
        attended = tf.reshape(tf.transpose(attended, [1, 0, 2]), [chunk, WIDTH])
        h = linear(attended, weights, p + "self_attn.o_proj")
        if layer_scale:
            h *= weights[p + "self_attn_layer_scale.scale"]
        x += h
        h = norm(x, weights, p + "post_attention_layernorm", 1e-5)
        h = linear(tf.nn.gelu(linear(h, weights, p + "mlp.fc1")), weights, p + "mlp.fc2")
        if layer_scale:
            h *= weights[p + "mlp_layer_scale.scale"]
        x += h
    return x, tf.stack(delta)


def attention_specs(layers, chunk, history):
    return [
        spec([2 * layers, HEADS, history, HEAD_DIM], "kv"),
        spec([chunk, HEAD_DIM], "cos"),
        spec([chunk, HEAD_DIM], "sin"),
        spec([chunk, history + chunk], "mask"),
    ]


def backbone(weights):
    @tf.function(input_signature=[spec([1, WIDTH], "embedding"), *attention_specs(6, 1, LM_CONTEXT)])
    def step(embedding, kv, cos, sin, mask):
        h, delta = transformer(embedding, kv, cos, sin, mask, weights, "model.layers", 6, False)
        h = norm(h, weights, "model.norm", 1e-5)
        return dict(condition=h, eos=linear(h, weights, "eos_head"), delta=delta)

    return step


def flow(weights, time_embed, speaker):
    @tf.function(input_signature=[spec([1, WIDTH], "condition"), spec([1, 32], "noise")])
    def step(condition, noise):
        # One Euler step, t=0 to t=1. noise already includes sqrt(temperature).
        p = "flow_head."
        h = linear(noise, weights, p + "input_proj")
        c = tf.nn.silu(linear(condition, weights, p + "cond_proj") + time_embed)
        for i in range(6):
            b = f"{p}layers.{i}."
            shift, scale, gate = tf.split(linear(c, weights, b + "adaln_proj"), 3, -1)
            mod = norm(h, weights, b + "norm", 1e-6) * (1 + scale) + shift
            h += gate * linear(tf.nn.silu(linear(mod, weights, b + "fc1")), weights, b + "fc2")
        b = p + "final_layer."
        shift, scale = tf.split(linear(c, weights, b + "adaln_proj"), 2, -1)
        latent = noise + linear(norm(h, weights, None, 1e-6) * (1 + scale) + shift, weights, b + "proj")
        return dict(
            embedding=linear(latent, weights, "model.audio_latent_proj") + speaker,
            latent=latent * weights["latent_std"] + weights["latent_mean"],
        )

    return step


def mimi(weights):
    # Grouped input upsampler overlap, six-sample input history, then overlap and
    # residual convolution history at each upsampling stage, and final conv history.
    shapes = [(16, 512), (6, 512), (6, 256), (2, 256), (5, 128), (2, 128), (4, 64), (2, 64), (2, 64)]
    sizes = [int(np.prod(shape)) for shape in shapes]

    @tf.function(
        input_signature=[
            spec([1, 32], "latent"),
            spec([sum(sizes)], "state"),
            *attention_specs(2, 16, MIMI_HISTORY),
        ]
    )
    def decode(latent, state, kv, cos, sin, mask):
        histories = iter([tf.reshape(t, s) for t, s in zip(tf.split(state, sizes), shapes)])
        next_states = []

        def convolution(x, name):
            # PyTorch [out, in, kernel] -> TensorFlow [kernel, in, out].
            w = weights[name + ".weight"].transpose(2, 1, 0)
            if w.shape[0] > 1:
                x = tf.concat([next(histories), x], 0)
                next_states.append(x[-(w.shape[0] - 1) :])
            filtered = tf.nn.conv1d(tf.reshape(x, [1, *x.shape]), w, stride=1, padding="VALID")
            return tf.reshape(filtered, [-1, w.shape[-1]]) + weights[name + ".bias"]

        def transpose_conv(x, name, stride):
            # kernel = 2 * stride. Each input contributes to the current and
            # next stride-sized output blocks. Carry the last contribution.
            w = weights[name + ".weight"].transpose(0, 2, 1)
            channels = w.shape[-1]
            expanded = tf.reshape(tf.matmul(x, w.reshape(w.shape[0], -1)), [-1, 2 * stride, channels])
            first, tail = tf.split(expanded, 2, axis=1)
            previous = tf.concat([tf.reshape(next(histories), [1, stride, channels]), tail[:-1]], 0)
            next_states.append(tf.reshape(tail[-1:], [stride, channels]))
            return tf.reshape(first + previous, [-1, channels]) + weights[name + ".bias"]

        x = tf.matmul(latent, weights["latent_proj.weight"][:, :, 0], transpose_b=True)
        phases = weights["decoder.upsample.conv.weight"][:, 0, :].T
        # The WebGPU constant MUL path broadcasts phase zero over every row.
        # Each depthwise phase is an independent channelwise product.
        rows = [x * phase for phase in phases]
        x, tail = tf.concat(rows[:16], 0), tf.concat(rows[16:], 0)
        x += next(histories)
        next_states.append(tail)
        x, delta = transformer(x, kv, cos, sin, mask, weights, "decoder.decoder_transformer.layers", 2, True)
        p = "decoder.decoder_seanet.layers."
        x = convolution(x, p + "0.conv")
        for stage, stride in enumerate((6, 5, 4)):
            idx = 2 + 3 * stage
            x = transpose_conv(tf.nn.elu(x), f"{p}{idx}.conv", stride)
            b = f"{p}{idx + 1}.block."
            h = convolution(tf.nn.elu(x), b + "1.conv")
            x += convolution(tf.nn.elu(h), b + "3.conv")
        pcm = convolution(tf.nn.elu(x), p + "11.conv")
        return dict(
            pcm=tf.reshape(pcm, [1920]),
            delta=delta,
            next_state=tf.concat([tf.reshape(t, [-1]) for t in next_states], 0),
        )

    return decode


def save(graph, path, quantized):
    with tempfile.TemporaryDirectory() as tmp:
        module = tf.Module()
        tf.saved_model.save(module, tmp, signatures={"serving_default": graph.get_concrete_function()})
        converter = tf.lite.TFLiteConverter.from_saved_model(tmp)
        if quantized:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        path.write_bytes(converter.convert())


@torch.inference_mode()
def export(source, codec, output, recipe):
    output.mkdir(parents=True, exist_ok=True)
    model = GradiumPhononTTSForConditionalGeneration.from_pretrained(source, dtype=torch.float32).eval()
    weights = {k: t.numpy() for k, t in model.state_dict().items()}
    voice = load_file(source / "default-voice.safetensors")["speaker_wavs"][0].T.float()
    speaker = model.model.get_condition_embeds(torch.device("cpu")).numpy()
    bos = model.model.embed_audio_latents(model.model.bos_latent).numpy()
    time = [m(torch.full((1, 1), float(i))) for i, m in enumerate(model.flow_head.timestep_embeddings)]
    time_embed = ((time[0] + time[1]) / 2).numpy()
    for name, table in (
        ("voice", model.model.audio_prompt_proj(voice).numpy()),
        ("bos", bos),
        ("tokens", model.model.embed_tokens.weight.numpy()),
    ):
        table.astype("<f4", copy=False).tofile(output / (name + ".f32"))
    shutil.copyfile(source / "tokenizer.5.0.0.json", output / "tokenizer.json")
    shutil.copyfile(source / "LICENSE", output / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("NOTICE.txt"), output / "NOTICE.txt")
    for name, graph in [
        ("backbone", backbone(weights)),
        ("flow", flow(weights, time_embed, speaker)),
        ("mimi", mimi({k: t.float().numpy() for k, t in load_file(codec / "model.safetensors").items()})),
    ]:
        save(graph, output / (name + ".tflite"), recipe == "int8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "mimi", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--recipe", choices=["float32", "int8"], default="float32")
    args = parser.parse_args()
    export(args.source, args.mimi, args.output, args.recipe)

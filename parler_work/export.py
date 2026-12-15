"""Build fixed-size Parler inference graphs directly from the checkpoint tensors."""
import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pixai_work.export import Graph, OP, TT, add_tensor, fb
from parler_work.contract import CODEBOOKS, DAC_FRAMES, DESCRIPTION_LENGTH, LAYERS, MAX_LENGTH, PROMPT_LIMIT, WIDTH

DEC = "decoder.model.decoder."


class ParlerGraph(Graph):
    def __init__(self, weights, name, max_length):
        super().__init__()
        self.weights = weights
        self.cache = PROMPT_LIMIT + max_length
        self.sg.name = name
        self.model.description = "Parler-TTS " + name
        self.sg.inputs = []
        self.sg.outputs = []

    def input(self, name, shape, dtype=TT.FLOAT32):
        index = add_tensor(self.model, self.sg, name, dtype, shape)
        self.sg.inputs.append(index)
        return index

    def output(self, name, index):
        self.sg.tensors[index].name = name
        self.sg.outputs.append(index)

    def array(self, name):
        return self.weights.get_tensor(name).astype(np.float32, copy=False)

    def weight(self, name):
        return self.const(self.array(name), name)

    def linear(self, x, name):
        weight = self.weight(name + ".weight")
        return self.op("FULLY_CONNECTED", [x, weight, -1], (self.shape(x)[0], self.shape(weight)[0]),
                       "FullyConnectedOptions", asymmetricQuantizeInputs=True)

    def embedding(self, name, ids):
        return self.op("GATHER", [self.weight(name), ids], (1, WIDTH), axis=0)

    def add_position(self, embedding):
        position = self.input("position", (1,), TT.INT32)
        # Only positions within the fixed decoder cache are reachable.
        table = self.const(self.array(DEC + "embed_positions.weights")[:self.cache])
        pos = self.op("GATHER", [table, position], (1, WIDTH), axis=0)
        self.output("hidden", self.binary("ADD", embedding, pos))

    def prompt(self):
        ids = self.input("token", (1,), TT.INT32)
        self.add_position(self.embedding("embed_prompts.weight", ids))

    def audio(self):
        total = None
        for i in range(CODEBOOKS):
            ids = self.input(f"code{i}", (1,), TT.INT32)
            value = self.embedding(f"{DEC}embed_tokens.{i}.weight", ids)
            total = value if total is None else self.binary("ADD", total, value)
        self.add_position(total)

    def norm(self, x, name, rms=False):
        if not rms:
            x = self.binary("SUB", x, self.mean_channels(x))
        var = self.mean_channels(self.op("SQUARE", [x], self.shape(x)))
        var = self.binary("ADD", var, self.const([1e-6 if rms else 1e-5]))
        x = self.binary("MUL", x, self.op("RSQRT", [var], self.shape(var)))
        x = self.binary("MUL", x, self.weight(name + ".weight"))
        return x if rms else self.binary("ADD", x, self.weight(name + ".bias"))

    def heads(self, x):
        return self.transpose(self.reshape(x, (1, self.shape(x)[0], 16, 64)), (0, 2, 1, 3))

    def attention(self, q, k, v, bias):
        n, m = self.shape(q)[2], self.shape(k)[2]
        scores = self.op("BATCH_MATMUL", [q, k], (1, 16, n, m), "BatchMatMulOptions", adjY=True)
        scores = self.binary("ADD", scores, bias)
        prob = self.op("SOFTMAX", [scores], self.shape(scores), beta=1.)
        joined = self.op("BATCH_MATMUL", [prob, v], (1, 16, n, 64), "BatchMatMulOptions")
        return self.reshape(self.transpose(joined, (0, 2, 1, 3)), (n, WIDTH))

    def encoder(self):
        n = DESCRIPTION_LENGTH
        ids = self.input("description_ids", (n,), TT.INT32)
        x = self.op("GATHER", [self.weight("text_encoder.shared.weight"), ids], (n, WIDTH), axis=0)
        valid = self.input("valid", (n, 1))
        mask = self.reshape(self.binary("SUB", valid, self.const([1.])), (1, 1, 1, n))
        mask = self.binary("MUL", mask, self.const([1e9]))
        # T5's bidirectional relative position buckets, shared across all blocks.
        rel = np.arange(n)[None, :] - np.arange(n)[:, None]
        dist = np.abs(rel)
        bucket = np.where(dist < 8, dist, np.minimum(15, 8 + (
            np.log(np.maximum(dist, 8) / 8) / np.log(128 / 8) * 8).astype(int)))
        bucket += (rel > 0) * 16
        table = self.array("text_encoder.encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
        bias = self.binary("ADD", self.const(table[bucket].transpose(2, 0, 1)[None]), mask)
        for i in range(LAYERS):
            layer = f"text_encoder.encoder.block.{i}.layer."
            y = self.norm(x, layer + "0.layer_norm", rms=True)
            a = layer + "0.SelfAttention."
            q, k, v = [self.heads(self.linear(y, a + key)) for key in "qkv"]
            x = self.binary("ADD", x, self.linear(self.attention(q, k, v, bias), a + "o"))
            y = self.norm(x, layer + "1.layer_norm", rms=True)
            ff = layer + "1.DenseReluDense."
            act = self.linear(y, ff + "wi_0")
            act = self.op("GELU", [act], self.shape(act), "GeluOptions", approximate=True)
            y = self.binary("MUL", act, self.linear(y, ff + "wi_1"))
            x = self.binary("ADD", x, self.linear(y, ff + "wo"))
        x = self.norm(x, "text_encoder.encoder.final_layer_norm", rms=True)
        self.output("hidden", x)
        # Cross-attention keys and values are constant for the whole utterance.
        x = self.binary("MUL", x, valid)
        for i in range(LAYERS):
            for key in "kv":
                name = f"{DEC}layers.{i}.encoder_attn.{key}_proj"
                self.output(f"{key}{i}", self.heads(self.linear(x, name)))

    def step(self):
        x = self.input("hidden", (1, WIDTH))
        history_mask = self.input("history_mask", (1, 1, 1, self.cache))
        description_mask = self.input("description_mask", (1, 1, 1, DESCRIPTION_LENGTH))
        for i in range(LAYERS):
            layer = f"{DEC}layers.{i}."
            y = self.norm(x, layer + "self_attn_layer_norm")
            a = layer + "self_attn."
            q = self.heads(self.linear(y, a + "q_proj"))
            context = []
            for key in "kv":
                current = self.heads(self.linear(y, a + key + "_proj"))
                self.output(f"current_{key}{i}", current)
                past = self.input(f"past_{key}{i}", (1, 16, self.cache - 1, 64))
                context.append(self.op("CONCATENATION", [past, current], (1, 16, self.cache, 64), axis=2))
            y = self.attention(self.binary("MUL", q, self.const([0.125])), *context, history_mask)
            x = self.binary("ADD", x, self.linear(y, a + "out_proj"))
            y = self.norm(x, layer + "encoder_attn_layer_norm")
            a = layer + "encoder_attn."
            q = self.heads(self.linear(y, a + "q_proj"))
            context = [self.input(f"{key}{i}", (1, 16, DESCRIPTION_LENGTH, 64)) for key in "kv"]
            y = self.attention(self.binary("MUL", q, self.const([0.125])), *context, description_mask)
            x = self.binary("ADD", x, self.linear(y, a + "out_proj"))
            y = self.linear(self.norm(x, layer + "final_layer_norm"), layer + "fc1")
            y = self.op("GELU", [y], self.shape(y), "GeluOptions", approximate=False)
            x = self.binary("ADD", x, self.linear(y, layer + "fc2"))
        x = self.linear(self.norm(x, DEC + "layer_norm"), "decoder.lm_heads")
        self.output("logits", self.reshape(x, (CODEBOOKS, self.shape(x)[-1] // CODEBOOKS)))

    def snake(self, x, name):
        alpha = self.array(name + ".alpha").reshape(-1)
        y = self.binary("MUL", x, self.const(alpha))
        y = self.op("SIN", [y], self.shape(y))
        y = self.op("SQUARE", [y], self.shape(y))
        return self.binary("ADD", x, self.binary("MUL", y, self.const(1 / (alpha + 1e-9))))

    def conv(self, x, name, dilation=1, stride=1):
        weight = self.array(name + ".weight")
        bias = self.weight(name + ".bias")
        time = self.shape(x)[2]
        if stride == 1:
            kernel = self.const(weight.transpose(0, 2, 1)[:, None, :, :], name + ".weight")
            return self.op("CONV_2D", [x, kernel, bias], (1, 1, time, len(weight)), "Conv2DOptions",
                           padding=fb.Padding.SAME, strideH=1, strideW=1, dilationWFactor=dilation)
        shape = (1, 1, time * stride, weight.shape[1])
        kernel = self.const(weight.transpose(1, 2, 0)[:, None, :, :], name + ".weight")
        out = self.op("TRANSPOSE_CONV", [self.const(shape, dtype=np.int32), kernel, x, bias], shape,
                      "TransposeConvOptions", padding=fb.Padding.SAME, strideH=1, strideW=stride)
        for code in self.model.operatorCodes:
            if code.builtinCode == OP.TRANSPOSE_CONV:
                code.version = 3
        return out

    def codec(self):
        prefix = "audio_encoder.decoder."
        # Fold each 1x1 output projection into its 1,024-entry codebook.
        x = None
        for i in range(CODEBOOKS):
            quantizer = f"audio_encoder.quantizer.quantizers.{i}."
            code = self.array(quantizer + "codebook.weight")
            projection = self.array(quantizer + "out_proj.weight")[:, :, 0]
            table = self.const(code @ projection.T + self.array(quantizer + "out_proj.bias"))
            ids = self.input(f"codes{i}", (DAC_FRAMES,), TT.INT32)
            entry = self.op("GATHER", [table, ids], (DAC_FRAMES, WIDTH), axis=0)
            x = entry if x is None else self.binary("ADD", x, entry)
        mask = self.input("mask0", (1, 1, DAC_FRAMES, 1))
        x = self.binary("MUL", self.reshape(x, (1, 1, DAC_FRAMES, WIDTH)), mask)
        x = self.binary("MUL", self.conv(x, prefix + "conv1"), mask)
        for i, stride in enumerate((8, 8, 4, 2)):
            block = prefix + f"block.{i}."
            x = self.conv(self.snake(x, block + "snake1"), block + "conv_t1", stride=stride)
            mask = self.input(f"mask{i+1}", (1, 1, self.shape(x)[2], 1))
            x = self.binary("MUL", x, mask)
            for unit, dilation in enumerate((1, 3, 9), 1):
                sub = block + f"res_unit{unit}."
                y = self.conv(self.snake(x, sub + "snake1"), sub + "conv1", dilation)
                y = self.conv(self.snake(y, sub + "snake2"), sub + "conv2")
                x = self.binary("MUL", self.binary("ADD", x, y), mask)
        x = self.conv(self.snake(x, prefix + "snake1"), prefix + "conv2")
        self.output("waveform", self.op("TANH", [x], self.shape(x)))


def export(snapshot, out, max_length=MAX_LENGTH):
    cfg = json.loads((snapshot / "config.json").read_text())
    dec, enc = cfg["decoder"], cfg["text_encoder"]
    if (dec["num_codebooks"], dec["num_hidden_layers"], dec["num_attention_heads"], dec["hidden_size"],
        dec["rope_embeddings"], dec["use_fused_lm_heads"], cfg["prompt_cross_attention"],
        enc["num_layers"], enc["d_model"], cfg["audio_encoder"]["upsampling_ratios"]) != (
            9, 24, 16, 1024, False, True, False, 24, 1024, [8, 8, 4, 2]):
        raise ValueError("checkpoint differs from the fixed T5, decoder or DAC layout")
    with safe_open(snapshot / "model.safetensors", framework="np") as weights:
        for kind in ("encoder", "prompt", "audio", "step", "codec"):
            name = "dac" if kind == "codec" else f"{kind}-f32"
            graph = ParlerGraph(weights, name, max_length)
            getattr(graph, kind)()
            graph.write(out / (name + ".tflite"))
            del graph


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else MAX_LENGTH)

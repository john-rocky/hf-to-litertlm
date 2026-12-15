"""Write variable-length Kokoro batch-one graphs using LiteRT builtins."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.wemm_writer import Graph, Writer, INT, FLOAT, fb


class KokoroGraph(Graph):
    """Shapes use eight time steps at serialization. Inputs resize at invocation."""

    def __init__(self, state, name, precision):
        super().__init__(Writer(None, "float32"), name)
        self.state = state
        self.precision = precision
        self.graph.inputs = []
        self.graph.outputs = []
        self.writer.model.signatureDefs = []
        self.weight_ids = {}

    def input(self, name, shape, variable_axis=None, dtype=FLOAT):
        t = self.tensor(shape, dtype, name)
        if variable_axis is not None:
            signature = list(shape)
            signature[variable_axis] = -1
            self.graph.tensors[t].shapeSignature = signature
        self.graph.inputs.append(t)
        return t

    def output(self, name, x):
        self.graph.tensors[x].name = name
        self.graph.outputs.append(x)

    def array(self, key):
        if key in self.state:
            return self.state[key].numpy()
        # The checkpoint stores legacy weight_norm parameters, normalized along dim 0.
        assert key.endswith(".weight"), key
        v, g = (self.state[key + suffix] for suffix in ("_v", "_g"))
        return torch._weight_norm(v, g, 0).numpy()

    def parameter(self, value, name):
        if name in self.weight_ids:
            return self.weight_ids[name]
        value = np.ascontiguousarray(value, dtype=np.float32)
        half = self.precision == "fp16" and value.size >= 256
        int8 = self.precision == "int8" and value.size >= 256 and name.endswith((".kernel", ".phases"))
        quant = None
        if int8:
            # OHWI filters use axis 0. Depthwise polyphase filters put output
            # channels last. Preserve a distinct scale per output in both cases.
            axis = 3 if value.shape[0] == 1 and name.endswith(".phases") else 0
            other = tuple(i for i in range(value.ndim) if i != axis)
            scale = np.maximum(np.max(np.abs(value), axis=other, keepdims=True) / 127, 1e-12)
            data = np.rint(value / scale).clip(-127, 127).astype(np.int8)
            dtype = fb.TensorType.INT8
            quant = fb.QuantizationParametersT()
            quant.quantizedDimension = axis
            quant.scale = scale.ravel()
            quant.zeroPoint = np.zeros(scale.size, np.int64)
        elif half:
            data, dtype = value.astype(np.float16), fb.TensorType.FLOAT16
        else:
            data, dtype = value, FLOAT
        t = self.tensor(value.shape, dtype, name, self.writer.buffer(name, data.tobytes()))
        self.graph.tensors[t].quantization = quant
        if half or int8:
            t = self.op("DEQUANTIZE", [t], value.shape, "Dequantize", version=5 if int8 else 3)
        self.weight_ids[name] = t
        return t

    def w(self, key):
        if key in self.weight_ids:
            return self.weight_ids[key]
        return self.parameter(self.array(key), key)

    def fc(self, x, key):
        w = self.w(key + ".weight")
        return self.op(
            "FULLY_CONNECTED",
            [x, w, self.w(key + ".bias")],
            [*self.shape(x)[:-1], self.shape(w)[0]],
            "FullyConnected",
            version=5,
            keepNumDims=True,
        )

    def view(self, x, *dims):
        # One inferred dimension lets the same graph handle every token/frame count.
        shape = list(dims)
        if -1 in dims:
            shape[dims.index(-1)] = int(-np.prod(self.shape(x)) // np.prod(dims))
        return self.op("RESHAPE", [x, self.const(dims, np.int32)], shape, "Reshape")

    def slice(self, x, axis, start, length):
        shape = list(self.shape(x))
        shape[axis] = length
        indices = self.const(np.arange(start, start + length), np.int32)
        return self.op("GATHER", [x, indices], shape, "Gather", axis=axis)

    def normalize(self, x, axis, eps):
        centered = self.binary("SUB", x, self.reduce("MEAN", x, axis))
        var = self.reduce("MEAN", self.unary("SQUARE", centered), axis)
        return self.mul(centered, self.unary("RSQRT", self.add(var, self.const(eps))))

    def norm_affine(self, x, key, eps):
        return self.add(self.mul(self.normalize(x, -1, eps), self.w(key + ".weight")), self.w(key + ".bias"))

    def styled(self, x, style, key, axis):
        h = self.fc(style, key + ".fc")
        c = self.shape(x)[-1]
        gamma = self.add(self.slice(h, -1, 0, c), self.const(1.0))
        beta = self.slice(h, -1, c, c)
        return self.add(self.mul(self.normalize(x, axis, 1e-5), gamma), beta)

    def lstm(self, x, key):
        x = self.view(x, 1, -1, self.shape(x)[-1])
        steps = self.shape(x)[1]

        def reverse(y):
            return self.op("REVERSE_V2", [y, self.const([1], np.int32)], self.shape(y), "ReverseV2")

        outputs = []
        for suffix in ("", "_reverse"):

            def gates(name, value):
                return [
                    self.parameter(a, key + "." + name + suffix + str(i))
                    for i, a in enumerate(np.split(value, 4))
                ]

            def array(name):
                return self.array(key + "." + name + "_l0" + suffix)

            w = gates("ih", array("weight_ih"))
            r = gates("hh", array("weight_hh"))
            b = gates("bias", array("bias_ih") + array("bias_hh"))
            units = self.shape(r[0])[0]
            states = [self.tensor((1, units)) for _ in range(2)]
            for t in states:
                self.graph.tensors[t].isVariable = True
            inputs = [reverse(x) if suffix else x, *w, *r, -1, -1, -1, *b, -1, -1, *states, -1, -1, -1, -1]
            y = self.op(
                "UNIDIRECTIONAL_SEQUENCE_LSTM",
                inputs,
                (1, steps, units),
                "UnidirectionalSequenceLSTM",
                fusedActivationFunction=fb.ActivationFunctionType.TANH,
            )
            outputs.append(reverse(y) if suffix else y)
        return self.view(self.concat(outputs, 2), -1, units * 2)

    def conv(self, x, key, stride=1, pad=None, dilation=1):
        # Activations are time-major [T,C]. A singleton height maps Conv1d to NHWC.
        w = self.array(key + ".weight")
        out, channels, taps = w.shape
        kernel = self.parameter(w.transpose(0, 2, 1)[:, None], key + ".kernel")
        bias = self.w(key + ".bias") if key + ".bias" in self.state else self.const(np.zeros(out))
        pad = dilation * (taps - 1) // 2 if pad is None else pad
        x = self.view(x, 1, 1, -1, channels)
        steps = self.shape(x)[2]
        same = stride == 1 and 2 * pad == dilation * (taps - 1)
        if not same and pad:
            pads = self.const([[0, 0], [0, 0], [pad, pad], [0, 0]], np.int32)
            x = self.op("PAD", [x, pads], (1, 1, steps + 2 * pad, channels), "Pad")
        length = (steps + 2 * pad - dilation * (taps - 1) - 1) // stride + 1
        y = self.op(
            "CONV_2D",
            [x, kernel, bias],
            (1, 1, length, out),
            "Conv2D",
            padding=fb.Padding.SAME if same else fb.Padding.VALID,
            strideH=1,
            strideW=stride,
            dilationHFactor=1,
            dilationWFactor=dilation,
        )
        return self.view(y, -1, out)

    def leaky(self, x, slope):
        return self.op("LEAKY_RELU", [x], self.shape(x), "LeakyRelu", alpha=slope)

    def text(self):
        n = 8
        ids = self.input("ids", [n], 0, INT)
        positions = self.input("positions", [n], 0, INT)
        styles = self.input("styles", [n, 128], 0)
        style = self.slice(styles, 0, 0, 1)

        def embed(key, indices):
            table = self.w(key + ".weight")
            return self.op("GATHER", [table, indices], [n, self.shape(table)[1]], "Gather", axis=0)

        prefix = "bert.embeddings."
        x = self.add(
            embed(prefix + "word_embeddings", ids),
            self.const(self.array(prefix + "token_type_embeddings.weight")[0]),
        )
        x = self.add(x, embed(prefix + "position_embeddings", positions))
        x = self.fc(
            self.norm_affine(x, prefix + "LayerNorm", 1e-12), "bert.encoder.embedding_hidden_mapping_in"
        )
        layer = "bert.encoder.albert_layer_groups.0.albert_layers.0."
        att = layer + "attention."
        for _ in range(12):
            q, k, v = [
                self.transpose(self.view(self.fc(x, att + name), -1, 12, 64), [1, 0, 2])
                for name in ("query", "key", "value")
            ]
            scores = self.mul(self.matmul(q, k, adj_y=True), self.const(0.125))
            probs = self.op("SOFTMAX", [scores], self.shape(scores), "Softmax", beta=1.0)
            y = self.view(self.transpose(self.matmul(probs, v), [1, 0, 2]), -1, 768)
            x = self.norm_affine(self.add(x, self.fc(y, att + "dense")), att + "LayerNorm", 1e-12)
            y = self.fc(x, layer + "ffn")
            y = self.op("GELU", [y], self.shape(y), "Gelu", approximate=True)
            x = self.norm_affine(
                self.add(x, self.fc(y, layer + "ffn_output")), layer + "full_layer_layer_norm", 1e-12
            )
        d = self.concat([self.fc(x, "bert_encoder"), styles], 1)
        for i in range(0, 6, 2):
            base = "predictor.text_encoder.lstms."
            d = self.lstm(d, base + str(i))
            d = self.concat([self.styled(d, style, base + str(i + 1), -1), styles], 1)
        logits = self.fc(self.lstm(d, "predictor.lstm"), "predictor.duration_proj.linear_layer")
        self.output("duration", self.reduce("SUM", self.unary("LOGISTIC", logits), -1))
        self.output("prosody_features", d)
        x = embed("text_encoder.embedding", ids)
        for i in range(3):
            base = f"text_encoder.cnn.{i}."
            x = self.normalize(self.conv(x, base + "0"), -1, 1e-5)
            x = self.leaky(self.add(self.mul(x, self.w(base + "1.gamma")), self.w(base + "1.beta")), 0.2)
        self.output("text_features", self.lstm(x, "text_encoder.lstm"))

    def upconv(self, x, key, stride, pad, depthwise=False):
        # Output at s*t+p receives input at t+j with tap p+pad-s*j.
        # Pack each phase as a convolution output channel, then interleave time.
        w = self.array(key + ".weight")
        cin, cout, k = w.shape
        steps = self.shape(x)[0]
        phases = np.zeros((stride, cout, 3, cin), np.float32)
        for p in range(stride):
            for j in (-1, 0, 1):
                tap = p + pad - j * stride
                if 0 <= tap < k:
                    phases[p, :, j + 1] = w[:, :, tap].T
        x = self.view(x, 1, 1, -1, cin)
        bias = self.array(key + ".bias")
        if depthwise:
            kernel = phases[:, 0].transpose(1, 2, 0).reshape(1, 1, 3, cin * stride)
            y = self.op(
                "DEPTHWISE_CONV_2D",
                [x, self.parameter(kernel, key + ".phases"), self.const(np.repeat(bias, stride))],
                (1, 1, steps, cin * stride),
                "DepthwiseConv2D",
                strideW=1,
                strideH=1,
                padding=fb.Padding.SAME,
                depthMultiplier=stride,
                dilationWFactor=1,
                dilationHFactor=1,
            )
            return self.view(self.transpose(self.view(y, -1, cin, stride), [0, 2, 1]), -1, cin)
        kernel = phases.reshape(stride * cout, 1, 3, cin)
        y = self.op(
            "CONV_2D",
            [x, self.parameter(kernel, key + ".phases"), self.const(np.tile(bias, stride))],
            (1, 1, steps, stride * cout),
            "Conv2D",
            strideW=1,
            strideH=1,
            padding=fb.Padding.SAME,
            dilationWFactor=1,
            dilationHFactor=1,
        )
        return self.view(y, -1, cout)

    def residual(self, x, style, key, up=False):
        def affine(y, name):
            # InstanceNorm affine weights missing in v1.0 default to (1, 0).
            return self.styled(y, style, key + "." + name, 0)

        y = self.leaky(affine(x, "norm1"), 0.2)
        if up:
            y = self.upconv(y, key + ".pool", 2, 1, depthwise=True)
        y = self.conv(y, key + ".conv1")
        y = self.conv(self.leaky(affine(y, "norm2"), 0.2), key + ".conv2")
        if up:
            x = self.view(self.concat([x, x], 1), -1, self.shape(x)[1])
        if self.shape(x)[1] != self.shape(y)[1]:
            x = self.conv(x, key + ".conv1x1")
        return self.mul(self.add(y, x), self.const(2**-0.5))

    def prosody(self):
        x = self.input("features", (8, 640), 0)
        style = self.input("style", (1, 128))
        x = self.lstm(x, "predictor.shared")
        for name in ("F0", "N"):
            y = x
            for i in range(3):
                y = self.residual(y, style, f"predictor.{name}.{i}", up=i == 1)
            self.output(name, self.conv(y, f"predictor.{name}_proj"))

    def snake_block(self, x, style, key):
        for i, dilation in enumerate((1, 3, 5)):
            y = x
            for j in (1, 2):
                y = self.styled(y, style, f"{key}.adain{j}.{i}", 0)
                alpha = self.array(f"{key}.alpha{j}.{i}").reshape(-1)
                sine = self.unary("SIN", self.mul(y, self.const(alpha)))
                y = self.add(y, self.mul(self.unary("SQUARE", sine), self.const(1 / alpha)))
                y = self.conv(y, f"{key}.convs{j}.{i}", dilation=dilation if j == 1 else 1)
            x = self.add(x, y)
        return x

    def inverse_stft(self, x):
        # Fold the 20-point real inverse DFT, periodic Hann and 5-sample hop into
        # one polyphase convolution. The extra constant channel sums window^2
        # over the same frames, including the two centered boundaries.
        n, hop = 20, 5
        mag = self.unary("EXP", self.slice(x, 1, 0, 11))
        phase = self.unary("SIN", self.slice(x, 1, 11, 11))
        real = self.mul(mag, self.unary("COS", phase))
        imag = self.mul(mag, self.unary("SIN", phase))
        ones = self.add(self.mul(self.slice(mag, 1, 0, 1), self.const(0.0)), self.const(1.0))
        bins = self.concat([real, imag, ones], 1)
        window = np.hanning(n + 1)[:-1]
        scale = np.array([1] + [2] * 9 + [1]) / n
        angles = np.arange(11) * 2 * np.pi / n
        weights = np.zeros((hop * 2, 1, 4, 23), np.float32)
        for p in range(hop):
            for j in range(4):
                t = (3 - j) * hop + p
                weights[p, 0, j, :11] = np.cos(t * angles) * scale * window[t]
                weights[p, 0, j, 11:22] = -np.sin(t * angles) * scale * window[t]
                weights[hop + p, 0, j, 22] = window[t] ** 2
        frames = self.shape(x)[0]
        padded = self.op(
            "PAD",
            [self.view(bins, 1, 1, -1, 23), self.const([[0, 0], [0, 0], [1, 1], [0, 0]], np.int32)],
            (1, 1, frames + 2, 23),
            "Pad",
        )
        wave = self.op(
            "CONV_2D",
            [padded, self.const(weights), self.const(np.zeros(2 * hop))],
            (1, 1, frames - 1, 2 * hop),
            "Conv2D",
            strideW=1,
            strideH=1,
            dilationWFactor=1,
            dilationHFactor=1,
            padding=fb.Padding.VALID,
        )
        wave = self.view(wave, -1, 2 * hop)
        return self.view(self.binary("DIV", self.slice(wave, 1, 0, hop), self.slice(wave, 1, hop, hop)), -1)

    def decoder(self):
        asr = self.input("features", (8, 512), 0)
        f0 = self.input("F0", (16, 1), 0)
        noise = self.input("N", (16, 1), 0)
        style = self.input("style", (1, 128))
        harmonics = self.input("harmonics", (8 * 120 + 1, 22), 0)
        f0 = self.conv(f0, "decoder.F0_conv", stride=2)
        noise = self.conv(noise, "decoder.N_conv", stride=2)
        x = self.residual(self.concat([asr, f0, noise], 1), style, "decoder.encode")
        residual = self.conv(asr, "decoder.asr_res.0")
        for i in range(4):
            x = self.residual(
                self.concat([x, residual, f0, noise], 1), style, f"decoder.decode.{i}", up=i == 3
            )
        gen = "decoder.generator."
        for i, stride in enumerate((10, 6)):
            h = self.conv(
                harmonics, gen + f"noise_convs.{i}", stride=6 if i == 0 else 1, pad=3 if i == 0 else 0
            )
            h = self.snake_block(h, style, gen + f"noise_res.{i}")
            x = self.upconv(self.leaky(x, 0.1), gen + f"ups.{i}", stride, stride // 2)
            if i == 1:
                x = self.concat([self.slice(x, 0, 1, 1), x], 0)
            x = self.add(x, h)
            a, b, c = [self.snake_block(x, style, gen + f"resblocks.{i * 3 + j}") for j in range(3)]
            x = self.mul(self.add(self.add(a, b), c), self.const(1 / 3))
        x = self.conv(self.leaky(x, 0.01), gen + "conv_post")
        self.output("waveform", self.inverse_stft(x))


def export(source, out, voice, precision):
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = torch.load(source / "kokoro-v1_0.pth", map_location="cpu", weights_only=True)
    state = {
        part + "." + k.removeprefix("module."): v for part, values in parts.items() for k, v in values.items()
    }
    for stage in ("text", "prosody", "decoder"):
        graph = KokoroGraph(state, stage, precision if stage == "decoder" else "float32")
        getattr(graph, stage)()
        (out / (stage + ".tflite")).write_bytes(graph.writer.header())
        del graph
    gen = "decoder.generator.m_source.l_linear."
    pack = torch.load(source / "voices" / f"{voice}.pt", map_location="cpu", weights_only=True)
    if pack.ndim != 3 or pack.shape[1:] != (1, 256) or len(pack) < 510:
        raise ValueError(f"unexpected {voice} pack dimensions {tuple(pack.shape)}")
    pack.numpy().astype("<f4").tofile(out / "voice.f32")
    source_coefficients = np.r_[state[gen + "weight"].numpy().ravel(), state[gen + "bias"].numpy()]
    source_coefficients.astype("<f4").tofile(out / "source.f32")
    config = json.loads((source / "config.json").read_text())
    (out / "kokoro.json").write_text(
        json.dumps(
            dict(voice=voice, vocab=config["vocab"], sample_rate=24000, precision=precision),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("out")
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--precision", choices=("float32", "fp16", "int8"), default="float32")
    export(**vars(parser.parse_args()))

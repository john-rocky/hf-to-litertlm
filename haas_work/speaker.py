"""ReDimNet2-B6 fixed 5s enrollment export. Architecture from the vendored
MIT code under Haas-ASR src/haas_asr/_redimnet2 (Palabra.ai and per-file notices).
"""

import numpy as np

from .export import Export


class B6(Export):
    def bn(self, x, k, eps=1e-5):
        a = self.a(k + ".weight") / np.sqrt(self.a(k + ".running_var") + eps)
        return x * a + (self.a(k + ".bias") - self.a(k + ".running_mean") * a)

    def gn(self, x, k):
        n = x.sh[0]
        z = x.view(n, 64, 72)
        d = z - z.mean([0, 2])
        y = d * ((d * d).mean([0, 2]) + 1e-5).unary("RSQRT")
        return y.view(n, 4608) * self.a(k + ".weight") + self.a(k + ".bias")

    def norm(self, x, k):
        return x.norm(self.a(k + ".weight"), self.a(k + ".bias"), eps=1e-6)

    def mix(self, xs, k):
        w = self.a(k + ".w")[0, :, :, 0]
        w = np.exp(w - w.max(0))
        w = w / w.sum(0)
        x = xs[0] * w[0]
        for j in range(1, len(xs)):
            x = x + xs[j] * w[j]
        return x

    def conv2(self, x, k, dw=False, eps=None):
        w = self.a(k + ".weight")
        b = self.a(k + ".bias") if k + ".bias" in self.w else None
        return self.conv(x, w, b, same=True, dw=dw)

    def down(self, x, k):
        # Expand grouped filters as a block diagonal convolution for portability.
        w = self.a(k + ".weight")
        o, c, h, t = w.shape
        ic = x.sh[-1]
        groups = ic // c
        dense = np.zeros((o, ic, h, t), "f")
        for i in range(groups):
            a = slice(i * o // groups, (i + 1) * o // groups)
            dense[a, i * c : (i + 1) * c] = w[a]
        return self.conv(x, dense, self.a(k + ".bias"), stride=(h, t))

    def context(self, seq, k):
        x = self.norm(self.lin(seq, k + "red_dim_conv.0"), k + "red_dim_conv.1")
        n, d = x.sh
        for j in range(4):
            p = k + f"tcm.{j}."
            a = p + "dwconvs.0."
            z = self.conv(
                x.view(1, n, 1, d),
                self.a(a + "weight")[:, :, :, None],
                self.a(a + "bias"),
                same=True,
                dw=True,
            )
            z = self.bn(z.view(n, d), p + "norm")
            x = x + self.lin(
                self.op("GELU", [z], z.sh, "Gelu", approximate=False), p + "pwconv1"
            )
        p = k + "tcm.4."
        q, key, v = [
            self.lin(x, p + "attention." + name + "_proj")
            .view(n, 4, d // 4)
            .tr(1, 0, 2)
            for name in "qkv"
        ]
        att = (
            (q.mm(key, True) * ((d // 4) ** -0.5))
            .softmax()
            .mm(v)
            .tr(1, 0, 2)
            .view(n, d)
        )
        x = self.norm(x + self.lin(att, p + "attention.out_proj"), p + "layer_norm")
        y = self.lin(x, p + "feed_forward.intermediate_dense")
        y = (
            0.5
            * y
            * (1 + ((y + 0.044715 * y * y * y) * np.sqrt(2 / np.pi)).unary("TANH"))
        )
        x = self.norm(
            x + self.lin(y, p + "feed_forward.output_dense"), p + "final_layer_norm"
        )
        return seq + self.lin(x, k + "exp_dim_conv")

    def features(self):
        x = self.input("audio", [1, 80000])
        d = x - x.mean()
        x = d / ((d * d).mean().unary("SQRT") + 1e-8)
        x = x - self.cat([x.cut(1, 1, 2), x.cut(1, 0, 79999)], 1) * 0.97
        x = x.view(1, 80000, 1, 1).pad([(0, 0), (80, 80), (0, 0), (0, 0)])
        k = "spec.torchfbank.2."
        re, im = [
            self.conv(
                x, self.a(k + p + "_kernel_pt")[:, :, :, None], stride=(160, 1)
            ).view(499, 256)
            for p in ("real", "image")
        ]

        def clip(v):
            # Express the 1e8 upper clipping bound with exact binary scaling.
            z = self.binary("MAXIMUM", v, 1e-8)
            return self.binary("MINIMUM", z * (2**-12), 1e8 * (2**-12)) * 4096

        m = clip(self.fc(clip(re * re + im * im), self.a(k + "melbanks_pt")[:, :, 0]))
        y = (m + 1e-8).unary("LOG")
        return (y - y.mean(0)).cut(0, 0, 496).tr(1, 0).view(1, 72, 496, 1)

    def build(self):
        n = 496
        z = self.norm(self.conv2(self.features(), "backbone.stem.0"), "backbone.stem.1")
        xs = [self.gn(z.tr(0, 2, 1, 3).view(n, 4608), "backbone.stem_gnorm")]
        freq = 72
        for j, blocks in enumerate((3, 4, 5, 5, 4, 3)):
            p = f"backbone.stage{j}."
            z = self.mix(xs, p + "0").view(1, n, freq, 4608 // freq).tr(0, 2, 1, 3)
            z = self.down(z, p + "2")
            for i in range(3, 3 + blocks):
                k = p + str(i) + ".conv_block."
                y = self.conv2(self.conv2(z, k + "conv1", True), k + "conv1pw").unary(
                    "RELU"
                )
                y = self.bn(y, k + "bn1")
                y = self.conv2(self.conv2(y, k + "conv2", True), k + "conv2pw")
                z = (z + self.bn(y, k + "bn2")).unary("RELU")
            l = 3 + blocks
            if p + str(l) + ".0.weight" in self.w:
                z = self.bn(self.conv2(z, p + str(l) + ".0"), p + str(l) + ".1", 1e-6)
                l += 1
            _, freq, nt, c = z.sh
            seq = z.tr(0, 2, 1, 3).view(nt, 4608)
            y = self.context(seq, p + str(l + 1) + ".")
            if nt < n:
                y = self.cat([y.view(nt, 1, 4608)] * (n // nt), 1).view(n, 4608)
            xs.append(self.gn(y, p + str(l + 3)))
        x = self.mix(xs, "backbone.fin_wght1d").view(1, n, 9, 512)
        x = self.conv2(x, "backbone.head").tr(0, 1, 3, 2).view(n, 2016)
        mean = x.mean(0)
        d = x - mean
        std = ((d * d).sum(0) / (n - 1) + 1e-7).unary("SQRT")
        expand = self.const(np.ones((n, 1), "f"))
        y = self.cat([x, mean * expand, std * expand], 1)
        alpha = (
            self.lin(self.lin(y, "pool.linear1").unary("TANH"), "pool.linear2")
            .tr(1, 0)
            .softmax()
            .tr(1, 0)
        )
        mean = (alpha * x).sum(0)
        var = (alpha * (x * x)).sum(0) - mean * mean
        std = self.binary("MAXIMUM", var, 1e-7).unary("SQRT")
        out = self.lin(self.bn(self.cat([mean, std], 1), "bn"), "linear")
        self.outputs(
            voiceprint=out
            / self.binary("MAXIMUM", (out * out).sum().unary("SQRT"), 1e-9)
        )

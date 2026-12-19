"""Write fixed-batch offline graphs directly from the pinned checkpoint."""

import math

import torch

import numpy as np

from .graph import F, Graph, I, Model, s



class Export(Graph):
    def __init__(self, m, key, w):
        super().__init__(m, key)
        self.w = w

    def a(self, name):
        return self.w[name].float().numpy()

    def lin(self, x, k, quant=True):
        w = self.a(k + ".weight")
        b = self.a(k + ".bias") if k + ".bias" in self.w else None
        return self.fc(x, w.reshape(len(w), -1), b, k, quant)

    def ln(self, x, k, scale=1.0):
        return x.norm(self.a(k + ".weight"), self.a(k + ".bias"), scale=scale)

    def mel(self, sec):
        t = sec * 100
        n = 160 * t
        a = self.input("audio", [1, n])
        valid = self.input("n_valid", [1], I)

        def mask(bounds):
            bounds = np.asarray(bounds, dtype="i").reshape(1, -1)
            ok = self.op(
                "GREATER",
                [valid, self.ints(bounds)],
                bounds.shape,
                dt=s.TensorType.BOOL,
            )
            return self.op(
                "CAST", [ok], ok.sh, "Cast", inDataType=s.TensorType.BOOL, outDataType=F
            )

        x = (a - a.cut(1, 0, n - 1).pad([(0, 0), (1, 0)]) * 0.97) * mask(np.arange(n))
        # Centered 512-point DFT with exactly 400 nonzero-window taps.
        w = self.a("preprocessor.featurizer.window")
        d = (
            np.exp((-2j * np.pi / 512) * np.outer(np.arange(257), np.arange(56, 456)))
            * w
        )
        bank = np.r_[d.real, d.imag].astype("f")[:, None, :, None]
        z = self.conv(
            x.view(1, n, 1, 1).pad([(0, 0), (200, 40), (0, 0), (0, 0)]),
            bank,
            stride=(160, 1),
        ).view(t, 514)
        re, im = z.cut(1, 0, 257), z.cut(1, 257, 514)
        log = (
            (
                self.fc(re * re + im * im, self.a("preprocessor.featurizer.fb")[0])
                + 2**-24
            )
            .unary("LOG")
            .tr(1, 0)
        )
        mm = mask(160 * np.arange(1, t + 1) - 1)
        count = mm.sum()
        centered = (log - (log * mm).sum() / count) * mm
        features = centered / (
            ((centered * centered).sum() / (count - 1)).unary("SQRT") + 1e-5
        )
        self.outputs(
            features=features.view(1, 128, t),
            mel_mask=mm,
            frame_mask=mm.view(1, t // 8, 8).cut(2, 0, 1).view(1, t // 8),
        )

    def encoder(self, sec):
        t = sec * 100
        n = t // 8
        x = self.input("features", [1, 128, t]).tr(0, 2, 1).view(1, t, 128, 1)
        m = self.input("mel_mask", [1, t])


        def submask(r):
            return m.view(t // r, r).cut(1, 0, 1).view(1, t // r, 1, 1)

        x = x * m.view(1, t, 1, 1)
        for i, r in [(0, 2), (2, 4), (3, 4), (5, 8), (6, 8)]:
            k = "encoder.pre_encode.conv." + str(i)
            down = i in (0, 2, 5)
            if down:
                x = x.pad(
                    [(0, 0), (1, 0), (1, 0), (0, 0)]
                )  # symmetric padding's unused high edges omitted
            x = self.conv(
                x,
                self.a(k + ".weight"),
                self.a(k + ".bias"),
                (2, 2) if down else (1, 1),
                dw=i in (2, 5),
                quant=not down,
            )
            if i in (0, 3, 6):
                x = x.unary("RELU") * submask(r)
        x = self.lin(x.tr(0, 1, 3, 2).view(n, 4096), "encoder.pre_encode.out") * 32
        if "speaker_modulation.proj.0.weight" in self.w:
            sp = self.input("speaker_embedding", [1, 192])
            gate = self.input("speaker_weight", [1])
            # Both FiLM terms include a bias. Gate the projection, not its input.
            film = self.lin(sp, "speaker_modulation.proj.0", False) * gate
            x = x + x * film.cut(1, 0, 1024) + film.cut(1, 1024, 2048)
        valid = submask(8).view(n, 1)
        penalty = (valid.view(1, 1, n) - 1) * 10000
        # NeMo RelPositionalEncoding, with the origin at n-1.
        phase = torch.arange(n - 1, -n, -1, dtype=torch.float32)[:, None] * torch.exp(
            torch.arange(0, 1024, 2, dtype=torch.float32) * -(math.log(10000.0) / 1024)
        )
        pe = torch.stack([phase.sin(), phase.cos()], -1).flatten(1).numpy()
        # Uniform power-of-two scale before LN, preserving epsilon in the original units.
        scale = 0.125 if self.model.p == "f16" else 1.0
        for j in range(24):
            k = f"encoder.layers.{j}."

            def ff(v, num):
                a = k + "feed_forward" + str(num)
                h = self.ln(v, k + "norm_feed_forward" + str(num), scale)
                return (
                    v
                    + self.lin(self.lin(h, a + ".linear1").silu(), a + ".linear2") * 0.5
                )

            x = ff(x, 1)
            y = self.ln(x, k + "norm_self_att", scale)
            a = k + "self_attn."
            q, key, v = [
                self.lin(y, a + "linear_" + p).view(n, 8, 128).tr(1, 0, 2)
                for p in "qkv"
            ]
            u, b = [self.a(a + "pos_bias_" + p)[:, None, :] for p in "uv"]
            pos = (
                (pe @ self.a(a + "linear_pos.weight").T)
                .reshape(2 * n - 1, 8, 128)
                .transpose(1, 0, 2)
            )
            ac = (q + u).mm(key, True)
            bd = (q + b).mm(self.weight(pos), True)
            bd = (
                bd.pad([(0, 0), (0, 0), (1, 0)])
                .view(8, 2 * n, n)
                .cut(1, 1, 2 * n)
                .view(8, n, 2 * n - 1)
                .cut(2, 0, n)
            )
            probs = ((ac + bd) * (128**-0.5) + penalty).softmax()
            att = probs.mm(v).tr(1, 0, 2).view(n, 1024)
            x = x + self.lin(att, a + "linear_out") * valid
            y = self.lin(self.ln(x, k + "norm_conv", scale), k + "conv.pointwise_conv1")
            y = y.cut(1, 0, 1024) * y.cut(1, 1024, 2048).sigmoid() * valid
            d = self.a(k + "conv.depthwise_conv.weight")[:, :, :, None]
            y = self.conv(y.view(1, n, 1, 1024), d, same=True, dw=True).view(n, 1024)
            bn = k + "conv.batch_norm."
            mult = self.a(bn + "weight") / np.sqrt(self.a(bn + "running_var") + 1e-5)
            y = y * mult + (self.a(bn + "bias") - self.a(bn + "running_mean") * mult)
            x = x + self.lin(y.silu(), k + "conv.pointwise_conv2")
            x = self.ln(ff(x, 2), k + "norm_out", scale)
        self.outputs(
            enc=self.lin(x, "joint.enc").view(1, n, 640), hidden=x.view(1, n, 1024)
        )

    def predict(self):
        tok = self.input("token", [1, 1], I)

        table = self.weight(self.a("decoder.prediction.embed.weight"))
        x = (
            self.op("GATHER", [table, tok], (1, 1, 640), "Gather", axis=0).view(1, 640)
        )
        if "mode_tags.prednet_term" in self.w:
            x = x + self.input("mode", [1, 640])
        out = {}
        base = "decoder.prediction.dec_rnn."
        for i in range(2):
            k = base + f"layers.{i}."
            recname, convname = f"kda{i}_rec", f"kda{i}_conv"
            state = self.input(recname, (1, 5, 64, 64))
            cache = self.input(convname, (1, 960, 4))
            y = self.ln(x, base + "norms." + str(i))
            qkv = self.cat([self.lin(y, k + p + "_proj") for p in "qkv"], 1)
            new = self.cat([cache.cut(2, 1, 4), qkv.view(1, 960, 1)], 2)
            out[convname + "_out"] = new
            w = np.concatenate(
                [self.a(k + p + "_conv1d.weight") for p in "qkv"]
            ).reshape(1, 960, 4)
            z = (new * w).sum().silu().view(3, 5, 64)
            q, key, v = [z.cut(0, j, j + 1) for j in range(3)]

            def unit(t):
                return t * ((t * t).sum() + 1e-6).unary("RSQRT")

            q, key = unit(q) * 0.125, unit(key)

            def low(p):
                return self.lin(self.lin(y, k + p + "_proj.0"), k + p + "_proj.1").view(
                    1, 5, 64
                )

            g = low("f") + self.a(k + "dt_bias").reshape(1, 5, 64)
            # Stable softplus. Avoid exp overflow, use the limiting form for very negative gates.
            e = (g.unary("ABS") * (-1)).unary("EXP")
            soft = g.unary("RELU") + (e + 1).unary("LOG")
            decay = (soft * (-np.exp(self.a(k + "A_log")).reshape(1, 5, 1))).unary(
                "EXP"
            )
            beta = self.lin(y, k + "b_proj").sigmoid().view(1, 5, 1)
            state = state * decay.view(1, 5, 1, 64)
            delta = (v - state.mm(key.view(1, 5, 64, 1)).view(1, 5, 64)) * beta
            state = state + delta.view(1, 5, 64, 1) * key.view(1, 5, 1, 64)
            out[recname + "_out"] = state
            o = state.mm(q.view(1, 5, 64, 1)).view(1, 5, 64)
            o = (
                o
                * ((o * o).mean() + 1e-5).unary("RSQRT")
                * self.a(k + "o_norm.weight")
                * low("g").sigmoid()
            )
            x = x + self.lin(o.view(1, 320), k + "o_proj")
        self.outputs(dec_out=self.ln(x, base + "final_norm"), **out)

    def joint(self):
        enc = self.input("enc_frame", (1, 640))
        dec = self.input("dec_out", (1, 640))
        self.outputs(
            logits=self.lin(
                (enc + self.lin(dec, "joint.pred")).unary("RELU"), "joint.joint_net.2"
            )
        )

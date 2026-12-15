"""Static NHWC primitives for the Mirage graphs."""
import numpy as np

from nemoparse_work.graph import Graph, OP, TT, fb


class MirageGraph(Graph):
    def reduce(self, x, axes, code=OP.MEAN):
        shape = self.shape(x).copy()
        for axis in axes:
            shape[axis] = 1
        return self.op(code, [x, self.const(axes, TT.INT32)], shape, "Reducer", keepDims=True)

    def scale(self, x, value):
        return self.mul(x, self.const(np.atleast_1d(value)))

    def rms(self, x, scale=None):
        var = self.reduce(self.mul(x, x), [-1])
        inv = self.op(OP.RSQRT, [self.add(var, self.const([1e-6]))])
        y = self.mul(x, inv)
        return y if scale is None else self.scale(y, 1 + scale)

    def norm(self, x, name):
        return self.rms(x, self.weights[name + "/scale"])

    def sigmoid(self, x):
        return self.op(OP.LOGISTIC, [x])

    def silu(self, x):
        return self.mul(x, self.sigmoid(x))

    def bmm(self, x, y, transpose=False):
        a, b = self.shape(x), self.shape(y)
        assert a[-1] == b[-1 if transpose else -2]
        shape = list(np.broadcast_shapes(a[:-2], b[:-2])) + [a[-2], b[-2 if transpose else -1]]
        return self.op(OP.BATCH_MATMUL, [x, y], shape, "BatchMatMul", adjY=transpose)

    def attend(self, q, k, v, mask):
        scores = self.scale(self.bmm(q, k, True), self.shape(q)[-1] ** -.5)
        probs = self.op(OP.SOFTMAX, [self.add(scores, mask)], options="Softmax", beta=1.)
        return self.bmm(probs, v)

    def fc(self, x, matrix):
        # Constant weights are [out, in]. Flatten explicitly for older FC kernels.
        shape = self.shape(x)
        assert shape[-1] == self.shape(matrix)[1]
        rows = int(np.prod(shape[:-1]))
        out = self.shape(matrix)[0]
        y = self.linear(self.reshape(x, rows, shape[-1]), "", matrix, bias=False)
        return self.reshape(y, *shape[:-1], out)

    def project(self, x, name):
        return self.fc(x, self.matrix(self.weights[name + "/kernel"].T))

    def gather(self, x, indices, axis=0):
        shape = self.shape(x)
        return self.op(OP.GATHER, [x, indices], shape[:axis] + self.shape(indices) + shape[axis+1:],
                       "Gather", axis=axis)

    def rotate(self, x, cos, sin):
        shape = self.shape(x)
        half = shape[-1] // 2
        part = shape[:-1] + [half]
        a, b = [self.slice(x, [0] * (len(shape) - 1) + [i], part) for i in (0, half)]
        left = self.op(OP.SUB, [self.mul(a, cos), self.mul(b, sin)], options="Sub")
        return self.cat([left, self.add(self.mul(b, cos), self.mul(a, sin))], len(shape) - 1)

    def conv(self, x, name, stride=(1, 1), depthwise=True):
        w = self.weights[name]
        kh, kw, _, channels = w.shape
        _, h, width, _ = self.shape(x)
        sh, sw = stride
        # Symmetric padding matters on even inputs with stride 2.
        pads = [[0, 0], [kh//2]*2, [kw//2]*2, [0, 0]]
        x = self.op(OP.PAD, [x, self.const(pads, TT.INT32)],
                    [1, h + kh - 1, width + kw - 1, self.shape(x)[-1]], "Pad")
        kernel = w.transpose((2, 0, 1, 3) if depthwise else (3, 0, 1, 2))
        inputs = [x, self.const(kernel), self.const(np.zeros(channels))]
        shape = [1, (h + sh - 1)//sh, (width + sw - 1)//sw, channels]
        opts = dict(padding=fb.Padding.VALID, strideH=sh, strideW=sw, dilationHFactor=1, dilationWFactor=1)
        if depthwise:
            return self.op(OP.DEPTHWISE_CONV_2D, inputs, shape, "DepthwiseConv2D", depthMultiplier=1, **opts)
        return self.op(OP.CONV_2D, inputs, shape, "Conv2D", **opts)

"""Static LiteRT graphs for the two Clipstral towers, batch one."""
import uuid

import numpy as np
import torch
from safetensors import safe_open

from wemm_writer import FLOAT, INT, Graph, Writer, fb

LENGTH = 64
SIDE = 448


class DualWriter(Writer):
    def weight_blocks(self, name):
        if isinstance(name, tuple):
            key, start, width = name
            table = self.weights.get_slice(key)
            for row in range(0, table.get_shape()[0], 1024):
                yield table[row:row+1024, start:start+width].float().numpy()
        else:
            yield from super().weight_blocks(name)

    def row_scales(self, name):
        # Column shards share the full row's scale, exactly preserving
        # the values returned by the original lookup.
        return super().row_scales(name[0] if isinstance(name, tuple) else name)

    def quantized(self, name):
        # Only lookup and FC matrices use external buffers. Norms and the
        # patch convolution are inline float32 constants.
        return self.int8


def angles(length, head_dim, theta, grid=None):
    freq = 1 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    pos = torch.arange(length)
    if grid is None:
        return torch.outer(pos, freq).numpy()
    # The checkpoint alternates frequencies across axes, then concatenates
    # the height and width angles. The padded raster retains both coordinates.
    return torch.cat([torch.outer(pos // grid, freq[::2]),
                      torch.outer(pos % grid, freq[1::2])], dim=1).numpy()


class Tower(Graph):
    prefix = ""

    def fc(self, x, name):
        w = self.weight(name + ".weight")
        quant = self.graph.tensors[w].type == fb.TensorType.INT8
        return self.op("FULLY_CONNECTED", [x, w, -1], [self.shape(x)[0], self.shape(w)[0]],
                       "FullyConnected", version=12 if quant else 1, asymmetricQuantizeInputs=quant)

    def rms(self, x, name):
        var = self.reduce("MEAN", self.mul(x, x), -1)
        inv = self.unary("RSQRT", self.add(var, self.const(1e-5)))
        return self.mul(self.mul(x, inv), self.const(self.small_weight(name + ".weight")))

    def rotate(self, x, cos, sin):
        n, heads, dim = self.shape(x)
        pairs = self.reshape(x, n, heads, dim // 2, 2)
        a, b = (self.reshape(self.part(pairs, -1, i, 1), 1, n, heads, dim // 2) for i in (0, 1))
        # Keep real and imaginary components grouped. Applying the same
        # permutation to Q and K leaves every dot product unchanged.
        rotated = self.concat([self.binary("SUB", self.mul(a, cos), self.mul(b, sin)),
                               self.add(self.mul(b, cos), self.mul(a, sin))], 3)
        return self.reshape(rotated, n, heads, dim)

    def blocks(self, x, tower, mask, layers, heads, theta, grid=None):
        length, width = self.shape(x)
        dim = width // heads
        # WebGPU broadcasts the first row across all tokens for [S,1,D].
        phase = angles(length, dim, theta, grid)[None, :, None, :]
        cos, sin = self.const(np.cos(phase)), self.const(np.sin(phase))
        for i in range(layers):
            path = f"{tower}.layers.{i}."
            h = self.rms(x, path + "input_layernorm")
            attn = path + "self_attn."
            qkv = []
            for key in "qkv":
                t = self.reshape(self.fc(h, attn + key + "_proj"), length, heads, dim)
                if key != "v":
                    t = self.rotate(t, cos, sin)
                qkv.append(self.transpose(t, [1, 0, 2]))
            q, k, v = qkv
            scores = self.mul(self.matmul(q, k, adj_y=True), self.const(dim ** -0.5))
            probs = self.op("SOFTMAX", [self.add(scores, mask)], [heads, length, length],
                            "Softmax", beta=1.0)
            result = self.transpose(self.matmul(probs, v), [1, 0, 2])
            x = self.add(x, self.fc(self.reshape(result, length, width), attn + "o_proj"))
            h = self.rms(x, path + "post_attention_layernorm")
            gate = self.silu(self.fc(h, path + "mlp.gate_proj"))
            product = self.mul(gate, self.fc(h, path + "mlp.up_proj"))
            x = self.add(x, self.fc(product, path + "mlp.down_proj"))
        return x

    def project(self, pooled, name):
        y = self.fc(pooled, name)
        length = self.unary("SQRT", self.reduce("SUM", self.mul(y, y), -1))
        return self.binary("DIV", y, self.binary("MAXIMUM", length, self.const(1e-12)))

    def lookup(self, ids):
        name = "text_model.embed_tokens.weight"
        # WebGPU can bind only 128 MiB per buffer on some adapters.
        # Split columns, so all lookups use exactly the original IDs.
        rows, width = self.writer.weights.get_slice(name).get_shape()
        shards = 2 if self.writer.int8 else 8
        chunk = width // shards
        pieces = []
        for start in range(0, width, chunk):
            table = self.matrix(f"{name}.{start}", [rows, chunk], (name, start, chunk))
            piece = self.op("EMBEDDING_LOOKUP", [ids, table], [self.shape(ids)[0], chunk],
                            version=4 if self.writer.int8 else 1)
            pieces.append(piece)
        return self.concat(pieces, 1)

    def eos_mask(self, ids):
        eos = self.op("EQUAL", [ids, self.const(2, np.int32)], self.shape(ids), "Equal",
                      dtype=fb.TensorType.BOOL)
        return self.op("CAST", [eos], self.shape(ids), "Cast", dtype=FLOAT,
                       inDataType=fb.TensorType.BOOL, outDataType=FLOAT)

    def first_eos(self, match):
        # ARG_MAX on int32 fails WebGPU. The earliest match has the
        # largest descending position, represented exactly in float32.
        n = self.shape(match)[1]
        rank = self.mul(match, self.const(np.arange(n, 0, -1)))
        first = self.reduce("REDUCE_MAX", rank, 1)
        pos = self.add(self.mul(first, self.const(-1)), self.const(n))
        return self.op("CAST", [self.reshape(pos, 1)], [1], "Cast", dtype=INT,
                       inDataType=FLOAT, outDataType=INT)

    def merge(self, x, grid, width):
        # F.unfold orders the four positions inside each channel. LiteRT
        # SPACE_TO_DEPTH instead puts channels inside each position.
        patches = self.reshape(x, 1, grid, grid, width)
        blocks = self.op("SPACE_TO_DEPTH", [patches], [1, grid//2, grid//2, width*4],
                         "SpaceToDepth", blockSize=2)
        n = grid * grid // 4
        ordered = self.transpose(self.reshape(blocks, n, 4, width), [0, 2, 1])
        return self.reshape(ordered, n, width * 4)


def text_graph(writer, kind):
    n, width = LENGTH, 1792
    if kind == "embedder":
        g = Tower(writer, "embedder")
        token = g.tensor([1], INT, "token")
        # The encoder gets no IDs. Pass a flag alongside each embedding
        # to preserve first-EOS pooling even for a literal </s> in the text.
        row = g.concat([g.lookup(token), g.reshape(g.eos_mask(token), 1, 1)], 1)
        g.signature_io({"token": token}, g.reshape(row, 1, 1, width + 1))
        return
    g = Tower(writer, f"encoder_{n}" if kind == "encoder" else f"embed_{n}")
    if kind == "text":
        ids = g.tensor([1, n], INT, "input_ids")
        inputs = {"input_ids": ids}
        x = g.lookup(g.reshape(ids, n))
        index = g.first_eos(g.eos_mask(ids))
    else:
        # EmbeddingEngine appends EOS and supplies a prefix mask. Its pad
        # rows can contain uninitialized floats, so select rather than multiply.
        emb = g.tensor([1, n, width + 1], FLOAT, "embeddings")
        mask = g.tensor([1, n], FLOAT, "input_mask")
        inputs = {"embeddings": emb, "input_mask": mask}
        valid = g.op("GREATER", [mask, g.const(0)], [1, n], dtype=fb.TensorType.BOOL)
        rows = g.op("SELECT_V2", [g.reshape(valid, n, 1), g.reshape(emb, n, width + 1),
                                  g.const(0)], [n, width + 1])
        x = g.part(rows, 1, 0, width)
        index = g.first_eos(g.reshape(g.part(rows, 1, width, 1), 1, n))
    # Right padding is strictly in the future of every real query.
    causal = g.const(np.triu(np.full((n, n), -1e9, np.float32), k=1))
    x = g.blocks(x, "text_model", causal, 14, 14, 1e6)
    eos = g.op("GATHER", [x, index], [1, width], "Gather", axis=0)
    g.signature_io(inputs, g.project(g.rms(eos, "text_model.norm"), "text_model.text_projection"))


def image_graph(writer):
    g = Tower(writer, "image")
    grid, width = SIDE // 14, 1024
    pixels = g.tensor([1, SIDE, SIDE, 3], FLOAT, "pixel_values")
    valid = g.tensor([1, grid//2, grid//2, 1], FLOAT, "valid")
    # Reuse the merged-token mask for both key masking and max pooling.
    bias = g.mul(g.add(valid, g.const(-1)), g.const(1e9))
    expanded = g.op("DEPTH_TO_SPACE", [g.concat([bias]*4, 3)], [1, grid, grid, 1],
                    "DepthToSpace", blockSize=2)
    kernel = g.small_weight("vision_model.patch_conv.weight").transpose(0, 2, 3, 1)
    x = g.op("CONV_2D", [pixels, g.const(kernel), g.const(np.zeros(width))],
             [1, grid, grid, width], "Conv2D", padding=fb.Padding.VALID, strideH=14, strideW=14)
    x = g.rms(g.reshape(x, grid*grid, width), "vision_model.ln_pre")
    x = g.blocks(x, "vision_model", g.reshape(expanded, 1, 1, grid*grid), 24, 8, 1e4, grid)
    x = g.merge(g.rms(x, "vision_model.pre_mm_projector_norm"), grid, width)
    x = g.fc(x, "vision_model.patch_merger.merging_layer")
    x = g.rms(x, "vision_model.contrastive_pre_norm")
    pooled = g.reduce("REDUCE_MAX", g.add(x, g.reshape(bias, grid*grid//4, 1)), 0)
    g.signature_io({"pixel_values": pixels, "valid": valid},
                   g.project(pooled, "vision_model.visual_projection"))


def export(root, out, recipe, pin_metadata):
    with safe_open(root / "model.safetensors", framework="pt", device="cpu") as weights:
        for kind in ("text", "image", "embedder", "encoder"):
            writer = DualWriter(weights, recipe)
            if kind == "image":
                image_graph(writer)
            else:
                text_graph(writer, kind)
            writer.save(out / f"{kind}.tflite")
            print(f"Wrote {kind}.tflite", flush=True)
    pack(root, out, recipe, pin_metadata)


def pack(root, out, recipe, pin_metadata):
    metadata = out / "embedding_metadata.textproto"
    metadata.write_text("embedding_model_type { generic_model {} }\n"
                        "bos_token { token_ids { ids: 1 } }\neos_token { token_ids { ids: 2 } }\n")
    # Same contract as embedding_engine_work/pack_granite_embedding_r2.sh.
    # Pin the metadata in this process so verify_lock gets identical bytes.
    from bundle_types import build_bundle, model_type
    from litert_lm_builder import litertlm_builder as lb
    from mmembed_route import MODEL, PIN

    identity = f"{MODEL}@{PIN}/text/{recipe}/{LENGTH}"
    pin_metadata(str(uuid.uuid5(uuid.NAMESPACE_URL, identity)), "2026-12-01T16:42:58+00:00")
    builder = lb.LitertLmFileBuilder()
    builder.add_embedding_metadata(str(metadata))
    builder.add_tflite_model(str(out / "embedder.tflite"), model_type("embedder"))
    builder.add_tflite_model(str(out / "encoder.tflite"), model_type("text_encoder"))
    builder.add_hf_tokenizer(str(root / "tokenizer.json"))
    with (out / "text.litertlm").open("wb") as f:
        build_bundle(builder, f)

"""Run the small CLIP and HD projector on individual images in float64."""
import math

import numpy as np


def overview(page, size):
    """Interpolate the normalized pixels without rounding or clipping the result."""
    for axis in (0, 1):
        x = np.moveaxis(page, axis, 0)
        center = (np.arange(size)+.5)*len(x)/size - .5
        left = np.floor(center).astype(int)
        t = (center-left)[:, None, None]
        a, b, c, d = [x[(left+i).clip(0, len(x)-1)] for i in (-1, 0, 1, 2)]
        # Hermite interpolation with the slopes of the cubic kernel at each end.
        blend = b + t*t*(3-2*t)*(c-b) + .75*t*(1-t)*((1-t)*(c-a)-t*(d-b))
        page = np.moveaxis(blend, 0, axis)
    return page


def plain(rgb, weights, processor):
    w = {k.removeprefix("model.vision_embed_tokens.").removeprefix("img_processor.").removeprefix("vision_model."):
         v.astype("f8") for k, v in weights.items()}

    def linear(x, layer):
        return x @ w[layer+".weight"].T + w[layer+".bias"]

    def norm(x, layer):
        y = (x-x.mean(-1, keepdims=True))/np.sqrt(x.var(-1, keepdims=True)+1e-5)
        return y*w[layer+".weight"] + w[layer+".bias"]

    def encode(tile):
        patches = np.stack([tile[i:i+4, j:j+4] for i in range(0, 16, 4) for j in range(0, 16, 4)])
        x = np.einsum("nijc,dcij->nd", patches, w["embeddings.patch_embedding.weight"])
        x = np.vstack((w["embeddings.class_embedding"], x)) + w["embeddings.position_embedding.weight"]
        x = norm(x, "pre_layrnorm")
        for i in range(2):  # hidden_states[-2] of the three-block fixture
            layer = f"encoder.layers.{i}."
            y = norm(x, layer+"layer_norm1")
            q, k, v = [linear(y, layer+"self_attn."+a+"_proj").reshape(len(x), 2, 16).swapaxes(0, 1) for a in "qkv"]
            scores = q @ k.swapaxes(1, 2) / 4
            probs = np.exp(scores - scores.max(-1, keepdims=True))
            y = (probs / probs.sum(-1, keepdims=True)) @ v
            x += linear(y.swapaxes(0, 1).reshape(x.shape), layer+"self_attn.out_proj")
            y = linear(norm(x, layer+"layer_norm2"), layer+"mlp.fc1")
            x += linear(y/(1+np.exp(-1.702*y)), layer+"mlp.fc2")
        return x[1:].reshape(2, 2, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(2, 2, 128)

    def lines(x):
        return np.vstack([np.vstack((row, w["sub_GN"].ravel())) for row in x])

    page = (rgb/255. - processor["image_mean"])/processor["image_std"]
    detail = np.vstack([np.hstack([encode(tile) for tile in np.hsplit(strip, page.shape[1]//16)])
                        for strip in np.vsplit(page, len(page)//16)])
    x = np.vstack((lines(detail), w["glb_GN"][0], lines(encode(overview(page, 16)))))
    x = linear(x, "img_projection.0")
    return linear(x*.5*(1+np.vectorize(math.erf)(x/math.sqrt(2))), "img_projection.2")

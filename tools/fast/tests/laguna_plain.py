"""Independent array formulas for the two rotations and the checkpoint decoder."""
import numpy as np


def rotate(x, pos, params):
    width = int(x.shape[-1] * params['partial_rotary_factor'])
    base = params['rope_theta']
    pair = np.arange(width // 2)
    rate = base ** (-2. * pair / width)
    if params['rope_type'] == 'yarn':
        length = params['original_max_position_embeddings']
        def edge(b):
            return width * np.log(length / (2 * np.pi * b)) / (2 * np.log(base))
        lo = max(0, np.floor(edge(params['beta_fast'])))
        hi = min(width - 1, np.ceil(edge(params['beta_slow'])))
        blend = np.clip((pair - lo) / max(hi - lo, .001), 0, 1)
        rate *= 1 - blend + blend / params['factor']
    else:
        # Default RoPE forms the powers and reciprocals in float32.
        rate = (1 / (base ** (2. * pair / width)).astype("f4")).astype("f8")
    phase = np.outer(pos, rate)
    wave = np.exp(1j * phase) * params.get('attention_factor', 1.)
    left, right = np.split(x[..., :width], 2, axis=-1)
    turned = (left + 1j * right) * wave
    return np.concatenate((turned.real, turned.imag, x[..., width:]), axis=-1).astype(x.dtype)


def logits(c, w, tokens):
    """Run a causal batch directly from checkpoint names. Return every row of logits."""
    d, j = c['head_dim'], c['num_key_value_heads']
    pos = np.arange(len(tokens))
    delta = pos[:, None] - pos[None]
    h = w['model.embed_tokens.weight'][tokens]

    def norm(x, name):
        return x / np.sqrt((x*x).mean(-1, keepdims=True) + c['rms_norm_eps']) * w[name + '.weight']

    for i, heads in enumerate(c['num_attention_heads_per_layer']):
        p = f'model.layers.{i}.'
        a = p + 'self_attn.'
        kind = c['layer_types'][i]
        x = norm(h, p + 'input_layernorm')

        def project(role):
            y = x @ w[a + role + '_proj.weight'].T
            y = y.reshape(len(x), -1, d).transpose(1, 0, 2)
            if role != 'v':
                y = rotate(norm(y, a + role + '_norm'), pos, c['rope_parameters'][kind])
            return y if role == 'q' else np.repeat(y, heads // j, axis=0)

        scores = project('q') @ project('k').transpose(0, 2, 1) / np.float32(d**.5)
        allowed = delta >= 0
        if kind == 'sliding_attention':
            allowed &= delta < c['sliding_window']
        scores[:, ~allowed] = -np.inf
        prob = np.exp(scores - scores.max(-1, keepdims=True))
        values = (prob / prob.sum(-1, keepdims=True)) @ project('v')
        gate = np.logaddexp(0., x @ w[a + 'g_proj.weight'].T)
        y = values.transpose(1, 0, 2) * gate[..., None]
        h = h + y.reshape(len(x), -1) @ w[a + 'o_proj.weight'].T
        x = norm(h, p + 'post_attention_layernorm')
        m = p + 'mlp.'

        def ffn(row, prefix):
            z = row @ w[prefix + 'gate_proj.weight'].T
            up = row @ w[prefix + 'up_proj.weight'].T
            return (z / (1 + np.exp(-z)) * up) @ w[prefix + 'down_proj.weight'].T

        if not i:
            h += ffn(x, m)
            continue
        scores = 1 / (1 + np.exp(-(x @ w[m + 'gate.weight'].T)))
        rank = scores + w[m + 'experts.e_score_correction_bias']
        chosen = np.argsort(-rank, axis=-1)[:, :c['num_experts_per_tok']]
        routed = np.zeros_like(x)
        for t, ids in enumerate(chosen):
            weights = scores[t, ids] / scores[t, ids].sum()
            for e, weight in zip(ids, weights):
                routed[t] += weight * ffn(x[t], m + f'experts.{e}.')
        h += ffn(x, m + 'shared_expert.') + c['moe_routed_scaling_factor'] * routed
    return norm(h, 'model.norm') @ w['lm_head.weight'].T

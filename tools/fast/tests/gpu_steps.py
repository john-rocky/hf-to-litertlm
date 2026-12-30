"""Print estimated GPU steps for the Cascade decode graph. No weights or runtime needed."""
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fast import decoder, forms
from fast.container import Source
from fast.graph import WEIGHT
from fast.hf_config import to_config
from fast.old_graph import Model

ELEMENTS = {"ADD", "SUB", "MUL", "DIV", "MINIMUM", "MAXIMUM", "EXP", "LOG", "LOGISTIC", "SQUARE", "RELU"}
SWITCHES = "experts.with_dense", "input.tokens", "steps.short"
# nvidia/Nemotron-Labs-Cascade-3-30B-A3B, from its config.json
CASCADE = dict(
    model_type="nemotron_h", architectures=["NemotronHForCausalLM"], vocab_size=131072, hidden_size=2688, intermediate_size=1856, num_hidden_layers=52, num_attention_heads=32, num_key_value_heads=2,
    head_dim=128, max_position_embeddings=1048576, rope_theta=10000, partial_rotary_factor=1, attention_bias=False, mlp_bias=False, mlp_hidden_act="relu2",
    use_bias=False, use_conv_bias=True, tie_word_embeddings=False, layer_norm_epsilon=1e-05, norm_eps=1e-05, sliding_window=None, residual_in_fp32=False,
    hybrid_override_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME", expand=2, conv_kernel=4, chunk_size=128, ssm_state_size=128, n_groups=8,
    mamba_num_heads=64, mamba_head_dim=64, mamba_hidden_act="silu", mamba_proj_bias=False, time_step_floor=0.0001, time_step_min=0.001, time_step_max=0.1,
    n_routed_experts=128, num_experts_per_tok=6, n_shared_experts=1, moe_intermediate_size=1856, moe_shared_expert_intermediate_size=3712,
    routed_scaling_factor=2.5, norm_topk_prob=True, n_group=1, topk_group=1, bos_token_id=1, eos_token_id=11, pad_token_id=0, dtype="bfloat16",
)


def cascade():
    c = to_config(CASCADE, 4096)
    return replace(c, prefill_input="tokens", mixture=replace(c.mixture, bits=4, block=32))


def graph_for(c, switches):
    form, _ = forms.choose(c, "nemotron_h", c.mixture.bits, switches=switches)
    data = decoder.write_graph(c, form, (1,))
    return Model(Source(data)).signature("decode").graph


def count(graph, blocks):
    """Charge a fused operation to its producer. Each group can take at most one binary join."""
    readers = Counter(x for op in graph.operators for x in op.inputs)
    readers.update(graph.outputs)
    steps = defaultdict(Counter)
    producer, binary = {}, set()
    block = "input"
    for op in graph.operators:
        kind = op.kind.removeprefix("custom operator ")
        if kind == "odml.rms_norm":
            gain = op.inputs[1].name.removeprefix(WEIGHT)
            if gain.endswith(".in_norm"):
                block = blocks[int(gain.split(".")[0])].replace("*", "attention")
            elif gain == "norm":
                block = "output"
        changing = [x for x in op.inputs if x in producer or x in graph.inputs]
        group = op
        if kind in ELEMENTS:
            for x in reversed(changing):
                if x in producer and readers[x] == 1 and (len(changing) == 1 or producer[x] not in binary):
                    group = producer[x]
                    if len(changing) == 2:
                        binary.add(group)
                    break
        if group is op:
            if kind == "RESHAPE" and any((x.shape or (1,))[-1] % 4 for x in (op.inputs[0], op.outputs[0])):
                kind = "RESHAPE unaligned"
            if kind == "TOPK_V2" and op.outputs[0].shape[-1] % 4:
                steps[block]["TOPK copies"] += 2
            steps[block][kind] += 1
        producer.update(dict.fromkeys(op.outputs, group))
    return dict(steps)


def report(c):
    results = [count(graph_for(c, switches), c.blocks) for switches in [(), *((s,) for s in SWITCHES), SWITCHES]]
    print("| Block and step | Today | Dense | Tokens | Short | All |")
    print("|---|---:|---:|---:|---:|---:|")

    def row(label, numbers):
        print("|", label, "|", " | ".join(map(str, numbers)), "|")

    for block in results[0]:
        columns = [result[block] for result in results]
        for kind in sorted(set().union(*columns)):
            row(f"{block} {kind}", [col[kind] for col in columns])
        row(f"**{block} total**", [col.total() for col in columns])
    row("**Total**", [sum(col.total() for col in result.values()) for result in results])


if __name__ == "__main__":
    report(cascade())

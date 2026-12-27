"""with_lengths.py CODE LENGTHS SCRIPT ARGUMENTS...: a script of the tool in the folder CODE, writing prompt graphs of other lengths.

LENGTHS are those of the new file: 1024,256,64,16,4,1, or old,64,32 for those of the old file and two more. SCRIPT is CODE/fast.py, or one that
uses the package. The tool itself takes the lengths of the old file. Its writer (decoder.write_graph) takes any, and its proof goes over every graph
that was written, so neither is touched. Three places of rewrite.py ask the new file for every graph of the old one: here they ask for the
graphs that both have. What an added graph takes is compared with the longest prompt graph of the old file, with its own length instead of
the other one."""
import os
import runpy
import sys

code, wanted = os.path.abspath(sys.argv[1]), sys.argv[2].split(",")
sys.path.insert(0, code)
from fast import rewrite
from fast.errors import Refused

write_graph, Rewrite = rewrite.write_graph, rewrite.Rewrite
same_kinds, slow_parts = Rewrite.is_fast.fget, Rewrite.slow_parts


def lengths_for(old):
    found = [n for w in wanted for n in (old if w == "old" else [int(w)])]
    return list(dict.fromkeys(found))


def of_these_lengths(config, form, old, *more):
    print(f"lengths   {old} in the old file, {lengths_for(old)} in the new one", flush=True)
    return write_graph(config, form, lengths_for(old), *more)


def same_ports(self):
    old_model, longest = self.old.model, max(self.old.lengths)
    pairs = [(name, name) for name in old_model.signature_names if name in self.new.signature_names]
    pairs += [(f"prefill_{longest}", f"prefill_{t}") for t in lengths_for(self.old.lengths) if t not in self.old.lengths]
    results = lambda signature: {name for name in signature.outputs if name != "logits"}
    for a, b in pairs:
        old, new, t = old_model.signature(a), self.new.signature(b), int(b[8:]) if a != b else None
        if results(old) != results(new):
            raise Refused(f"The graph {b} has other results than {a} of the old file.")
        if set(new.inputs) != set(old.inputs):  # the tool may take tokens instead of their vectors, and hand the used length in
            print(f"ports     {b} takes {sorted(set(new.inputs) - set(old.inputs))} in place of {sorted(set(old.inputs) - set(new.inputs))} of {a}", flush=True)
        for port, tensor in old.inputs.items():
            if port == "embeddings" and "tokens" in new.inputs:
                continue
            at = {"tokens": 1, "embeddings": 1, "input_pos": 0, "mask": 2}.get(port)  # the axis of the tokens
            shape = tuple(t if t and i == at else n for i, n in enumerate(tensor.shape))
            other = new.inputs.get(port)
            if port != "param_tensor" and not (other is not None and other.shape == shape and (port == "mask" or other.type == tensor.type)):
                raise Refused(f"The new graph {b} would take another {port} than {a} of the old file.")
    print(f"ports     compared: {', '.join(b if a == b else f'{b} with {a}' for a, b in pairs)}", flush=True)


def slow(self):
    kept, self.old.lengths = self.old.lengths, [n for n in self.old.lengths if n in lengths_for(self.old.lengths)]
    try:
        return slow_parts(self)
    finally:
        self.old.lengths = kept


rewrite.write_graph = of_these_lengths
Rewrite._same_ports, Rewrite.slow_parts = same_ports, slow
Rewrite.is_fast = property(lambda self: set(lengths_for(self.old.lengths)) == set(self.old.lengths) and same_kinds(self))
Rewrite.looks_like = lambda self, graph: False  # whether this tool wrote the old file is asked graph by graph, and the new file has other ones
sys.argv = sys.argv[3:]
runpy.run_path(sys.argv[0], run_name="__main__")

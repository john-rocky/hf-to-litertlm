"""The command `test` for a new file that was edited in place (inplace.py) and not written anew.

Such a file is the old one but for a few operators. So it is not compared matrix by matrix, as check.py does with a file that was written
anew, but with the edit that should have made it: the two files tell which one that is.

numbers   every operator, tensor and number of the new file is the old one's, but for those of the edit, and each of these has its proof
states    every cache and state behind each prompt graph, to the last bit, where ai-edge-litert has all operators of the model
answers   the released runtime gives the same words and the same scores for both files, to the last bit
gpu       with --gpu: the GPU of this machine gets right with the new file what it gets right with the old one
"""

from .check_file import Line
from .check_stopped import NotFinished, not_finished
from .errors import Refused
from .inplace import plan_of_pair
from .read_lm import read


def edited_pair(old, new, head=False, *, checked_embedder=False, original=None):
    """The lines of the test as a function (gpu, threads, no_gpu), and whether only a GPU can show what the edit does; None where the new file is not
    an edited copy, so that the other checks are the right ones."""
    try:
        plan = plan_of_pair(old, new, head=head)
    except Refused:  # there is nothing in the old file that could be edited in place
        return None
    try:
        proof = Line(True, plan.check(new, checked_embedder=checked_embedder)["what"], {})
    except Refused as why:
        if is_plain(old):  # then the new file may have been written anew
            return None
        proof = Line(False, str(why), {})
    if proof.passed and plan.header:  # the proof says where the casts are, and not whether these products may run in 16 bits
        from .check_file import File
        from .check_half import fault

        proof = fault(File(new)) or proof
    return (lambda gpu, threads, *, no_gpu=False: _lines(plan, proof, old if original is None else original, new, gpu, threads, no_gpu)), plan.needs_gpu


def is_plain(path):
    """Whether the tool understands every layer, and would write the graph anew."""
    try:
        read(path)
    except Refused:
        return False
    return True


def _lines(plan, proof, old, new, gpu, threads, no_gpu):
    from .check_opens import check_opens

    yield "numbers", proof._replace(details={"edits": plan.edits})
    yield "opens", check_opens(old, new, gpu, no_gpu)
    if plan.header or plan.section.items.get("products") == "fp16":  # a CPU has no kernels for these products
        yield "answers", Line(None, "only a GPU may run this file", {"backend": "cpu"})
        if gpu:
            from .check_answers import compare_answers
            from .inplace import slots_of

            yield "gpu", compare_answers(old, new, slots_of(plan.skim) or 1024, "gpu", threads)
        return
    try:
        result = plan.run(new, threads)
    except NotFinished as why:
        yield why.check or "answers", not_finished(str(why), why.again)
        return
    except Refused as why:
        yield "answers", Line(False, str(why), {})
        return
    for name in ("states", "answers"):
        yield name, _line(result[name])
    if gpu:
        try:
            yield "gpu", _line(plan.run_on_gpu(new, threads))
        except NotFinished as why:
            yield "gpu", not_finished(str(why), why.again)
        except Refused as why:
            yield "gpu", Line(False, str(why), {})


def _line(result):
    return Line(result["passed"], result["what"], {k: v for k, v in result.items() if k not in ("what", "passed")})

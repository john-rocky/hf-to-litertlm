"""Lays a new file out so that it may take the name of an old one that people have downloaded in part.

Every byte of OLD stays at its place. The parts of NEW that differ stand behind it, and a second table in the header names them. A download of OLD that
stopped after n bytes and goes on with OUT has the first n bytes of OLD: up to the number that gives the place of the table it reads as NEW, behind that
as OLD, whole each time. If the header of OLD declares room for the second table, one changed byte leads to it. If it does not, the end of the header
has to move as well, and a download that stopped between these two numbers, after 26 to 33 bytes, does not open. The command speaks of OLD alone, not
of files that had the name before it."""
import os
import struct
import time

import flatbuffers
from litert_lm_builder import litertlm_header_schema_py_generated as schema

from . import gate, interrupted
from .container import HEADER_AT, KIND, NUMBERS, VALUES, Container, Section, Source, Table, is_file_name, notes
from .errors import Refused, Unusable
from .new_file import check_names, report_path, save_report
from .pack import PAGE, RUN, digest_of, need_room, pair
from .publish import staging_directory

ABOUT = """Lay NEW out so that it can take the name of OLD: a download of OLD that broke off and goes on with OUT ends as a whole file, OLD or NEW.
Where the header of OLD has no room, there is one exception, and the command names it: a download that broke off after 26 to 33 bytes does not open.
The main graph and the notes about the model (LlmMetadataProto) have to be the same in both files, and OUT can be at most 5 percent larger than NEW."""
MAIN = "tf_lite_prefill_decode"
NOTE = "Kept for downloads that began with an earlier file."
ZERO = {kind: struct.unpack("<" + letter, bytes(struct.calcsize("<" + letter)))[0] for kind, letter in NUMBERS.items()}  # what a builder leaves out
SLACK = 16  # a table may end with zeros: of a number, of a string, or in front of the next multiple of eight


class CheckFailed(Exception):
    pass


def add_replace_command(parsers):
    p = parsers.add_parser("replace", help="lay out a file that takes the name of an earlier one", description=ABOUT)
    for name in ("old", "new", "out"):
        p.add_argument(name, metavar=name.upper(), help="the file to write" if name == "out" else "a local .litertlm file")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file")
    p.set_defaults(run=replace)


def refuse(why):
    raise Refused(f"{why} Give the new file another name.")


def words(front):
    return struct.unpack_from("<QI", front, 24)


def by_place(sections):
    return sorted(sections, key=lambda s: (s.begin, s.end))


class File(Container):
    def __init__(self, path):
        if not is_file_name(str(path)):
            raise Unusable(f"{path} must be a local .litertlm file")
        try:
            super().__init__(path)
            self.end, self.root = words(self.source.read(0, 36))
            at = self.end
            for section in by_place(self.sections):
                if section.begin < self.end or section.end < section.begin or (section.end > section.begin and section.begin < at):
                    raise ValueError("a part has an invalid or overlapping range")
                at = max(at, section.end)
            if not 4 <= self.root <= self.end - HEADER_AT - 4:
                raise ValueError("the table begins outside the header")
            self.front = bytes(self.source.read(0, self.end))
            self.used = min(self.end, len(self.front.rstrip(b"\0")) + SLACK)
            # The normal reader can follow a table beyond the declared header end.
            tree = Table.root(Source(self.front), HEADER_AT)
            self.top, table = tree.table(0), tree.table(1)
            self.parts = table.tables(0) if table is not None else []
            if self.top is not None:
                notes(self.top.tables(0))
            for section in self.parts:
                Section(section)
        except (ValueError, IndexError, struct.error, OverflowError) as e:
            raise Unusable(f"{path} has an unusable header: {e}") from None


def same(a, begin, b, there, size):
    return all(a.read(begin + n, min(RUN, size - n)) == b.read(there + n, min(RUN, size - n)) for n in range(0, size, RUN))


def uncovered(file):
    at = file.end
    for begin, end in [(s.begin, s.end) for s in by_place(file.sections) if s.end > s.begin] + [(file.source.size, file.source.size)]:
        for start in range(at, begin, RUN):
            count = min(RUN, begin - start)
            if file.source.read(start, count) != bytes(count):
                return True
        at = end
    return False


def main_graph(section):
    return section.kind == "TFLiteModel" and section.model_type in (MAIN, "")  # a graph that nothing names is taken for the main one


def places(old, new):
    left, table, appended = list(old.sections), [None] * len(new.sections), []
    size = max(PAGE, old.source.size)
    # Give the main graph its choice of slots before other graphs can take them.
    for i, part in sorted(enumerate(new.sections), key=lambda item: not main_graph(item[1])):
        count = part.end - part.begin
        # The kind stands in the table, not in the part: a graph that an earlier replacement put aside can be used again.
        candidates = sorted(left, key=lambda s: (s.number != part.number, s.model_type != part.model_type))
        found = next((s for s in candidates if s.end - s.begin == count and same(old.source, s.begin, new.source, part.begin, count)), None)
        if found is None:
            if main_graph(part):
                refuse("The main graph changed and would have to move behind the old file.")
            begin = -(-size // PAGE) * PAGE
            appended.append(i)
            size = begin + count
        else:
            begin = found.begin
            left.remove(found)
        table[i] = begin, begin + count
    for i, part in enumerate(new.sections):
        if main_graph(part) and any(s.kind == "TFLiteWeights" and s.model_type in (MAIN, "") and table[j][0] < table[i][1]
                                    and part.end <= s.begin for j, s in enumerate(new.sections)):
            refuse("The main graph would follow its weights in the new layout.")
    # The browser package reads a file from front to back and wants these notes in front of every graph.
    if any(a.kind == "LlmMetadataProto" and b.kind == "TFLiteModel" and a.end <= b.begin and table[i][0] > table[j][0] for i, a in enumerate(new.sections) for j, b in enumerate(new.sections)):
        refuse("The notes about the model (LlmMetadataProto) would follow a graph in the new layout, and the browser package of LiteRT-LM does not open such a file.")
    if 100 * size > 105 * new.source.size:
        refuse(f"The replacement would be {100 * size / new.source.size - 100:.2f} percent larger than NEW, which is more than 5 percent.")
    return table, by_place(left), appended, size


def items(table):
    for entry in table.tables(0) if table is not None else ():
        kind, value = VALUES[entry.number(1, "B")], entry.table(2)
        data = bytes(value.numbers(0, "u1")) if kind == "StringValue" else value.number(0, NUMBERS[kind], ZERO[kind])
        yield bytes(entry.numbers(0, "u1")), (kind, data)


def content(front):
    """What a reader finds in a header."""
    tree = Table.root(Source(front), HEADER_AT)
    top, table = tree.table(0), tree.table(1)
    parts = [(Section(raw), raw) for raw in (table.tables(0) if table is not None else ())]
    return repr((list(items(top)), [(s.number, s.begin, s.end, list(items(raw))) for s, raw in parts]))


def make_front(old, new, table, left):
    system = schema.SystemMetadataT([pair(k, v) for k, v in items(new.top)]) if new.top is not None else None
    objects = [schema.SectionObjectT([pair(k, v) for k, v in items(raw)], begin, end, s.number)
               for s, raw, (begin, end) in zip(new.sections, new.parts, table)]
    # The runtime looks up a binary by name, including the empty name.
    used = {s.items.get("name") for s in new.sections}
    number = 0
    for s in left:
        number += 1
        while (name := f"unused part {number}") in used:
            number += 1
        objects.append(schema.SectionObjectT([pair("note", NOTE), pair("name", name)], s.begin, s.end, KIND.GenericBinaryData))
    sections = schema.SectionMetadataT(objects)
    limit = min(PAGE, *(s.begin for s in old.sections)) if old.sections else PAGE
    for pad in (0, 4):
        builder = flatbuffers.Builder(PAGE)  # it does not have to grow: growing inside Pad() lays zeros at a wrong place
        builder.ForceDefaults(True)
        top = system.Pack(builder) if system is not None else None
        parts = sections.Pack(builder)
        builder.Pad(pad)
        schema.LiteRTLMMetaDataStart(builder)
        if top is not None:
            schema.LiteRTLMMetaDataAddSystemMetadata(builder, top)
        schema.LiteRTLMMetaDataAddSectionMetadata(builder, parts)
        builder.Finish(schema.LiteRTLMMetaDataEnd(builder))
        tree = builder.Output()
        root, = struct.unpack_from("<I", tree)
        # Both numbers keep their lower byte, so each of them changes in one byte only.
        place = lambda first: first + (old.root - root + HEADER_AT - first) % 256
        start = place(old.end)
        if start % 8 == 0:
            break
    else:
        refuse("The new table cannot be aligned with the old header.")
    end = start + len(tree) + (old.end - start - len(tree)) % 256
    if place(old.used) + len(tree) <= old.end:
        start, end = place(old.used), old.end
    if end > limit:
        refuse("There is no room for another table before the first part.")
    front = bytearray(old.source.read(0, min(PAGE, old.source.size))).ljust(PAGE, b"\0")
    front[start:start + len(tree)] = tree
    struct.pack_into("<QI", front, 24, end, start + root - HEADER_AT)
    return front, start


def copy(file, source, begin, end):
    for at in range(begin, end, RUN):
        file.write(source.read(at, min(RUN, end - at)))


def write_layout(file, front, old, new, table, appended, size):
    file.write(front)
    copy(file, old.source, PAGE, old.source.size)
    for i in appended:
        file.seek(table[i][0])
        part = new.sections[i]
        copy(file, new.source, part.begin, part.end)
    file.truncate(size)


def check_written(path, old, new, table, left, size, start):
    if start % 8:
        raise CheckFailed("The new table does not begin at a multiple of 8, so the runtime calls the header corrupt.")
    try:
        out = File(path)
    except Unusable as e:
        raise CheckFailed(str(e)) from None
    if out.source.size != size or not same(out.source, PAGE, old.source, PAGE, max(0, old.source.size - PAGE)):
        raise CheckFailed("The bytes that should stay in place from OLD have changed.")
    if uncovered(out):
        raise CheckFailed("OUT has nonzero bytes outside its parts.")
    if repr(list(items(out.top))) != repr(list(items(new.top))) or len(out.sections) != len(table) + len(left):
        raise CheckFailed("OUT has different system notes or a different number of parts.")
    for i, (part, got, want_raw, got_raw) in enumerate(zip(new.sections, out.sections, new.parts, out.parts)):
        if ((got.begin, got.end) != table[i] or got.number != part.number or repr(list(items(got_raw))) != repr(list(items(want_raw)))
                or not same(out.source, got.begin, new.source, part.begin, part.end - part.begin)):
            raise CheckFailed(f"Part {i + 1} of NEW did not come through whole.")
    used = {s.items.get("name") for s in new.sections}
    for part, got in zip(left, out.sections[len(table):]):
        name = got.items.get("name")
        if not isinstance(name, str) or not name or name in used:
            raise CheckFailed("An unused part of OLD has a missing or repeated name.")
        used.add(name)
        if (got.number, got.items, got.begin, got.end) != (KIND.GenericBinaryData, {"note": NOTE, "name": name}, part.begin, part.end):
            raise CheckFailed("An unused part of OLD has the wrong name or range.")
        if part.begin < PAGE and not same(out.source, part.begin, old.source, part.begin, part.end - part.begin):  # behind the first page all bytes were compared
            raise CheckFailed("An unused part of OLD has changed.")
    changed = [i for i, (a, b) in enumerate(zip(old.front, out.front)) if a != b and i < old.used]
    if changed != ([33] if out.end == old.end else [25, 33]) or out.end < old.end:
        raise CheckFailed("The numbers in the header did not change as planned.")
    try:
        alone = content(old.front[: old.used] + b"\xff" * (old.end - old.used))
    except (Unusable, ValueError, IndexError, struct.error, OverflowError):
        alone = None
    if alone != content(old.front):
        raise CheckFailed("The table of OLD reaches into the room for the new one.")
    return stops(old, out)


def stops(old, out):
    before, after = (old.end, old.root), (out.end, out.root)
    prefix = bytes(old.source.read(0, min(64, old.source.size))).ljust(64, b"\0")
    cuts = {"new": [], "old": [], "neither": []}  # after how many bytes a download reads as which file
    for n in range(65):
        joined = prefix[:n] + out.front[n:]
        end, root = words(joined)
        if (end, root) == before and joined[: old.used] == old.front[: old.used]:
            cuts["old"].append(n)
        elif (end, root) == after and joined[:end] == out.front:
            cuts["new"].append(n)
        elif (end, root) == (old.end, out.root) and HEADER_AT + root >= end:
            cuts["neither"].append(n)
        else:
            raise CheckFailed(f"A download resumed at byte {n} has an unexpected header.")
    if cuts["new"] != list(range(len(cuts["new"]))) or cuts["old"] != list(range(cuts["old"][0], 65)):
        raise CheckFailed("Which file a resumed download reads as changes more than once.")
    return {"new_up_to": cuts["new"][-1], "old_from": cuts["old"][0]}


def write_replacement(a, report):
    old, new = File(a.old), File(a.new)
    for file in old, new:
        for section in file.sections:
            if main_graph(section):
                gate.validate(file, section)
    if old.version[0] != new.version[0]:
        refuse("The first version number differs.")
    if old.end > PAGE:
        refuse("There is no room for another table in the first page.")
    if uncovered(old):
        refuse("OLD has nonzero bytes outside its parts.")
    table, left, appended, size = places(old, new)
    front, start = make_front(old, new, table, left)
    checked = new.check_hashes()
    if checked != len(new.sections):
        print(f"Checked SHA-256 sums for {checked} of {len(new.sections)} sections of NEW.")
    need_room(a.out, size)
    try:
        with staging_directory(a.out) as (folder, install):
            path = os.path.join(folder, "out.litertlm")
            with open(path, "wb") as file:
                write_layout(file, front, old, new, table, appended, size)
                file.flush()
                os.fsync(file.fileno())
            cuts = check_written(path, old, new, table, left, size, start)
            digest = digest_of(path)
            install(path)
    except OSError as e:
        raise Unusable(f"{a.out} can not be written: {e.strerror}") from None
    return describe(a, report, old, new, table, appended, size, cuts, digest)


def describe(a, report, old, new, table, appended, size, cuts, digest):
    reused = len(table) - len(appended)
    growth = 100 * (size - new.source.size) / new.source.size
    behind = [{"part": i + 1, "kind": new.sections[i].kind, "model_type": new.sections[i].model_type, "begin": table[i][0]} for i in appended]
    page = f"Delete any download that began before the change and use the new file with SHA-256 {digest}."
    report.update(changed=True, old={"path": a.old, "bytes": old.source.size, "version": old.version}, new={"path": a.new, "bytes": new.source.size, "version": new.version},
                  output={"path": a.out, "bytes": size, "sha256": digest, "version": old.version}, reused=reused, appended=behind, larger_percent=growth, resume=cuts, page=page)
    if old.version != new.version:
        print(f"OUT keeps OLD's version {'.'.join(map(str, old.version))}.")
    print(f"Used {reused} of NEW's parts where they stood in OLD.")
    for part in behind:
        label = f" ({part['model_type']})" if part["model_type"] else ""
        print(f"Part {part['part']}, {part['kind']}{label}, is behind OLD at byte {part['begin']:,}.")
    if not behind:
        print("No parts stand behind OLD.")
    change = f"{abs(growth):.2f} percent {'larger' if growth > 0 else 'smaller'} than NEW" if growth else "the same size as NEW"
    print(f"OLD has {old.source.size:,} bytes, NEW has {new.source.size:,} bytes, and OUT has {size:,} bytes. OUT is {change}.")
    first, last = cuts["new_up_to"] + 1, cuts["old_from"] - 1
    print(f"A download of OLD that stopped after at most {first - 1} bytes and goes on with OUT reads as NEW, one that stopped after {last + 1} bytes or more as OLD.")
    if first <= last:
        print(f"One that stopped after {first} to {last} bytes does not open: the header of OLD declares too little room for a second table. If that matters, give the new file another name.")
    print(f"SHA-256 of OUT is {digest}.", page, sep="\n")
    return 0


def replace(a):
    check_names(a.out, a.json)
    report, start = {"command": "replace", "changed": False, "exit": 4}, time.monotonic()
    log = report_path(a.json, a.out) if a.json else None
    try:
        report["exit"] = write_replacement(a, report)
    except CheckFailed as e:
        report.update(exit=1, why_not=str(e))
        print(f"FAILED    {e}")
    except (Refused, Unusable) as e:
        report.update(exit=3 if isinstance(e, Refused) else 2, why_not=str(e))
        raise
    except BaseException as e:
        if interrupted.asked(e):
            report.update(exit=interrupted.exit_code(), why_not="The tool was stopped from outside.")
        raise
    finally:
        if report["exit"] in (0, 1):
            from .coverage import finish
            finish(report, a, report["exit"] == 0)
        if log is not None:
            report["seconds"] = round(time.monotonic() - start, 1)
            save_report(log, report)
    return report["exit"]

"""Read text chat examples from model cards without running their code."""

import ast
from collections import defaultdict, deque
from contextlib import suppress
from dataclasses import dataclass, field
import re
import textwrap

import yaml


MAX_CONTENT = 2_000
MAX_EXAMPLES = 20
CHAT_NAMES = ("messages", "conversation", "conversations", "chat", "chat_history", "history")
TOOLS = {"tools", "tool_choice", "tool_calls", "tool_call_id", "functions", "function_call"}
MEDIA = {"src", "image", "image_url", "audio", "video", "attachments", "images", "files", "documents"}
MODEL_ID = r"[\w.-]+/[\w.-]+"
TRAINING = re.compile(r"\b(training|fine[- ]?tuning|pre[- ]?training|datasets?)\b", re.I)
OTHER_MODEL = re.compile(r"\b(?:other|another|different|base|reference|teacher) model\b", re.I)
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
BULLET = re.compile(r"^( {0,3})(?:[-+*]|\d+[.)])\s+(.+)$")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
PLACEHOLDER = re.compile(
    r"(?:\.{3,}|…+|(?:(?:enter|insert|put|type|replace with) )?"
    r"(?:(?:your|my|example|sample) (?:prompt|question|query|input|text)(?: here)?|"
    r"(?:prompt|question|query|input|text) here)[.!]?|"
    r"<(?:(?:your|insert|enter) [^<>\n]+|prompt|question|query|input|text|screenshot|\.\.\.)>|"
    r"\{\{[^{}\n]+\}\}|\[(?:insert |your )?(?:prompt|question|query|input|text)(?: here)?\]|"
    r"\{(?:prompt|question|query|input|text)\})", re.I
)
INPUT_CONTEXT = re.compile(r"\b(inputs?|prompts?|queries|names?|sentences?|patterns?|examples?)\b", re.I)
NON_INPUT = re.compile(r"\b(outputs?|responses?|results?|fields?|parameters?|configuration|benchmarks?)\b", re.I)
NON_INPUT_VALUE = re.compile(
    r"(?:role|content|user|assistant|system|input|prompt|query|name|text|output|response|example|pattern|"
    r"string|str|int|bool|null|none|true|false|auto|cpu|cuda|mps|tools|messages|device|torch|python|json|yaml|"
    r"model|tokenizer|checkpoint|readme|license|[\w.-]+(?:[/\\][\w.-]+)+|[\w-]+\.[a-z0-9]{1,8}|"
    r"\w+_\w+|[-+]?\d+(?:\.\d+)?|--?\w+|\w+\s*=.+|[\w.]+\([^)]*\)\s*;?|[\[{].*[\]}]|"
    r"(?:pip|python3?|uv|git|curl|wget|npm|def|class|import|from|return)\s+.+|[\w-]+://.+)", re.I
)


class Refusal(ValueError):
    pass


class WidgetLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [key.value for key, _ in node.value if key.tag == "tag:yaml.org,2002:str"]
        if len(set(keys)) != len(node.value):
            raise ValueError("invalid or duplicate YAML key")
        return super().construct_mapping(node, deep)


def location(kind, first, last=None):
    return f"{kind}, lines {first}-{last}" if last and last != first else f"{kind}, line {first}"


def placeholder(text):
    return any(PLACEHOLDER.fullmatch(part.strip()) for part in (text, re.split(r"[:\n]", text)[-1]))


def messages(value):
    if not isinstance(value, list) or not value:
        raise Refusal("invalid message list")
    for row in value:
        if not isinstance(row, dict):
            raise Refusal("invalid message list")
        role, content = row.get("role"), row.get("content")
        if row.keys() & TOOLS or role in ("tool", "function"):
            raise Refusal("tools")
        if row.keys() & MEDIA or isinstance(content, (list, dict)):
            raise Refusal("multimodal content")
        if row.keys() != {"role", "content"} or role not in ("system", "developer", "user", "assistant"):
            raise Refusal("invalid message list")
        if not isinstance(content, str):
            raise Refusal("non-text content")
        if role == "user" and (not content.strip() or placeholder(content)):
            raise Refusal("placeholder input")
    if value[-1]["role"] == "assistant":
        raise Refusal("assistant-last list")
    if value[-1]["role"] != "user":
        raise Refusal("last message is not a user message")
    if sum(len(row["content"]) for row in value) > MAX_CONTENT:
        raise Refusal("content exceeds 2,000 characters")
    return value


def widgets(front, refuse):
    match = re.search(r"^widget\s*:.*(?:\n(?:[ \t#-].*|$))*", front, re.M)
    if not match:
        return
    fragment, start = match[0], front.count("\n", 0, match.start()) + 2
    loader = WidgetLoader(fragment)
    try:
        if (len(re.findall(r"^widget\s*:", front, re.M)) != 1
                or any(isinstance(token, yaml.tokens.AliasToken) for token in yaml.scan(fragment))):
            raise ValueError("duplicate widget or YAML aliases")
        root = loader.get_single_node()
        if not isinstance(root, yaml.MappingNode) or len(root.value) != 1:
            raise ValueError("invalid YAML widget")
        sequence = root.value[0][1]
        if not isinstance(sequence, yaml.SequenceNode) or sequence.tag != "tag:yaml.org,2002:seq":
            raise ValueError("widget must contain a list")
    except (ValueError, IndexError, yaml.YAMLError, RecursionError):
        refuse(location("widget", start), "invalid YAML widget")
        return
    for node in sequence.value:
        first = node.start_mark.line
        last = max(first, node.end_mark.line - (node.end_mark.column == 0))
        source = location("widget", start + first, start + last)
        try:
            entry = loader.construct_object(node, deep=True)
            if not isinstance(entry, dict):
                raise Refusal("invalid YAML widget")
            if entry.keys() & TOOLS:
                raise Refusal("tools")
            if entry.keys() & MEDIA:
                raise Refusal("multimodal content")
            if ("text" in entry) == ("messages" in entry):
                raise Refusal("invalid YAML widget")
            thinking = entry.get("enable_thinking")
            if thinking is not None and type(thinking) is not bool:
                raise Refusal("nonliteral enable_thinking")
            rows = entry.get("messages", [{"role": "user", "content": entry.get("text")}])
            yield messages(rows), thinking, source
        except Refusal as exc:
            refuse(source, str(exc))
        except (ValueError, yaml.YAMLError, RecursionError):
            refuse(source, "invalid YAML widget")


def name(node):
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def fields(node):
    if isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                         for k in node.keys):
        result = {k.value: v for k, v in zip(node.keys, node.values)}
        if len(result) == len(node.keys):
            return result
    return {}


@dataclass
class Scope:
    parent: object = None
    class_body: bool = False
    bindings: dict = field(default_factory=lambda: defaultdict(list))
    calls: list = field(default_factory=list)
    writes: set = field(default_factory=set)
    reads: list = field(default_factory=list)

    def binding(self, node, *, check_writes=True):
        if node.id not in self.bindings and self.parent:
            if check_writes and self.parent.rebound(node.id):
                raise Refusal("unresolved or reassigned name")
            return self.parent.binding(node, check_writes=check_writes)
        bindings = self.bindings.get(node.id, [])
        before = [value for value, end in bindings if end <= (node.lineno, node.col_offset)]
        if len(before) == 1 and before[0] is not None and (not check_writes or node.id not in self.writes):
            return before[0], self
        raise Refusal("unresolved or reassigned name")

    def rebound(self, var):
        if var in self.bindings:
            return len(self.bindings[var]) != 1
        return self.parent is not None and self.parent.rebound(var)

    def unbound(self, var):
        return var not in self.bindings and (self.parent is None or self.parent.unbound(var))


class Scan(ast.NodeVisitor):
    """Collect local literals and their call sites without evaluating control flow."""

    def __init__(self, tree):
        self.scope = Scope()
        self.scopes = [self.scope]
        self.conditional = False
        self.assigned = set()
        self.visit(tree)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.scope.reads.append(node)
        elif node not in self.assigned:
            self.shadow(node.id, node)

    def shadow(self, var, node):
        self.scope.bindings[var].append((None, (node.end_lineno, node.end_col_offset)))

    def visit_Assign(self, node):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                end = node.end_lineno, node.end_col_offset
                self.assigned.add(target)
                if self.conditional:
                    self.scope.bindings[target.id].append((None, end))
                self.scope.bindings[target.id].append((node.value, end))
            else:
                self.write(target)
        self.generic_visit(node)

    visit_AnnAssign = visit_Assign

    def visit_AugAssign(self, node):
        self.write(node.target)
        if isinstance(node.target, ast.Name):
            self.scope.reads.append(node.target)
            self.visit(node.value)
        else:
            self.generic_visit(node)

    def write(self, target):
        while isinstance(target, (ast.Subscript, ast.Attribute)):
            target = target.value
        if isinstance(target, ast.Name):
            self.scope.writes.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for part in target.elts:
                self.write(part)

    def visit_Delete(self, node):
        for target in node.targets:
            self.write(target)

    def visit_Call(self, node):
        self.scope.calls.append(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr in {
            "append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse", "update", "setdefault",
            "popitem", "__setitem__", "__delitem__",
        }:
            self.write(node.func.value)
        self.generic_visit(node)

    def nested(self, body, args=(), *, class_body=False):
        previous, conditional = self.scope, self.conditional
        parent = previous.parent if previous.class_body else previous
        self.scope, self.conditional = Scope(parent, class_body), False
        self.scopes.append(self.scope)
        for arg in args:
            self.scope.bindings[arg.arg].append((None, (0, 0)))
        for statement in body:
            self.visit(statement)
        self.scope, self.conditional = previous, conditional

    def visit_FunctionDef(self, node):
        self.shadow(node.name, node)
        a = node.args
        for value in a.defaults + [v for v in a.kw_defaults if v is not None]:
            self.visit(value)
        self.nested(node.body, a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x])

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        for alias in node.names:
            self.shadow(alias.asname or alias.name.split(".")[0], node)

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node):
        if node.name:
            self.scope.bindings[node.name].append((None, (node.lineno, node.col_offset)))
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.shadow(node.name, node)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node):
        if node.rest:
            self.shadow(node.rest, node)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.shadow(node.name, node)
        self.nested(node.body, class_body=True)

    def visit_Lambda(self, node):
        self.scope.reads.extend(n for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_Lambda

    def generic_visit(self, node):
        prior = self.conditional
        self.conditional |= isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar,
                                              ast.With, ast.AsyncWith, ast.Match, ast.IfExp))
        super().generic_visit(node)
        self.conditional = prior


def resolve(node, scope, seen=None, *, check_writes=True):
    while isinstance(node, ast.Name):
        node, scope = scope.binding(node, check_writes=check_writes)
        if seen is not None:
            seen.add(id(node))
    return node, scope


def string(node, scope, leaves=None, replacement=None):
    if isinstance(node, ast.Name):
        bound, owner = scope.binding(node)
        if isinstance(bound, ast.Constant) and isinstance(bound.value, str):
            if leaves is not None:
                leaves[id(bound)] = bound.value
            if replacement and id(bound) == replacement[0]:
                return replacement[1]
        return string(bound, owner, leaves, replacement)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        text = string(node.left, scope, leaves, replacement) + string(node.right, scope, leaves, replacement)
    elif isinstance(node, (ast.List, ast.Dict, ast.Tuple)):
        raise Refusal("multimodal content")
    elif isinstance(node, ast.Constant):
        raise Refusal("placeholder input" if node.value is Ellipsis else "non-text content")
    else:
        raise Refusal("dynamic expression")
    if len(text) > MAX_CONTENT:
        raise Refusal("content exceeds 2,000 characters")
    return text


def foreign_model(front, title, targets, repo):
    declared = re.search(r"^(?:model_id|model_name):[ \t]*['\"]?([\w./-]+)", front, re.M)
    base = re.search(r"^base_model:[ \t]*(?:\n[ \t]*-[ \t]+|\[[ \t]*)?['\"]?(" + MODEL_ID + ")", front, re.M)
    title = re.sub(r"^(?:model card (?:for|of)|model:?)\s+", "", title, flags=re.I)
    title = re.split(r":|\s+\(", title, maxsplit=1)[0].strip().lower()
    generic = {"intro", "introduction", "overview", "model", "usage", "readme", "quick start", "model card"}
    known = repo or (declared[1] if declared else title if title not in generic and
                     re.fullmatch(r"[\w./-]+(?: [\w-]+){0,3}", title) else "")
    expected = known.rsplit("/", 1)[-1].lower()
    for target in targets:
        if base and target.lower() == base[1].lower() != known.lower():
            return True
        if repo and "/" in target:
            if repo.lower() != target.lower():
                return True
        elif known:
            slug = target.rsplit("/", 1)[-1].lower()
            if not (declared or base or repo) and not expected.endswith("-base"):
                slug = slug.removesuffix("-base")
            if re.sub(r"\W|_", "", slug) != re.sub(r"\W|_", "", expected):
                return True
        elif base:
            family = re.split(r"-\d+(?:\.\d+)?[bm]", base[1].lower(), maxsplit=1)[0] + "-"
            if target.lower().startswith(family) and not target.lower().startswith(base[1].lower()):
                return True
    return False


def call_kind(call, scope):
    method = name(call.func)
    if method == "apply_chat_template":
        return method
    if method in {"chat_completion", "create_chat_completion"}:
        return "chat"
    if isinstance(call.func, ast.Attribute):
        receiver = call.func.value
        if method == "chat" or (method == "create" and isinstance(receiver, ast.Attribute)
                                and receiver.attr == "completions" and name(receiver.value) == "chat"):
            return "chat"
    with suppress(Refusal):
        factory, _ = resolve(call.func, scope)
        if isinstance(factory, ast.Call) and name(factory.func) == "pipeline":
            return "pipeline"


def chat_literal(node):
    rows = node.elts if isinstance(node, (ast.List, ast.Tuple)) else ()
    return any(fields(row).keys() & {"role", "content"} for row in rows)


def changed_list(sequence, scope, owner, site, arg, scopes, safe_reads):
    bound = [var for var, bindings in owner.bindings.items() for value, _ in bindings if value is sequence]
    if not bound:
        return False
    if len(bound) > 1:
        return True
    cutoff = (site.end_lineno, site.end_col_offset) if site is not sequence else None
    if cutoff is not None and arg.lineno >= site.lineno:
        safe_reads = safe_reads | {arg}
    for reader in scopes:
        # A function can read a captured list after later statements in its enclosing scope.
        limit = None if reader is owner and scope is not owner else cutoff
        for read in reader.reads:
            if read in safe_reads or (limit is not None and (read.lineno, read.col_offset) >= limit):
                continue
            with suppress(Refusal):
                if resolve(read, reader, check_writes=False)[0] is sequence:
                    return True
            if read.id in bound and reader is not owner:
                outer = reader
                while outer is not None and read.id not in outer.bindings:
                    outer = outer.parent
                if outer is owner:
                    return True
    return False


def python_examples(code, first, headings, lead, front, title, repo, section_models, refuse):
    try:
        scopes = Scan(ast.parse(textwrap.dedent(code))).scopes
    except (SyntaxError, ValueError, RecursionError) as exc:
        if re.search(r"\b(messages|apply_chat_template|conversation|pipeline|chat)\b", code):
            refuse(location("Python", first + (getattr(exc, "lineno", None) or 1) - 1), "invalid Python syntax")
        return
    sites, targets, used, safe_reads = [], set(), set(), set()
    context = " ".join([*headings, lead])
    training = bool(TRAINING.search(context))
    for scope in scopes:
        for call in scope.calls:
            method = name(call.func)
            if isinstance(call.func, ast.Name) and method in {"len", "bool"} and scope.unbound(method):
                safe_reads.update(call.args)
            training |= method in {"SFTTrainer", "DPOTrainer", "GRPOTrainer", "TrainingArguments", "train"}
            opts = {kw.arg: kw.value for kw in call.keywords if kw.arg}
            kind = call_kind(call, scope)
            if method in {"from_pretrained", "pipeline"} or kind == "chat":
                target = (call.args[0] if method == "from_pretrained" and call.args
                          else opts.get("model") or opts.get("pretrained_model_name_or_path") or opts.get("model_id"))
                with suppress(Refusal):
                    if re.fullmatch(MODEL_ID + r"|[\w.-]*\d[\w.-]*", model := string(target, scope)):
                        targets.add(model)
            if not kind:
                continue
            opaque = False
            for kw in (kw for kw in call.keywords if kw.arg is None):
                try:
                    unpacked = fields(resolve(kw.value, scope)[0])
                except Refusal:
                    unpacked = {}
                opaque |= not unpacked or bool(opts.keys() & unpacked.keys())
                opts.update(unpacked)
            arg = next((opts[key] for key in (*CHAT_NAMES, "inputs", "input", "prompt") if key in opts), None)
            if arg is None and call.args:
                arg = call.args[0]
                if kind == "chat":
                    for candidate in call.args:
                        with suppress(Refusal):
                            if name(candidate) in CHAT_NAMES or chat_literal(resolve(candidate, scope)[0]):
                                arg = candidate
                                break
            if arg is None and not opaque:
                continue
            try:
                sequence, owner = resolve(arg, scope, used, check_writes=False)
            except Refusal:
                sequence, owner = None, scope
                if isinstance(arg, ast.Name):
                    used.update(id(value) for value, _ in scope.bindings.get(arg.id, []))
            if kind == "pipeline" and not (chat_literal(sequence) or name(arg) in CHAT_NAMES):
                continue
            if kind == "apply_chat_template" and not opaque:
                safe_reads.add(arg)
            sites.append((call, arg, sequence, scope, owner, kind, opts, opaque))
    for scope in scopes:
        for var, bindings in scope.bindings.items():
            for node, _ in bindings:
                if id(node) not in used and isinstance(node, (ast.List, ast.Tuple)) and (
                    chat_literal(node) or var in CHAT_NAMES
                ) and len(bindings) == 1:
                    sites.append((node, node, node, scope, scope, "assignment", {}, False))
    if targets:
        section_models[headings] = targets
    else:
        targets = section_models.get(headings, set())
    foreign = OTHER_MODEL.search(context) or foreign_model(front, title, targets, repo)
    for site, arg, sequence, use_scope, scope, kind, opts, opaque in sorted(
        sites, key=lambda r: (r[0].lineno, r[0].col_offset)
    ):
        start = min(site.lineno, sequence.lineno) if sequence is not None else site.lineno
        source = location(f"Python {kind}", first + start - 1, first + site.end_lineno - 1)
        try:
            if training:
                raise Refusal("training or dataset example")
            if foreign:
                raise Refusal("different model")
            if kind == "assignment" and NON_INPUT.search(context):
                raise Refusal("output or response example")
            if any(not isinstance(opts[key], ast.Constant) or opts[key].value is not None for key in opts.keys() & TOOLS):
                raise Refusal("tools")
            if opts.keys() & MEDIA:
                raise Refusal("multimodal content")
            if opaque:
                raise Refusal("unresolved call options")
            if sequence is None and isinstance(arg, ast.Name):
                raise Refusal("unresolved or reassigned name")
            if not isinstance(sequence, (ast.List, ast.Tuple)):
                raise Refusal("dynamic expression")
            if isinstance(arg, ast.Name) and use_scope is not scope and scope.rebound(arg.id):
                raise Refusal("unresolved or reassigned name")
            if changed_list(sequence, use_scope, scope, site, arg, scopes, safe_reads):
                raise Refusal("changed after assignment")
            items = [fields(row) for row in sequence.elts]
            rows, slot = [], None
            for data in items:
                if data.keys() & TOOLS or getattr(data.get("role"), "value", None) in ("tool", "function"):
                    raise Refusal("tools")
                if data.keys() & MEDIA:
                    raise Refusal("multimodal content")
                if data.keys() != {"role", "content"} or not isinstance(data["role"], ast.Constant):
                    raise Refusal("invalid message list")
            for data in items:
                resolved = None
                with suppress(Refusal):
                    resolved = resolve(data["content"], scope, check_writes=False)[0]
                if isinstance(resolved, (ast.List, ast.Dict, ast.Tuple)):
                    raise Refusal("multimodal content")
            for index, data in enumerate(items):
                role, content, leaves = data["role"].value, data["content"], {}
                rendered = string(content, scope, leaves)
                if role == "user" and any(placeholder(text) for text in leaves.values()):
                    raise Refusal("placeholder input")
                if index == len(items) - 1 and role == "user" and len(leaves) == 1:
                    binding, value = next(iter(leaves.items()))
                    if value and string(content, scope, replacement=(binding, "")).strip():
                        slot = (scope, content, binding, value)
                rows.append({"role": role, "content": rendered})
            thinking, _ = resolve(opts.get("enable_thinking"), use_scope)
            if thinking is not None and not (isinstance(thinking, ast.Constant) and type(thinking.value) is bool):
                raise Refusal("nonliteral enable_thinking")
            yield messages(rows), getattr(thinking, "value", None), source, slot
        except Refusal as exc:
            refuse(source, str(exc))
        except RecursionError:
            refuse(source, "expression nesting too deep")


def markdown(lines, start):
    headings, prose, blocks = [], [], []
    fence, lead, comment = None, "", False
    for index in range(start, len(lines)):
        line = lines[index]
        if fence:
            marker, language, first, before = fence
            if (closing := FENCE.match(line)) and closing[1].startswith(marker) and not closing[2].strip():
                if language in {"python", "python3", "py"}:
                    blocks.append(("\n".join(lines[first:index]), first + 1, tuple(h for _, h in headings), before))
                fence = None
            continue
        if comment:
            _, close, line = line.partition("-->")
            if not close:
                continue
            comment = False
        before, opening, after = line.partition("<!--")
        if opening:
            _, close, trailing = after.partition("-->")
            line, comment = before + trailing, not close
        if match := FENCE.match(line):
            if match[1][0] == "`" and "`" in match[2]:
                continue
            info = match[2].strip().lower().split()
            fence = (match[1], info[0] if info else "", index + 1, lead)
            lead = ""
        elif ((match := HEADING.match(line)) or (index + 1 < len(lines) and line.strip() and not BULLET.match(line)
              and not line.lstrip().startswith(("<", "|", ">"))
              and re.fullmatch(r" {0,3}(?:=+|-+)[ \t]*", lines[index + 1]))):
            level = len(match[1]) if match else 1 if "=" in lines[index + 1] else 2
            title = match[2] if match else line.strip()
            headings = [(n, h) for n, h in headings if n < level] + [(level, title)]
            line = "#" * level + " " + title
            lead = ""
        elif line.strip():
            lead = line
        prose.append((index + 1, line, tuple(h for _, h in headings)))
    return prose, blocks


def variations(prose):
    """Documented literal input lists, grouped in card order."""
    index, lead = 0, ""
    while index < len(prose):
        first, text, headings = prose[index]
        index += 1
        if not (bullet := BULLET.match(text)):
            if text.strip():
                lead = "" if FENCE.match(text) or HEADING.match(text) else text
            continue
        group = [(first, bullet[2])]
        while index < len(prose) and (item := BULLET.match(prose[index][1])) and item[1] == bullet[1]:
            group.append((prose[index][0], item[2]))
            index += 1
        context = " ".join(headings)
        context += " " + lead
        lead = ""
        if (len(group) < 3 or not INPUT_CONTEXT.search(context)
                or any(p.search(context) for p in (TRAINING, NON_INPUT, OTHER_MODEL))):
            continue
        values = [span[2] for _, body in group for span in CODE_SPAN.finditer(body)
                  if not body[span.end():].startswith((": ", "=", " (parameter")) and not placeholder(span[2])
                  and not NON_INPUT_VALUE.fullmatch(span[2]) and not re.fullmatch(r"[a-z]+[A-Z]\w+", span[2])]
        if values:
            title = headings[-1] if headings else context.strip()
            yield location(f"variation bullet list ({title})", first, group[-1][0]), iter(values)


def examples(card_text: str, *, repo=None) -> dict:
    """Return literal text chats with 1-based provenance and candidate refusals."""
    lines = card_text.removeprefix("\ufeff").splitlines()
    end = next((i for i, line in enumerate(lines[1:], 1) if line.strip() in {"---", "..."}), 0) if (
        lines and lines[0].strip() == "---") else 0
    front = "\n".join(lines[1:end])
    found, seen, refused = [], set(), []

    def refuse(source, reason):
        row = {"from": source, "reason": reason}
        if row not in refused:
            refused.append(row)

    def add(rows, thinking, source, value):
        key = tuple((row["role"], row["content"]) for row in rows), thinking
        if key not in seen and len(found) < MAX_EXAMPLES:
            seen.add(key)
            found.append({"messages": rows, "enable_thinking": thinking, "from": source, "input": value})

    for rows, thinking, source in widgets(front, refuse):
        add(rows, thinking, source, None)
    prose, blocks = markdown(lines, end + 1 if end else 0)
    title = next((m[2] for _, line, _ in prose if (m := HEADING.match(line)) and m[1] == "#"), "")
    templates, section_models = [], {}
    for code, first, headings, lead in blocks:
        for rows, thinking, source, slot in python_examples(
            code, first, headings, lead, front, title, repo, section_models, refuse
        ):
            add(rows, thinking, source, slot[-1] if slot else None)
            if slot:
                templates.append((rows, thinking, source, slot))
    if len({slot[2] for _, _, _, slot in templates}) == 1:
        rows, thinking, source, (scope, node, binding, original) = templates[0]
        groups = deque(variations(prose))
        while groups and len(found) < MAX_EXAMPLES:
            origin, values = groups.popleft()
            for value in values:
                if value == original:
                    continue
                provenance = f"{origin}; template at {source}"
                try:
                    content = string(node, scope, replacement=(binding, value))
                    before = len(found)
                    add(messages(rows[:-1] + [{"role": "user", "content": content}]), thinking, provenance, value)
                    if len(found) > before:
                        groups.append((origin, values))
                        break
                except Refusal as exc:
                    refuse(provenance, str(exc))
    return {"examples": found, "refused": refused}

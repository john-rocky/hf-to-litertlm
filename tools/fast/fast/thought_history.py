"""Probe the author's retention switches before choosing a thought repair."""
import re
from itertools import product

from .template_render import TemplateError, render


def states(names):
    for values in product((None, True, False), repeat=len(names)):
        yield {name: v for name, v in zip(names, values) if v is not None}


def setting(names, context):
    return " and ".join(f"{key} is {str(context[key]).lower() if key in context else 'undefined'}" for key in names)


def retention(chat, names, modes):
    """Allow a rewrite only where the original prefixes failed."""
    switches = sorted(n for n in names if "think" in n and re.search("keep|preserve|clear|truncate", n))
    if not switches or not chat.thought:
        return [], "true", [{}]
    allowed, active = [], [{}]
    # An inert preserve_thinking flag still permits an explicit opt-out.
    opt_out = switches == ["preserve_thinking"] and not changes_history(chat, modes)
    for context in states(switches):
        for mode in modes:
            given = mode | context
            if chat.stops_where([given]) and not (opt_out and given.get("preserve_thinking") is False):
                if context not in active:
                    active.append(context)
                allowed.append("(" + setting(["enable_thinking", *switches], given) + ")")
    return switches, " or ".join(allowed) or "false", active


def loses_thought(chat, modes, parts, thought):
    """Look for the supplied reasoning in completed and continued histories."""
    if not chat.thought:
        return False
    for extra, mode in product(states(chat.retention), modes):
        for _, messages, answer, follow, given, _ in chat.histories(mode | extra):
            for ask, talk in ((False, [*messages, answer]), (True, [*messages, answer, follow])):
                # A final training example can include reasoning that the author drops from history.
                if chat.text_content and not ask:
                    continue
                try:
                    wanted = chat.prompt(talk, add_generation_prompt=ask, **given)
                    written = render(chat.template, parts(talk), add_generation_prompt=ask, **given)
                    if written.casefold().count(thought.casefold()) < wanted.casefold().count(thought.casefold()):
                        return True
                except TemplateError:
                    continue
    return False


def changes_history(chat, modes):
    for mode in modes:
        for _, messages, answer, follow, given, _ in chat.cases_read_again(mode):
            for ask, talk in ((False, [*messages, answer]), (True, [*messages, answer, follow])):
                try:
                    if len({chat.prompt(talk, add_generation_prompt=ask, **given, **flag)
                            for flag in states(["preserve_thinking"])}) > 1:
                        return True
                except TemplateError:
                    continue
    return False

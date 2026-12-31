"""Calls on the object that a method returns by reference, ``c.add(1).mul(2)`` with ``thread Ch& add(float) { ...; return *this; }``.

Such a method returns the object it is called on, so the chain is the same as its calls one after another
([class.this], [expr.call])::

    c.add(1).mul(2);                 c.add(1); c.mul(2);
    thread Ch& r = c.add(1);         c.add(1); thread Ch& r = c;
    o[i] = c.add(1).get() + c.v;     c.add(1); o[i] = c.get() + c.v;
    o[i] = Ch(2).add(1).get();       { Ch chained_1 = Ch(2); chained_1.add(1); o[i] = chained_1.get(); }

CrossGL functions return values, so :func:`separate_chained_calls` writes the calls that way. It does so for chains on a
variable, a member or an element that the statement always evaluates once, and before which it neither names the object
nor calls a function with an argument of the chain. Another chain keeps its form, and the import refuses it.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple

from .text_scanners import brace_block_spans, mask_comments_and_literals

__all__ = ["separate_chained_calls"]

_STRUCT = re.compile(
    r"\b(?:struct|class)\s+(?P<name>[A-Za-z_]\w*)[^;{}()=]*(?P<body>\{)"
)
_SPACES = r"(?:(?:thread|device|threadgroup|constant|volatile|const)\b\s*)*"
_METHOD = re.compile(
    rf"(?P<type>{_SPACES}[A-Za-z_][\w:]*(?:\s*<[^;{{}}()]*>)?[\s&*]*?)(?<![\w:])(?P<name>[A-Za-z_]\w*)\s*(?P<open>\()"
)
_OBJECT = (
    r"[A-Za-z_]\w*(?:\s*(?:\.|->)\s*[A-Za-z_]\w*(?!\w*\s*\()|\s*\[[\w\s.+*/%-]*\])*"
)
_CONTROL = re.compile(
    r"\s*(?:else\b|do\b|case\b[^:?;{}]*:(?!:)|default\s*:|(?P<head>(?:if|while|for|switch)\s*\())"
)
_NAME = re.compile(r"\b[A-Za-z_]\w*")
_ASSIGNED = re.compile(r"[^;={}]*(?<![=!<>])(?:<<|>>)?=(?!=)([^;]*)")
_DECLARATION = re.compile(
    rf"\s*(?!return\b){_SPACES}[A-Za-z_][\w:]*(?:\s*<[^;{{}}()=]*>)?[\s&*]+[A-Za-z_]\w*\s*(?:\[[^=;]*\]\s*)?="
)
_BEFORE_A_BLOCK = re.compile(
    r"(?:[;{}):]|\b(?:else|do|const|volatile|thread|device|threadgroup|constant|noexcept)|^)\s*$"
)
# ``&&``, ``||`` and ``?`` decide whether the chain is evaluated, a semicolon in parentheses is a loop's.
_CONDITIONAL = re.compile(
    r"&&|\|\||\?|;|\b(?:while|for|do|sizeof|decltype|alignof|case|using|typedef)\b"
)
_HEAD = re.compile(r"\s*(?:if|switch)\s*\(")


class _Chain(NamedTuple):
    """The calls from ``start`` to ``end`` on ``owner``, each ``name(arguments)``."""

    start: int
    end: int
    owner: str
    access: str
    calls: list


def separate_chained_calls(preprocessor: Any, code: str) -> str:
    """``code`` with the calls of its chains of methods that return their object written one after another."""
    if "*this" not in code.replace(" ", ""):
        return code
    names = _self_methods(preprocessor, code)
    if not names:
        return code
    code = _name_temporaries(code, names)
    call = re.compile(
        rf"(?<![\w.>:])(?P<owner>{_OBJECT})\s*(?P<access>\.|->)\s*(?P<name>{'|'.join(sorted(names))})\s*\("
    )
    position = 0
    while True:
        masked = mask_comments_and_literals(code)
        found = call.search(masked, position)
        if found is None:
            return code
        chain = _chain(code, masked, found, names)
        separated = chain and _separated(code, masked, chain)
        if separated is None:
            position = found.end()
            continue
        code, position = separated


def _name_temporaries(code, names):
    """``code`` with a variable for each object without a name on which a chain starts."""
    structures = "|".join(
        sorted({struct["name"] for struct in _STRUCT.finditer(code)}, key=len)[::-1]
    )
    built = re.compile(
        rf"(?<![\w.>:])(?P<type>(?:{structures})(?:\s*<[^;{{}}()]*>)?)\s*(?P<open>[({{])"
    )
    called = re.compile(rf"\s*(?=\.\s*(?:{'|'.join(sorted(names))})\s*\()")
    position = number = 0
    while True:
        masked = mask_comments_and_literals(code)
        found = built.search(masked, position)
        if found is None:
            return code
        position = found.end()
        closing = _closing(
            masked, found.start("open"), "()" if found["open"] == "(" else "{}"
        )
        if closing < 0 or called.match(masked, closing + 1) is None:
            continue
        start, controlled = _own_statement(masked, found.start()) or (None, False)
        value = code[found.start() : closing + 1]
        chain = _Chain(found.start(), closing + 1, "", ".", [value])
        if start is None or not _comes_first(masked[start : found.start()], chain):
            continue
        number += 1
        while re.search(rf"\bchained_{number}\b", masked):
            number += 1
        space = re.match(r"\s*", code[start:])[0]
        before = code[start + len(space) : found.start()]
        text = f"{found['type']} chained_{number} = {value}; {before}chained_{number}"
        end = closing + 1
        if controlled or not _DECLARATION.match(before):
            end = masked.find(";", end) + 1
            text = f"{{ {text}{code[closing + 1 : end]} }}"
        code = code[:start] + space + text + code[end:]
        position = start + len(space)


def _self_methods(preprocessor, code):
    """The names of the methods that return the object they are called on, in every structure that declares them."""
    masked = mask_comments_and_literals(code)
    bodies = dict(brace_block_spans(code, preprocessor._read_string))
    returning, others = set(), set()
    for struct in _STRUCT.finditer(masked):
        end = bodies.get(struct.start("body"))
        if end is None:
            continue
        cursor = struct.end()
        while (method := _METHOD.search(masked, cursor, end)) is not None:
            closing = _closing(masked, method.start("open"), "()")
            body = masked.find("{", closing)
            stop = masked.find(";", closing)
            if closing < 0 or body < 0 or body > end or -1 < stop < body:
                others.add(method["name"])
                cursor = max(closing, method.end())
                continue
            finish = bodies.get(body, end)
            declared = re.sub(_SPACES, "", method["type"]).strip()
            own = re.fullmatch(rf"{struct['name']}\s*(?:<[^;]*>)?\s*&", declared)
            results = re.findall(r"\breturn\b([^;]*);", masked[body:finish])
            itself = {re.sub(r"[\s()]", "", result) for result in results} == {"*this"}
            (returning if own and itself else others).add(method["name"])
            cursor = finish
    return returning - others


def _closing(masked, opening, pair):
    depth = 0
    for i in range(opening, len(masked)):
        depth += (masked[i] == pair[0]) - (masked[i] == pair[1])
        if depth == 0:
            return i
    return -1


def _chain(code, masked, found, names) -> _Chain | None:
    """The chain of calls that starts at ``found``."""
    calls, end, name = [], found.end() - 1, found["name"]
    while True:
        closing = _closing(masked, end, "()")
        if closing < 0:
            return None
        calls.append(f"{name}{code[end:closing + 1]}")
        following = re.compile(r"\s*\.\s*([A-Za-z_]\w*)\s*(?=\()").match(
            masked, closing + 1
        )
        if following is None or following[1] not in names:
            return _Chain(
                found.start(), closing + 1, found["owner"], found["access"], calls
            )
        name, end = following[1], following.end()


def _separated(code, masked, chain):
    """``code`` with ``chain`` before its statement, and where to go on, or ``None`` when it has to stay."""
    found = _own_statement(masked, chain.start)
    if found is None:
        return None
    start, controlled = found
    prefix = masked[start : chain.start]
    if _HEAD.match(prefix) and controlled or not _comes_first(prefix, chain):
        return None
    following = re.match(r"\s*;", masked[chain.end :])
    # An assignment evaluates its right side first.
    rest = _ASSIGNED.match(masked, chain.end)
    if rest and _NAME.match(chain.owner)[0] in _NAME.findall(rest[1]):
        return None
    alone = not prefix.strip() and following is not None
    if alone and len(chain.calls) == 1 and not controlled:
        return None
    calls = " ".join(f"{chain.owner}{chain.access}{call};" for call in chain.calls)
    owner = chain.owner if chain.access == "." else f"(*{chain.owner})"
    if alone:
        end = chain.end + following.end()
        text = calls
    else:
        end = chain.end
        text = f"{calls} {code[start:chain.start].lstrip()}{owner}"
    if controlled:
        finish = end if alone else masked.find(";", end) + 1
        text = "{ " + text + code[end:finish] + " }"
        end = finish
    space = re.match(r"\s*", code[start:])[0]
    return code[:start] + space + text + code[end:], start + len(space) + len(calls)


def _own_statement(masked, position):
    """Where the statement of the expression at ``position`` starts, and whether an ``if`` or a loop controls it."""
    start = _statement_start(masked, position)
    if start is None:
        return None
    controlled = False
    while (control := _CONTROL.match(masked, start, position)) is not None:
        if control["head"]:
            closing = _closing(masked, control.end() - 1, "()")
            if closing > position:
                break
            start = closing + 1
        else:
            start = control.end()
        controlled = True
    return start, controlled


def _comes_first(prefix, chain):
    """Whether the calls of ``chain`` may come before ``prefix``, the start of its statement."""
    if _CONDITIONAL.search(prefix) or _separates_expressions(prefix):
        return False
    names = set(_NAME.findall(prefix))
    if chain.owner and _NAME.match(chain.owner)[0] in names:
        return False
    given = {
        name for call in chain.calls for name in _NAME.findall(call.partition("(")[2])
    }
    changes = any(re.search(r"\+\+|--|(?<![=!<>])=(?!=)", call) for call in chain.calls)
    called = re.search(r"\w\s*\([^()]*\)|\+\+|--", prefix)
    return not names & given or not (called or changes)


def _separates_expressions(prefix):
    """Whether a comma ends an expression, or a declarator, in ``prefix``."""
    calls = []
    for i, character in enumerate(prefix):
        if character in "([{":
            calls.append(
                character == "(" and re.search(r"[\w>]\s*$", prefix[:i]) is not None
            )
        elif character in ")]}" and calls:
            calls.pop()
        elif character == "," and not (calls and calls[-1]):
            return True
    return False


def _statement_start(masked, position):
    """Where the statement around ``position`` starts, or ``None`` inside of an initializer list or a loop's head."""
    depth, start = 0, None
    for i in range(position - 1, -1, -1):
        character = masked[i]
        if character in ")]":
            depth += 1
        elif character in "([" and depth:
            depth -= 1
        elif character == "(" and start is not None:
            return None
        elif character in ";{}" and not depth:
            start = i + 1 if start is None else start
            if character == "{" and not _BEFORE_A_BLOCK.search(
                masked[max(0, i - 40) : i]
            ):
                return None
            if character != ";":
                return start
    return start

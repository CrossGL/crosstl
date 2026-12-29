"""Metal's shader log, ``os_log`` of ``<metal_logging>``, as CrossGL's debug print.

Metal 3.2 prints from a shader through an object (MSL 4.0 section 6.20)::

    constant os_log logger("com.example", "culling");

    template <typename T> void report(constant os_log& log, T value) { log.log_debug("value %f", float(value)); }

    report(logger, x);
    logger.log_with_type(os_log_type_error, "at %v3hlf", position);

CrossGL has ``printf(format, values...)`` with the format of Vulkan's debug printf, and no object::

    template <typename T> void report(T value) { printf("value %f", float(value)); }

    report(x);
    printf("at %v3f", position);

:func:`lower_logging_library` writes the calls that way in the expanded text of a unit and takes the objects out of
the declarations, the parameters and the arguments. The subsystem, the category and the level of a message are for
the host's log and are lost.

The formats differ in the length of a value. Metal names it (``hl`` is a vector's 32-bit component), Vulkan prints
32 and 64 bits, so ``hl`` goes and a value with ``h`` or ``hh`` is written with 32 bits: ``%hhx`` of ``c`` is ``%x`` of
``uint(c) & 0xffu``. A ``%s`` with a literal becomes the literal's text.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from crosstl.translator.refusals import MetalSourceRefusal

from .local_scope_declarations import matching_close, split_arguments
from .name_patterns import any_name
from .text_scanners import mask_comments_and_literals

__all__ = ["lower_logging_library"]

_DEFAULT = "os_log_default"
_METHODS = frozenset(
    {"log", "log_debug", "log_info", "log_error", "log_fault", "log_with_type"}
)
_SCOPES = r"(?:(?:\b\w+\s*)?::\s*)*"
_QUALIFIERS = r"(?:\b(?:constant|constexpr|const|static|thread|inline|extern)\b\s*)*"
_OWN_STRUCTURE = re.compile(r"\b(?:struct|class)\s+os_log\b")
_CALL = re.compile(rf"{_SCOPES}\b(?P<name>\w+)\s*(?:\.|->)\s*(?P<method>log\w*)\s*\(")
_LITERAL = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)
_CONVERSION = re.compile(
    r"%(?P<shape>[-+ #0]*(?:\*|\d*)(?:\.(?:\*|\d*))?)(?P<vector>v\d+)?(?P<length>hh|hl|h|ll|l)?(?P<conversion>.)",
    re.DOTALL,
)
_KINDS = {**dict.fromkeys("dic", "int"), **dict.fromkeys("uoxX", "uint")}
_BITS = {"h": "0xffffu", "hh": "0xffu"}
# Words in front of a name that do not declare it.
_NO_TYPES = frozenset(
    "return else case goto new delete throw sizeof do in using namespace typename".split()
)
# Stands for an object that goes from a list of parameters or arguments.
_GONE = "\x00"
_GONE_FROM_LIST = re.compile(rf",\s*{_GONE}|{_GONE}\s*,\s*|{_GONE}")


class _Name(NamedTuple):
    """A declaration of ``name``, visible in the text from ``start`` to ``end``."""

    name: str
    start: int
    end: int
    is_log: bool


def lower_logging_library(code: str) -> str:
    """Rewrite the uses of Metal's logging library in ``code`` as calls of ``printf``."""
    if "os_log" not in code:
        return code
    masked = mask_comments_and_literals(code)
    code, kind = _without_aliases(code, masked)
    masked = mask_comments_and_literals(code)
    names, edits = _declarations(masked, kind)
    if not names and _DEFAULT not in masked:
        return code
    code = _apply(code, edits)
    masked = mask_comments_and_literals(code)
    # The edits keep every position: what they take out of the text becomes spaces.
    code = _apply(
        code, _passed_objects(masked, names) + _calls(code, masked, names), pad=False
    )
    return _GONE_FROM_LIST.sub("", code) if _GONE in code else code


def _apply(code, edits, pad=True):
    """``code`` with each ``(start, end, text)`` replaced; ``pad`` keeps the positions of what follows."""
    parts, at = [], 0
    for start, end, text in sorted(edits):
        if pad:
            text += re.sub(r"[^\n]", " ", code[start + len(text) : end])
        parts += [code[at:start], text]
        at = end
    return "".join([*parts, code[at:]])


# Declarations ---------------------------------------------------------------------------------------------------------


def _without_aliases(code, masked):
    """``code`` without the names it gives the type, and an expression that matches the type's names."""
    kinds = [
        (
            rf"{_SCOPES}\bmetal\s*::\s*os_log\b"
            if _OWN_STRUCTURE.search(masked)
            else rf"{_SCOPES}\bos_log\b"
        )
    ]
    edits = [
        (*match.span(), "")
        for match in re.finditer(
            rf"\busing\s+{_SCOPES}(?:os_log|{_DEFAULT})\s*;", masked
        )
        if not _OWN_STRUCTURE.search(masked)
    ]
    for kind in kinds:
        for match in re.finditer(
            rf"\busing\s+(?P<name>\w+)\s*=\s*{kind}\s*;|\btypedef\s+{kind}\s+(?P<old>\w+)\s*;",
            masked,
        ):
            edits.append((*match.span(), ""))
            name = match["name"] or match["old"]
            if name != "os_log" or len(kinds) == 1:
                kinds.append(rf"{_SCOPES}\b{name}\b")
    return _apply(code, edits), f"(?:{'|'.join(dict.fromkeys(kinds))})"


def _declarations(masked, kind):
    """The names declared as a log or like one, and the edits that take the logs out of the declarations."""
    names, edits = [], []
    declared = re.compile(
        rf"{_QUALIFIERS}{kind}\s*(?:\b(?:const|constant|thread)\b\s*)*(?P<by>[&*]?)\s*(?:\bconst\b\s*)?"
        r"(?P<name>\b(?!const\b)\w+)\s*(?P<after>[=;({,)])"
    )
    for match in declared.finditer(masked):
        start = match.start()
        if match["after"] in ",)":
            names.append(
                _Name(match["name"], start, _parameter_end(masked, start), True)
            )
            edits.append((start, match.start("after"), _GONE))
            continue
        end = _statement_end(masked, match.start("name"))
        # An object is a constant of the program, a reference belongs to its block.
        visible = _block_end(masked, start) if match["by"] else len(masked)
        for part in split_arguments(masked[match.start("name") : end]):
            name = re.search(r"\w+", part)
            if name is not None:
                names.append(_Name(name.group(), start, visible, True))
        edits.append((start, end + 1, ""))
    while True:
        # ``constant auto& same = logger;``
        found = _deduced(masked, names)
        if not found:
            break
        names += [name for name, _edit in found]
        edits += [edit for _name, edit in found]
    if names:
        names += _others(masked, names, edits)
    return names, edits


def _deduced(masked, names):
    known = {(name.name, name.start) for name in names}
    logs = any_name({_DEFAULT, *(name.name for name in names)})
    found = []
    for match in re.finditer(
        rf"{_QUALIFIERS}\bauto\b\s*[&*]?\s*(?P<name>\w+)\s*=\s*&?\s*{_SCOPES}\b(?:{logs})\b\s*;",
        masked,
    ):
        if (match["name"], match.start()) not in known:
            end = _block_end(masked, match.start())
            name = _Name(match["name"], match.start(), end, True)
            found.append((name, (*match.span(), "")))
    return found


def _others(masked, names, edits):
    """The declarations of something else with the name of a log, which hide it."""
    others = []
    logs = any_name({name.name for name in names})
    for match in re.finditer(
        rf"\b(?P<type>[A-Za-z_]\w*)(?:\s*[&*>]+\s*|\s+)(?P<name>{logs})\s*(?P<after>[=;,)\[{{])",
        masked,
    ):
        at = match.start("name")
        if match["type"] in _NO_TYPES or any(s <= at < e for s, e, _ in edits):
            continue
        if match["after"] in ",)":
            end = _parameter_end(masked, match.start())
        else:
            end = _block_end(masked, match.start())
        others.append(_Name(match["name"], match.start(), end, False))
    return others


def _statement_end(masked, position):
    for match in re.compile(r"[({;]").finditer(masked, position):
        if match.group() == ";":
            return match.start()
        close = matching_close(masked, match.start())
        if close is None:
            break
        end = masked.find(";", close)
        return len(masked) - 1 if end < 0 else end
    return len(masked) - 1


def _block_end(masked, position):
    """The end of the block that ``position`` is in, or of the text."""
    depth = 0
    for match in re.compile(r"[{}]").finditer(masked, position):
        depth += 1 if match.group() == "{" else -1
        if depth < 0:
            return match.start()
    return len(masked)


def _parameter_end(masked, position):
    """The end of the function that has a parameter at ``position``."""
    depth = 0
    for match in re.compile(r"[()]").finditer(masked, position):
        depth += 1 if match.group() == "(" else -1
        if depth < 0:
            body = re.compile(r"[{;]").search(masked, match.end())
            if body is None or body.group() == ";":
                break
            close = matching_close(masked, body.start())
            return len(masked) if close is None else close
    return position


# Uses -----------------------------------------------------------------------------------------------------------------


def _is_log(name, position, names):
    """Whether ``name`` stands for a log at ``position``."""
    if name == _DEFAULT:
        return True
    visible = [
        found
        for found in names
        if found.name == name and found.start <= position <= found.end
    ]
    return bool(visible) and max(visible, key=lambda found: found.start).is_log


def _passed_objects(masked, names):
    """The edits that take the logs out of the arguments of calls."""
    logs = any_name({_DEFAULT, *(name.name for name in names)})
    return [
        (match.start("whole"), match.end("whole"), _GONE)
        for match in re.finditer(
            rf"(?<=[(,])(?P<whole>\s*&?\s*{_SCOPES}\b(?P<name>{logs})\s*)(?=[,)])",
            masked,
        )
        if _is_log(match["name"], match.start("name"), names)
    ]


def _calls(code, masked, names):
    """The edits that write the calls of the logs as debug prints."""
    function = "debugPrintfEXT" if re.search(r"\bprintf\b", masked) else "printf"
    edits = []
    for match in _CALL.finditer(masked):
        if not _is_log(match["name"], match.start("name"), names):
            continue
        method = match["method"]
        if method not in _METHODS:
            raise MetalSourceRefusal(f"os_log has no member function '{method}'")
        close = matching_close(masked, match.end() - 1)
        if close is None:
            continue
        arguments = split_arguments(code, masked, match.end() - 1, close)
        if method == "log_with_type":
            arguments = arguments[1:]
        text = f"{function}({', '.join(_print_arguments(arguments))})"
        lines = code.count("\n", match.start(), close) - text.count("\n")
        edits.append((match.start(), close + 1, text + "\n" * max(lines, 0)))
    return edits


def _print_arguments(arguments):
    """The arguments of ``printf`` for those of a log: the format and its values."""
    literals = _LITERAL.findall(arguments[0]) if arguments else []
    if not literals or _LITERAL.sub("", arguments[0]).strip():
        return arguments  # The output refuses a format that is no literal.
    pending = list(arguments[1:])
    values = []

    def convert(match):
        conversion = match["conversion"]
        if conversion == "%":
            return match.group()
        for _width in range(match["shape"].count("*")):
            values.extend(pending[:1])
            del pending[:1]
        value = pending.pop(0) if pending else None
        if conversion == "s" and value is not None:
            texts = _LITERAL.findall(value)
            if texts and not _LITERAL.sub("", value).strip() and not match["shape"]:
                return "".join(text[1:-1] for text in texts).replace("%", "%%")
        length = match["length"] or ""
        if value is not None:
            if length in _BITS:
                kind = _KINDS.get(conversion, "float")
                value = f"{kind}{(match['vector'] or '')[1:]}({value})"
                if kind == "uint":
                    value = f"({value} & {_BITS[length]})"
            values.append(value)
        length = "" if length.startswith("h") else length
        return f"%{match['shape']}{match['vector'] or ''}{length}{conversion}"

    text = _CONVERSION.sub(convert, "".join(literal[1:-1] for literal in literals))
    return [f'"{text}"', *values, *pending]

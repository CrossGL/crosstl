"""Top-level delimiter scans over Metal source fragments that jump between the characters they act on.

The Metal preprocessor splits declarator lists, peels default initializers, finds parameter lists and strips
comments from fragments of C++ text many thousands of times per translation unit. Stepping through those
fragments one character at a time, with a ``str.startswith`` probe for comments at every position, was a large
share of the time spent on big kernels. These scans give the same results, but search for the next character
that can change their state, and return at once when the fragment cannot contain the delimiter they look for.

``read_string`` is the caller's quoted-literal reader: it returns the literal at a position and its length, so
these scans treat strings exactly as the scans they replaced did.
"""

import re
from bisect import bisect_left
from functools import lru_cache
from typing import Callable, Iterator, List, Optional, Sequence, Set, Tuple

from .name_patterns import identifier_branches

ReadString = Callable[[str, int], Tuple[str, int]]

_TEMPLATE_HEAD = re.compile(r"template\s*<")
_COMMA_STOPS = re.compile(r"[\"'/<>()\[\]{},]")
_DEFAULT_VALUE_STOPS = re.compile(r"[\"'/<>()\[\]{}=]")
_PARAMETER_STOPS = re.compile(r"[\"'/<>()\[\]]")
_DECLTYPE_OPEN = re.compile(r"(?<![\w$])decltype\s*$")
_COMMENT_OR_QUOTE = re.compile(r"[\"']|//|/\*")
_COMPOUND_ASSIGNMENT_PREFIXES = "=<>!+-*/%&|^~"


def split_top_level_commas(text: str, read_string: ReadString) -> List[str]:
    """Split ``text`` at commas outside brackets, braces, parentheses, angles, strings and comments.

    Each part is stripped and an empty last part is dropped. ``<<`` never opens an angle.
    """
    if "," not in text:
        stripped = text.strip()
        return [stripped] if stripped else []
    parts: List[str] = []
    part_start = 0
    paren = bracket = brace = angle = 0
    i = 0
    length = len(text)
    search = _COMMA_STOPS.search
    while i < length:
        match = search(text, i)
        if match is None:
            break
        i = match.start()
        ch = text[i]
        if ch == '"' or ch == "'":
            i += read_string(text, i)[1]
            continue
        if ch == "/":
            if text.startswith("//", i):
                end = text.find("\n", i)
                if end == -1:
                    break
                i = end
                continue
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                if end == -1:
                    break
                i = end + 2
                continue
        elif ch == "<" and text.startswith("<<", i):
            i += 2
            continue
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "<":
            if not (paren or bracket or brace):
                angle += 1
        elif ch == ">":
            if not (paren or bracket or brace):
                angle = max(0, angle - 1)
        elif not (paren or bracket or brace or angle):
            parts.append(text[part_start:i].strip())
            part_start = i + 1
        i += 1
    tail = text[part_start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _first_top_level_equals(
    text: str, read_string: ReadString, plain_assignment: bool
) -> Optional[int]:
    # Offset of the first `=` outside brackets, braces, parentheses, angles, strings and comments. A `//`
    # comment or an unterminated `/*` ends the scan. With ``plain_assignment`` the `=` must not be part of
    # `==` or of a comparison or compound assignment operator.
    paren = bracket = brace = angle = 0
    i = 0
    length = len(text)
    search = _DEFAULT_VALUE_STOPS.search
    while i < length:
        match = search(text, i)
        if match is None:
            return None
        i = match.start()
        ch = text[i]
        if ch == '"' or ch == "'":
            i += read_string(text, i)[1]
            continue
        if ch == "/":
            if text.startswith("//", i):
                return None
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                if end == -1:
                    return None
                i = end + 2
                continue
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        elif not (paren or bracket or brace or angle):
            if not plain_assignment:
                return i
            following = text[i + 1] if i + 1 < length else ""
            preceding = text[i - 1] if i > 0 else ""
            if following != "=" and preceding not in _COMPOUND_ASSIGNMENT_PREFIXES:
                return i
        i += 1
    return None


def strip_top_level_default_value(text: str, read_string: ReadString) -> str:
    """Return ``text`` up to its first top-level ``=``, stripped; all of ``text`` when it has none."""
    if "=" in text:
        equals = _first_top_level_equals(text, read_string, plain_assignment=False)
        if equals is not None:
            return text[:equals].strip()
    return text.strip()


def split_top_level_assignment(
    text: str, read_string: ReadString
) -> Tuple[str, Optional[str]]:
    """Split ``text`` at its first top-level plain ``=`` into stripped (lhs, rhs); rhs is None without one."""
    if "=" in text:
        equals = _first_top_level_equals(text, read_string, plain_assignment=True)
        if equals is not None:
            return text[:equals].strip(), text[equals + 1 :].strip()
    return text.strip(), None


def function_parameter_start(header: str, read_string: ReadString) -> Optional[int]:
    """Offset of the first ``(`` outside parentheses, brackets, angles, strings and comments in ``header``.

    An unterminated comment, or a ``//`` comment without a following line, ends the scan with None.
    """
    if "(" not in header:
        return None
    paren = bracket = angle = 0
    i = 0
    length = len(header)
    search = _PARAMETER_STOPS.search
    while i < length:
        match = search(header, i)
        if match is None:
            return None
        i = match.start()
        ch = header[i]
        if ch == '"' or ch == "'":
            i += read_string(header, i)[1]
            continue
        if ch == "/":
            if header.startswith("//", i):
                end = header.find("\n", i)
                if end == -1:
                    return None
                i = end + 1
                continue
            if header.startswith("/*", i):
                end = header.find("*/", i + 2)
                if end == -1:
                    return None
                i = end + 2
                continue
        elif ch == "(":
            # The operand of a ``decltype`` return type is no parameter list ([dcl.type.decltype]).
            if not (paren or bracket or angle) and not _DECLTYPE_OPEN.search(
                header, max(0, i - 64), i
            ):
                return i
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)
        elif ch == "<":
            angle += 1
        elif ch == ">":
            angle = max(0, angle - 1)
        i += 1
    return None


def trailing_name_start(text: str, name: str) -> Optional[int]:
    """Where ``name`` starts when it is the last word of ``text``, or None.

    A pattern for each name would push the others out of ``re``'s cache, and compiling takes longer than the search.
    """
    start = len(text.rstrip()) - len(name)
    if not name or start < 0 or not text.startswith(name, start):
        return None
    before = text[start - 1] if start else " "
    return None if before.isalnum() or before == "_" else start


def strip_comments_outside_strings(value: str, read_string: ReadString) -> str:
    """Remove ``//`` and ``/* */`` comments from ``value``, keeping string literals verbatim.

    A ``//`` comment takes its newline with it. An unterminated comment, or a ``//`` comment without a
    following line, drops the rest of the text.
    """
    if "//" not in value and "/*" not in value:
        return value
    pieces: List[str] = []
    position = 0
    search = _COMMENT_OR_QUOTE.search
    while True:
        match = search(value, position)
        if match is None:
            pieces.append(value[position:])
            break
        start = match.start()
        pieces.append(value[position:start])
        token = match.group()
        if token == "//":
            end = value.find("\n", start)
            if end == -1:
                break
            position = end + 1
        elif token == "/*":
            end = value.find("*/", start + 2)
            if end == -1:
                break
            position = end + 2
        else:
            literal, consumed = read_string(value, start)
            pieces.append(literal)
            position = start + consumed
    return "".join(pieces)


# A string or character literal, or a comment; a block comment the text does not close runs to its end.
_LITERAL_OR_COMMENT = re.compile(
    r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|//[^\n]*|/\*.*?(?:\*/|\Z)", re.S
)


def blank_comments(text: str) -> str:
    """``text`` with every comment's characters but its line breaks replaced by spaces: a ``#`` in a
    comment starts no directive ([lex.phases]/1.3)."""

    def blank(match: re.Match) -> str:
        found = match.group(0)
        return re.sub(r"[^\n]", " ", found) if found.startswith("/") else found

    return _LITERAL_OR_COMMENT.sub(blank, text)


_MASK_STARTS = re.compile(r"//|/\*|[\"']")
_NOT_NEWLINE = re.compile(r"[^\n]")


def mask_comments_and_literals(source: str) -> str:
    """Return ``source`` with comments and quoted literals blanked to spaces, keeping every offset.

    Newlines inside block comments and literals are kept. Inside a literal a backslash is blanked but the
    character it escapes is kept, so an escaped quote stays visible; a literal without its closing quote runs
    to the end of the text.
    """
    search = _MASK_STARTS.search
    match = search(source)
    if match is None:
        return source
    pieces: List[str] = []
    position = 0
    length = len(source)
    while match is not None:
        start = match.start()
        pieces.append(source[position:start])
        token = match.group()
        if token == "//":
            end = source.find("\n", start)
            if end == -1:
                end = length
            pieces.append(" " * (end - start))
            position = end
        elif token == "/*":
            end = source.find("*/", start + 2)
            stop = length if end == -1 else end + 2
            pieces.append(_NOT_NEWLINE.sub(" ", source[start:stop]))
            position = stop
        else:
            pieces.append(" ")
            i = start + 1
            while i < length:
                current = source[i]
                if current == "\\":
                    pieces.append(" ")
                    if i + 1 < length:
                        pieces.append(source[i + 1])
                    i += 2
                    continue
                pieces.append("\n" if current == "\n" else " ")
                i += 1
                if current == token:
                    break
            position = min(i, length)
        match = search(source, position)
    pieces.append(source[position:])
    return "".join(pieces)


_BLOCK_STOPS = re.compile(r"[\"'{}]|//|/\*")


def brace_block_spans(source: str, read_string: ReadString) -> List[Tuple[int, int]]:
    """Return ``(open, close + 1)`` for each matched brace pair outside strings and comments, in closing order.

    An unmatched ``}`` is ignored. An unterminated comment ends the scan.
    """
    spans: List[Tuple[int, int]] = []
    stack: List[int] = []
    search = _BLOCK_STOPS.search
    i = 0
    while True:
        match = search(source, i)
        if match is None:
            break
        i = match.start()
        token = match.group()
        if token == "{":
            stack.append(i)
        elif token == "}":
            if stack:
                spans.append((stack.pop(), i + 1))
        elif token == "//":
            end = source.find("\n", i)
            if end == -1:
                break
            i = end + 1
            continue
        elif token == "/*":
            end = source.find("*/", i + 2)
            if end == -1:
                break
            i = end + 2
            continue
        else:
            i += read_string(source, i)[1]
            continue
        i += 1
    return spans


def declaration_matches(
    pattern: "re.Pattern[str]", code: str, excluded_spans: Sequence[Tuple[int, int]]
) -> Iterator["re.Match[str]"]:
    """Skip the interiors of excluded braced bodies when scanning declarations.

    The patterns used here cannot consume a brace. Keep the opening brace
    visible to a lookahead, as in ``float x{0}``, and scan in the original
    string so offsets and lookbehinds after the closing brace stay intact.
    Other exclusions still need the caller's check on each match position.
    """
    start = 0
    for left, right in sorted(excluded_spans):
        if (
            0 < left < right < len(code)
            and code[left - 1] == "{"
            and code[right] == "}"
        ):
            if start < left:
                yield from pattern.finditer(code, start, left)
            start = max(start, right)
    yield from pattern.finditer(code, start)


# A declarator ends at punctuation, so its variable name cannot in turn
# start a declaration. Only "const" or "volatile" can intervene as words
# between the type and the variable name.
_DECLARATOR = (
    r"(?:\s+(?:const|volatile)\b)*\s*"
    r"(?P<indirection>[*&]+)?\s*"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"(?=[;,)=\[{(])"
)
_NAMED_TYPE_DECLARATION = re.compile(r"\b(?P<type>[A-Za-z_]\w*)\b" + _DECLARATOR)
_PLAIN_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")


def _named_type_declaration_pattern(type_name: str) -> "re.Pattern[str]":
    return re.compile(rf"\b{re.escape(type_name)}\b" + _DECLARATOR)


def _declarations_of(code: str, names: Set[str]) -> "re.Pattern[str]":
    # A small set with a few initials lets the regex engine skip most
    # of a large source before it needs to try the declarator pattern.
    # Keep the first match of the general scan when a requested name
    # could be a qualifier in an unrelated declaration.
    if (
        len(code) < 65_536
        or len(names) > 64
        or len({name[0] for name in names}) > 16
        or "const" in names
        or "volatile" in names
        or sum(map(len, names)) > 1024
    ):
        return _NAMED_TYPE_DECLARATION
    return re.compile(rf"(?P<type>{identifier_branches(sorted(names))})" + _DECLARATOR)


def find_named_type_declarations(
    code: str, type_names, excluded_spans=()
) -> List[Tuple[str, "re.Match[str]"]]:
    """Return ``(type name, match)`` for each declaration of a variable of one of ``type_names``, by position.

    A match has the groups ``indirection`` (``*``/``&`` characters, or ``None``) and ``name``. Each type name
    is matched as a whole word. The caller may supply spans it will discard, so whole bodies can be
    skipped here. It still checks every match against all exclusions, including partial declarations.
    """
    names = set(type_names)
    if not names:
        return []
    if all(_PLAIN_IDENTIFIER.fullmatch(name) for name in names):
        return [
            (match.group("type"), match)
            for match in declaration_matches(
                _declarations_of(code, names), code, excluded_spans
            )
            if match.group("type") in names
        ]
    found = [
        (match.start(), name, match)
        for name in sorted(names)
        for match in _named_type_declaration_pattern(name).finditer(code)
    ]
    found.sort(key=lambda item: item[0])
    return [(name, match) for _start, name, match in found]


_FIRST_PARAMETER = re.compile(
    r"\s*(?:void\s*)?\)|\s*(?:(?:const|device|constant|thread|threadgroup)\s+)*[A-Za-z_][\w:]*"
    r"(?:\s*<[^()]*>)?\s*[*&\s]\s*[A-Za-z_]\w*\s*[,)=\[]"
)


def declares_function(code: str, name_end: int) -> bool:
    """Whether the declarator that ends at ``name_end`` declares a function instead of a variable.

    ``Cell make(float weight) {`` and ``Cell make(float weight);`` declare functions that return a ``Cell``, while
    ``Cell cell(weight);`` initializes a variable.
    """
    opening = re.compile(r"\s*\(").match(code, name_end)
    if opening is None:
        return False
    depth = 0
    for index in range(opening.end() - 1, len(code)):
        character = code[index]
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                break
    else:
        return False
    if re.compile(r"\s*\{").match(code, index + 1):
        return True
    parameter = _FIRST_PARAMETER.match(code, opening.end())
    return parameter is not None and "*" not in parameter.group(0).strip()


@lru_cache(maxsize=16)
def _template_heads(code):
    heads = [match.start() for match in _TEMPLATE_HEAD.finditer(code)]
    return [
        start
        for start in heads
        if start == 0 or not (code[start - 1].isalnum() or code[start - 1] == "_")
    ]


def next_template_head(code, position):
    """The first ``template <`` of ``code`` from ``position`` on, or ``None``.

    A dozen passes look for templates in the same unit, so its positions are found once.
    """
    heads = _template_heads(code)
    index = bisect_left(heads, position)
    return heads[index] if index < len(heads) else None


def call_name_start(code: str, name: str, arguments_open: int) -> int:
    """Where ``name`` stands in the statement that ends in the call with arguments at ``arguments_open``.

    It is ``arguments_open`` when the statement does not spell the name, as with ``f(x)`` for ``operator()``. The rest
    of the text is not searched, because a file can hold thousands of such calls.
    """
    statement = max(code.rfind(stop, 0, arguments_open) for stop in ";{}") + 1
    start = code.rfind(name, statement, arguments_open)
    return arguments_open if start < 0 else start

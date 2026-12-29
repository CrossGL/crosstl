"""Preprocessor support for DirectX HLSL source imports."""

import os
import re
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple, Union

from crosstl.translator.diagnostics import SourceSpan
from crosstl.translator.preprocessor.engine import (
    DIRECTIVE_CODE,
    INCLUDE_CODE,
    INCLUDE_DEPTH_CODE,
    MAX_INCLUDE_DEPTH,
    PreprocessorError,
)
from crosstl.translator.preprocessor.macros import UnterminatedInvocation
from crosstl.translator.refusals import DirectXSyntaxError

from ..toolkit_headers import HLSL_HEADERS
from .macro_expansion import (
    HLSL_MACROS,
    MacroDialect,
    code_extent,
    comments_to_spaces,
    evaluate_condition,
    expand_condition,
    expand_line,
)

PRESERVED_SYSTEM_INCLUDE_SENTINEL = "__CROSSGL_HLSL_PRESERVED_INCLUDE__ "
HEADER_EXTENSIONS = (".h", ".hh", ".hpp", ".hxx", ".cuh", ".hlsli", ".fxh", ".slangh")
# ``\w`` on a str pattern is exactly ``str.isalnum()`` or ``_``.
IDENTIFIER_CONTINUATION_RE = re.compile(r"\w*")
INCLUDE_OPERAND_RE = re.compile(r"\"[^\"]+\"|<[^>]+>")


class OutputLines(list):
    """Lines that one ``_process_lines`` call writes. ``origins[i]`` is where line ``i`` comes from:
    ``(file, physical_line, include_site)``, where ``include_site`` is the origin of the ``#include`` directive that
    read ``file``, or ``None`` in the file being preprocessed. ``#line`` directives do not change origins.
    """

    def __init__(self) -> None:
        super().__init__()
        self.origins: List[Optional[Tuple]] = []

    def emit(self, text: str, origin: Tuple) -> None:
        self.append(text)
        self.origins.append(origin)

    def emit_lines(self, lines: List[str]) -> None:
        self.extend(lines)
        self.origins.extend(getattr(lines, "origins", None) or [None] * len(lines))


def text_line_origins(output: List[str]) -> List[Optional[Tuple]]:
    """The origin of every line of ``"\\n".join(output)``: a written line that spans several physical lines (a block
    comment, a macro invocation continued on the next line) gives each of them the next physical line.
    """
    origins = getattr(output, "origins", None) or [None] * len(output)
    expanded: List[Optional[Tuple]] = []
    for text, origin in zip(output, origins):
        expanded.append(origin)
        for step in range(1, text.count("\n") + 1):
            expanded.append(
                None if origin is None else (origin[0], origin[1] + step, origin[2])
            )
    return expanded


# An identifier that a parenthesis follows, the only form in which a function-like macro is invoked.
_CALLED_NAME = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


@dataclass
class Macro:
    """Object-like or function-like HLSL preprocessor macro."""

    name: str
    params: Optional[List[str]] = None
    replacement: str = ""
    is_variadic: bool = False

    def is_function_like(self) -> bool:
        return self.params is not None


class LogicalLines(list):
    """Logical source lines; ``physical[i]`` is the number of physical lines that line ``i`` spans."""

    def __init__(self, lines: List[str], physical: List[int]):
        super().__init__(lines)
        self.physical = physical


class HLSLPreprocessor:
    """Small HLSL preprocessor used before lexing imported source files.

    Directives are interpreted line by line here; macro replacement follows the C++ rules through the shared
    preprocessor's expander (:mod:`.macro_expansion`), configured by ``macro_dialect`` for the compiler whose
    source a subclass reads.
    """

    macro_dialect: MacroDialect = HLSL_MACROS
    toolkit_headers: FrozenSet[str] = HLSL_HEADERS
    # ``#include_next`` is an extension of GCC and Clang. DXC, slangc and glslang reject it.
    has_include_next = False
    # Where ``#include_next`` goes on in a header found next to the file that includes it: after that file's own
    # include path entry, as in Clang, or at the start of the include path, as in GCC and NVCC.
    sibling_keeps_include_position = True

    def __init__(
        self,
        include_paths: Optional[List[str]] = None,
        defines: Optional[Dict[str, str]] = None,
        strict: bool = False,
        max_expansion_depth: int = 64,
    ):
        self.include_paths = include_paths or []
        self.macros: Dict[str, Macro] = {}
        self.strict = strict
        self.max_expansion_depth = max_expansion_depth
        self.pragma_once_files: Set[str] = set()
        # State of the built-in macros (macro_expansion): __COUNTER__, __INCLUDE_LEVEL__ and __BASE_FILE__,
        # the physical line of each part of a joined line, and whether a replaced line ends in a
        # function-like macro name that a '(' on a following line would still invoke.
        self._macro_counter = 0
        self._include_depth = 0
        self._base_file: Optional[str] = None
        # The include path entry that the file being read was found in, and the one of the last header found.
        # None for a file that was not found through the include path.
        self._include_position: Optional[int] = None
        self._found_position: Optional[int] = None
        self._joined_line_numbers: Optional[List[int]] = None
        self._invocation_continues = False
        # The origin of the #include directive being read, and the origin of every line of the last output
        # (see OutputLines). ``line_origins`` is a result of ``preprocess``, not an input to it.
        self._include_site: Optional[Tuple] = None
        self.line_origins: List[Optional[Tuple]] = []

        if defines:
            for name, value in defines.items():
                self.macros[name] = Macro(
                    name=name, params=None, replacement=str(value)
                )

    def preprocess(self, code: str, file_path: Optional[str] = None) -> str:
        self._macro_counter = 0
        self._include_depth = 0
        self._include_position = self._position_of(file_path)
        self._base_file = file_path
        logical_lines = self._split_logical_lines(code)
        self._include_site = None
        output_lines = self._process_lines(logical_lines, file_path)
        self.line_origins = text_line_origins(output_lines)
        return "\n".join(output_lines).replace(
            PRESERVED_SYSTEM_INCLUDE_SENTINEL, "#include "
        )

    def _split_logical_lines(self, code: str) -> List[str]:
        """Logical lines of ``code``: backslash-newline splices are removed ([lex.phases]/1.2), and a line that
        opens a block comment continues to the line that closes it, because a comment is one space
        ([lex.phases]/1.3): a directive goes on after its comment (which becomes a space) and a ``#`` inside a
        comment starts no directive. A text line keeps the comment and its line breaks.
        """
        lines = code.splitlines()
        logical_lines: List[str] = []
        physical: List[int] = []
        buffer = ""
        spliced = 0
        comment_at = -1  # where the block comment that ``buffer`` leaves open starts
        checked = 0  # ``buffer`` before this offset holds no comment end
        for line in lines:
            stripped = line.rstrip()
            if stripped.endswith("\\"):
                buffer += stripped[:-1]
                spliced += 1
                continue
            buffer += line
            if comment_at >= 0 and "*/" not in buffer[checked:]:
                extent = comment_at
            else:
                start = max(comment_at, 0)
                extent = start + code_extent(buffer[start:])
            if extent < len(buffer):
                comment_at = extent
                buffer += "\n"
                checked = len(buffer) - 1
                spliced += 1
                continue
            if comment_at >= 0 and self._is_directive_line(buffer):
                buffer = comments_to_spaces(buffer)
            logical_lines.append(buffer)
            physical.append(spliced + 1)
            buffer = ""
            spliced = 0
            comment_at = -1
        if buffer:
            if comment_at >= 0:
                buffer = buffer[:-1]  # the source ends inside a block comment
            logical_lines.append(buffer)
            physical.append(spliced)
        return LogicalLines(logical_lines, physical)

    def _is_directive_line(self, line: str) -> bool:
        """Whether ``line`` starts with ``#``, or with its alternative token ``%:`` where the dialect has
        digraphs ([lex.digraph])."""
        stripped = line.lstrip()
        return stripped.startswith("#") or (
            self.macro_dialect.mode.digraphs and stripped.startswith("%:")
        )

    def _paren_balance(self, text: str) -> int:
        balance = 0
        i = 0
        while i < len(text):
            if text[i] in "\"'":
                _literal, consumed = self._read_string(text, i)
                i += consumed
                continue
            if text.startswith("//", i):
                # A joined invocation keeps its line breaks; the comment ends with its line.
                newline = text.find("\n", i + 2)
                if newline == -1:
                    break
                i = newline + 1
                continue
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                if end == -1:
                    break
                i = end + 2
                continue
            if text[i] == "(":
                balance += 1
            elif text[i] == ")" and balance > 0:
                balance -= 1
            i += 1
        return balance

    def _process_lines(self, lines: List[str], file_path: Optional[str]) -> List[str]:
        output = OutputLines()
        conditional_stack: List[Dict[str, bool]] = []
        current_line = 1
        physical_line = 1
        current_file = file_path
        include_site = self._include_site

        def is_active() -> bool:
            return all(frame["active"] for frame in conditional_stack)

        physical = getattr(lines, "physical", None)
        idx = 0
        while idx < len(lines):
            raw_line = lines[idx]
            line = raw_line
            stripped = line.lstrip()
            active = is_active()
            consumed_lines = 1
            origin = (file_path, physical_line, include_site)

            if self._is_directive_line(stripped):
                if stripped.startswith("%:"):
                    stripped = "#" + stripped[2:]
                directive, rest = self._parse_directive(stripped)
                if directive in ("if", "ifdef", "ifndef"):
                    # The condition of a group nested in a skipped group is not evaluated ([cpp.cond]/13).
                    condition = active and self._evaluate_condition(
                        directive, rest, current_line, current_file
                    )
                    parent_active = active
                    active_now = parent_active and condition
                    conditional_stack.append(
                        {
                            "parent_active": parent_active,
                            "active": active_now,
                            "branch_taken": condition,
                        }
                    )
                elif directive == "elif":
                    if not conditional_stack:
                        raise DirectXSyntaxError("#elif without #if")
                    frame = conditional_stack[-1]
                    if frame["parent_active"] and not frame["branch_taken"]:
                        condition = self._evaluate_expression(
                            self._expand_macros(rest, current_line, True, current_file)
                        )
                        frame["active"] = condition
                        frame["branch_taken"] = condition
                    else:
                        frame["active"] = False
                elif (
                    directive in ("elifdef", "elifndef") and self.macro_dialect.elifdef
                ):
                    if not conditional_stack:
                        raise DirectXSyntaxError(f"#{directive} without #if")
                    frame = conditional_stack[-1]
                    if frame["parent_active"] and not frame["branch_taken"]:
                        condition = self._evaluate_condition(
                            directive[2:], rest, current_line, current_file
                        )
                        frame["active"] = condition
                        frame["branch_taken"] = condition
                    else:
                        frame["active"] = False
                elif directive == "else":
                    if not conditional_stack:
                        raise DirectXSyntaxError("#else without #if")
                    frame = conditional_stack[-1]
                    frame["active"] = (
                        frame["parent_active"] and not frame["branch_taken"]
                    )
                    frame["branch_taken"] = True
                elif directive == "endif":
                    if not conditional_stack:
                        raise DirectXSyntaxError("#endif without #if")
                    conditional_stack.pop()
                elif not active:
                    pass
                elif directive == "define":
                    self._handle_define(rest)
                elif directive == "undef":
                    name = rest.strip()
                    if name in self.macros:
                        del self.macros[name]
                elif directive == "include":
                    output.emit_lines(self._process_include(rest, file_path, origin))
                elif directive == "include_next":
                    if not self.has_include_next:
                        raise self._include_error(
                            "#include_next is not supported by this language",
                            origin,
                            DIRECTIVE_CODE,
                        )
                    output.emit_lines(
                        self._process_include(rest, file_path, origin, True)
                    )
                elif directive == "line":
                    line_info = self._handle_line_directive(rest)
                    if line_info is not None:
                        line_number, line_file = line_info
                        current_line = line_number - 1
                        if line_file is not None:
                            current_file = line_file
                elif directive == "pragma":
                    if active and self._is_pragma_once(rest) and current_file:
                        self.pragma_once_files.add(self._canonical_path(current_file))
                    elif active:
                        output.emit(line, origin)
                elif directive in ("error", "warning"):
                    if directive == "error" or self.strict:
                        raise DirectXSyntaxError(f"#{directive}: {rest.strip()}")
                elif (
                    not directive
                    and not self._strip_macro_comments(stripped[1:]).strip()
                ):
                    pass  # the null directive ([cpp.null])
                else:
                    if active:
                        output.emit(line, origin)
            else:
                if active:
                    line, consumed_lines = self._join_multiline_function_macro_call(
                        lines, idx
                    )
                    expanded, consumed_lines = self._expand_text_line(
                        lines, idx, line, consumed_lines, current_line, current_file
                    )
                    output.emit(expanded, origin)
            if physical is not None:
                step = sum(physical[idx : idx + consumed_lines])
            else:
                step = consumed_lines
            current_line += step
            physical_line += step
            idx += consumed_lines

        if conditional_stack:
            raise DirectXSyntaxError("Unterminated #if block")

        return output

    def _expand_text_line(
        self,
        lines: List[str],
        start: int,
        line: str,
        consumed: int,
        line_num: int,
        file_path: Optional[str],
    ) -> Tuple[str, int]:
        """Replace the macros of the text line ``line`` (``lines[start:start + consumed]`` joined), joining
        following lines while a macro invocation continues on them: its argument list is not terminated, or the
        replaced line ends in a function-like macro name and the next line that is not blank starts with ``(``.
        As in the shared preprocessor, a directive ends the text that an invocation can take in.
        """
        physical = getattr(lines, "physical", None)
        while True:
            self._invocation_continues = False
            self._joined_line_numbers = self._physical_line_numbers(
                physical, start, consumed, line_num
            )
            try:
                expanded = self._expand_macros(line, line_num, False, file_path)
            except UnterminatedInvocation:
                following = start + consumed
                if following >= len(lines) or self._is_directive_line(lines[following]):
                    raise
                line += "\n" + lines[following]
                consumed += 1
                continue
            finally:
                self._joined_line_numbers = None
            more = (
                self._lines_to_invocation_parenthesis(lines, start + consumed)
                if self._invocation_continues
                else 0
            )
            if not more:
                return expanded, consumed
            for following in range(start + consumed, start + consumed + more):
                line += "\n" + lines[following]
            consumed += more

    @staticmethod
    def _physical_line_numbers(
        physical: Optional[List[int]], start: int, consumed: int, line_num: int
    ) -> Optional[List[int]]:
        if physical is None or consumed == 1:
            return None
        numbers = []
        for count in physical[start : start + consumed]:
            numbers.append(line_num)
            line_num += count
        return numbers

    def _lines_to_invocation_parenthesis(self, lines: List[str], start: int) -> int:
        """How many lines from ``start`` to take in so that the first token after blank lines, a ``(``, joins
        the line before; 0 when that token is not ``(`` or a directive or an open block comment comes first.
        """
        index = start
        while index < len(lines):
            text = lines[index]
            if self._is_directive_line(text) or code_extent(text) < len(text):
                return 0
            code = self._strip_macro_comments(text).strip()
            if code:
                return index - start + 1 if code.startswith("(") else 0
            index += 1
        return 0

    def _join_multiline_function_macro_call(
        self, lines: List[str], start: int
    ) -> Tuple[str, int]:
        line = lines[start]
        consumed = 1
        while self._function_macro_call_balance(line) > 0 and start + consumed < len(
            lines
        ):
            next_line = lines[start + consumed]
            if next_line.lstrip().startswith("#"):
                break
            # Keep the physical line break, so a // comment ends where its line does.
            line += "\n" + next_line.lstrip()
            consumed += 1
        return line, consumed

    def _function_macro_call_balance(self, text: str) -> int:
        for match in _CALLED_NAME.finditer(text):
            macro = self.macros.get(match.group(1))
            if macro is None or not macro.is_function_like():
                continue
            balance = self._paren_balance(text[match.start() :])
            if balance > 0:
                return balance
        return 0

    def _parse_directive(self, line: str) -> Tuple[str, str]:
        match = re.match(r"#\s*([A-Za-z_][A-Za-z0-9_]*)\s*(.*)", line)
        if not match:
            return "", ""
        return match.group(1), match.group(2)

    def _evaluate_condition(
        self,
        directive: str,
        rest: str,
        line_num: int,
        file_path: Optional[str],
    ) -> bool:
        if directive in ("ifdef", "ifndef"):
            parts = self._strip_macro_comments(rest).strip().split(maxsplit=1)
            name = parts[0] if parts else ""
            defined = name in self.macros or name in self.macro_dialect.builtins
            return defined if directive == "ifdef" else not defined
        return bool(
            self._evaluate_expression(
                self._expand_macros(rest, line_num, True, file_path)
            )
        )

    def _evaluate_expression(self, expr: str) -> int:
        return int(evaluate_condition(self, expr))

    def _handle_define(self, rest: str):
        rest = rest.lstrip()
        name_match = re.match(r"[A-Za-z_][A-Za-z0-9_]*", rest)
        if not name_match:
            return
        name = name_match.group(0)
        after = rest[name_match.end() :]
        if after.startswith("("):
            params, remainder, is_variadic = self._parse_macro_params(after)
            replacement = self._strip_macro_comments(remainder.lstrip())
            self.macros[name] = Macro(
                name=name,
                params=params,
                replacement=replacement,
                is_variadic=is_variadic,
            )
        else:
            replacement = self._strip_macro_comments(after.lstrip())
            self.macros[name] = Macro(name=name, params=None, replacement=replacement)

    def _strip_macro_comments(self, text: str) -> str:
        result = ""
        i = 0
        while i < len(text):
            if text[i] in "\"'":
                literal, consumed = self._read_string(text, i)
                result += literal
                i += consumed
                continue
            if text.startswith("//", i):
                break
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                if end == -1:
                    break
                result += " "
                i = end + 2
                continue
            result += text[i]
            i += 1
        return result.rstrip()

    def _parse_macro_params(self, text: str) -> Tuple[List[str], str, bool]:
        assert text[0] == "("
        depth = 0
        params_text = ""
        i = 0
        while i < len(text):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    params_text = text[1:i]
                    remainder = text[i + 1 :]
                    break
            i += 1
        else:
            params_text = text[1:]
            remainder = ""

        params = [p.strip() for p in params_text.split(",") if p.strip()]
        is_variadic = False
        if params and params[-1] == "...":
            params[-1] = "__VA_ARGS__"
            is_variadic = True
        elif params and params[-1].endswith("..."):
            # GNU named variable argument ``rest...``: ``rest`` takes the variable arguments.
            params[-1] = params[-1][: -len("...")].strip()
            is_variadic = True
        return params, remainder, is_variadic

    def _process_include(
        self,
        rest: str,
        file_path: Optional[str],
        origin: Tuple,
        after_current: bool = False,
    ) -> List[str]:
        """The output lines of what ``#include rest`` in ``file_path`` reads. Their origins name ``origin``, the
        directive's own, as the include site. Text that comes from no other file, such as a system include kept
        for the target, maps to the directive itself. A quoted header that is neither found nor part of
        the toolkit is refused. ``after_current`` reads ``#include_next rest`` (see :meth:`_find_header`).
        """
        operand = self._include_operand(rest, origin)
        # Only passed when set: a handler that a caller overrides may not take it.
        options = {"after_current": True} if after_current else {}
        self._found_position = None
        included = self._handle_include(operand, file_path, **options)
        if included is None and operand.startswith('"'):
            header = operand[1:].partition('"')[0]
            if header not in self.toolkit_headers:
                raise self._include_error(f"'{header}' file not found", origin)
            included = self._handle_include(f"<{header}>", file_path, **options)
        if included is None:
            return []
        # The main file counts as a level, as in Clang and in the CrossGL preprocessor.
        if self._include_depth + 1 >= MAX_INCLUDE_DEPTH and self._opens_file(included):
            raise self._include_error(
                f"#include nested deeper than {MAX_INCLUDE_DEPTH} levels",
                origin,
                INCLUDE_DEPTH_CODE,
            )
        if isinstance(included, tuple):
            included_text, included_path = included
        else:
            included_text = included
            included_path = file_path
        nested_lines = self._split_logical_lines(included_text)
        self._include_depth += 1
        outer_site, self._include_site = self._include_site, origin
        outer_position = self._include_position
        self._include_position = self._found_position
        try:
            nested = self._process_lines(nested_lines, included_path)
        finally:
            self._include_depth -= 1
            self._include_site = outer_site
            self._include_position = outer_position
        if not isinstance(included, tuple) or included_path == file_path:
            nested.origins = [origin] * len(nested)
        return nested

    def _opens_file(self, included: Union[str, Tuple[str, str]]) -> bool:
        """Whether ``included`` is the text of a file. It is not for a header that is read only once and was
        read before, or for a system include that is kept for the target."""
        if not isinstance(included, tuple):
            return False
        text, path = included
        if text.startswith(PRESERVED_SYSTEM_INCLUDE_SENTINEL):
            return False
        return bool(text) or self._canonical_path(path) not in self.pragma_once_files

    def _include_operand(self, rest: str, origin: Tuple) -> str:
        """The ``"header"`` or ``<header>`` that ``#include rest`` names. Anything else is macro replaced first
        ([cpp.include]/4), as in ``#include CONFIG_HEADER``."""
        operand = self._strip_macro_comments(rest).strip()
        if not operand.startswith(('"', "<")):
            file, line, _site = origin
            operand = self._expand_macros(operand, line, False, file).strip()
        if not INCLUDE_OPERAND_RE.match(operand):
            raise self._include_error(
                '#include expects "FILENAME" or <FILENAME>', origin, DIRECTIVE_CODE
            )
        return operand

    def _include_error(
        self, reason: str, origin: Tuple, code: str = INCLUDE_CODE
    ) -> PreprocessorError:
        file, line, _site = origin
        return PreprocessorError(reason, span=SourceSpan(file, line, 1), code=code)

    def _handle_include(
        self, rest: str, file_path: Optional[str], after_current: bool = False
    ) -> Optional[Tuple[str, str]]:
        match = re.match(r"\s*([<\"])([^>\"]+)[>\"]", rest)
        if not match:
            return None
        delimiter = match.group(1)
        target = match.group(2)

        candidate = self._find_header(
            target, delimiter == '"', file_path, after_current
        )
        if candidate is not None:
            if self._canonical_path(candidate) in self.pragma_once_files:
                return "", candidate
            return self._read_source_file(candidate), candidate

        if self.strict:
            raise FileNotFoundError(f"Include not found: {target}")
        if delimiter == "<":
            return f"{PRESERVED_SYSTEM_INCLUDE_SENTINEL}<{target}>", file_path or ""
        return None

    def _find_header(
        self,
        target: str,
        quoted: bool,
        file_path: Optional[str],
        after_current: bool = False,
    ) -> Optional[str]:
        """The file that ``#include "target"`` (``quoted``) or ``#include <target>`` names: a quoted header is
        looked for next to ``file_path`` first, then on the include path. ``after_current`` searches only the
        include path entries after the one that the current file was found in, as ``#include_next`` does. A file
        that was not found through the include path searches all of it, and in the main file the directive is
        an ``#include``, as in GCC and Clang, unless that file is itself a header on the include path.
        """
        search_paths: List[Tuple[Optional[int], str]] = []
        position = self._include_position
        in_main_file = not self._include_depth and position is None
        if quoted and file_path and (not after_current or in_main_file):
            sibling = position if self.sibling_keeps_include_position else None
            search_paths.append((sibling, os.path.dirname(file_path)))
        entries = list(enumerate(self.include_paths))
        if after_current and position is not None:
            # A directory that is listed again counts once.
            start = position + 1
            searched = {self._canonical_path(base) for _, base in entries[:start]}
            entries = [
                (index, base)
                for index, base in entries[start:]
                if self._canonical_path(base) not in searched
            ]
        search_paths.extend(entries)
        for found, base in search_paths:
            candidate = os.path.join(base, target)
            if os.path.isfile(candidate):
                self._found_position = found
                return candidate
        return None

    def _position_of(self, file_path: Optional[str]) -> Optional[int]:
        """The include path entry that ``file_path``, a header the caller names directly, belongs to: the one that
        is its directory, or else the first one above it. A shader has none, wherever it is.
        """
        if not file_path or not os.fspath(file_path).lower().endswith(
            HEADER_EXTENSIONS
        ):
            return None
        directory = self._canonical_path(os.path.dirname(file_path))
        roots = [self._canonical_path(base) for base in self.include_paths]
        if directory in roots:
            return roots.index(directory)
        for index, root in enumerate(roots):
            if directory.startswith(os.path.join(root, "")):
                return index
        return None

    def _is_pragma_once(self, rest: str) -> bool:
        parts = self._strip_macro_comments(rest).strip().split()
        return bool(parts) and parts[0] == "once"

    def _canonical_path(self, filepath: str) -> str:
        return os.path.realpath(os.path.abspath(filepath))

    def _read_source_file(self, filepath: str) -> str:
        with open(filepath, "rb") as handle:
            data = handle.read()
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            return data.decode("utf-16", errors="replace")
        return data.decode("utf-8-sig", errors="replace")

    def _handle_line_directive(self, rest: str) -> Optional[Tuple[int, Optional[str]]]:
        parts = rest.strip().split()
        if not parts:
            return None
        try:
            line_number = int(parts[0])
        except ValueError:
            return None
        filename = None
        match = re.search(r'"([^"\\]*(?:\\.[^"\\]*)*)"', rest)
        if match:
            filename = match.group(1).replace(r"\\", "\\").replace(r"\"", '"')
        return line_number, filename

    def _expand_macros(
        self,
        text: str,
        line_num: int,
        in_expression: bool,
        file_path: Optional[str] = None,
        disabled_macros: Optional[Set[str]] = None,
    ) -> str:
        if in_expression:
            return expand_condition(self, text, line_num, file_path, disabled_macros)
        return expand_line(self, text, line_num, file_path, disabled_macros)

    def _read_identifier(self, text: str, start: int) -> Tuple[str, int]:
        if start < 0:
            # A regex position cannot be negative; keep str indexing semantics.
            i = start
            while i < len(text) and (text[i].isalnum() or text[i] == "_"):
                i += 1
            return text[start:i], i - start
        identifier = IDENTIFIER_CONTINUATION_RE.match(text, start).group()
        return identifier, len(identifier)

    def _read_string(self, text: str, start: int) -> Tuple[str, int]:
        quote = text[start]
        i = start + 1
        while i < len(text):
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == quote:
                return text[start : i + 1], i - start + 1
            i += 1
        return text[start:], len(text) - start

    def _stringize(self, value: str) -> str:
        collapsed = re.sub(r"\s+", " ", value.strip())
        escaped = collapsed.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'

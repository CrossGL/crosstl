"""Rust structures with constant parameters, written once for each set of arguments the program names.

Rust gives ``struct Grid<const W: usize, T>`` a layout for each ``Grid<4, f32>`` (The Rust Reference, "Generic
parameters"). CrossGL's generic structures take types only, so :func:`instantiate_structures` writes ``Grid_4_f32``,
with the methods of every ``impl`` that fits, wherever the program names ``Grid<4, f32>``. ``Grid::new()`` and
``Grid { .. }`` take the arguments from the type of the ``let``, or from the result type of the function they end.
A structure that a generic function names with its own parameters stays as it is.
"""

from __future__ import annotations

import copy
import re

from .generic_instances import _substitute, generic_parameter_names
from .RustAst import (
    ASTNode,
    FunctionCallNode,
    LetNode,
    ReturnNode,
    StructInitializationNode,
)

__all__ = ["instantiate_structures"]

_WORD = re.compile(r"[A-Za-z_]\w*")
_INTEGER = re.compile(r"(\d[\d_]*)(?:[iu](?:8|16|32|64|128|size))?")
_MOST_INSTANCES = 256


def _split(text):
    """``(arguments, end)`` of the ``<...>`` that ``text`` starts with, or ``None``."""
    depth, parts, previous = 0, [""], ""
    for index, character in enumerate(text):
        if character in "<([{":
            depth += 1
            if depth == 1:
                continue
        elif character in ")]}" or (character == ">" and previous != "-"):
            depth -= 1
            if not depth:
                return [part.strip() for part in parts if part.strip()], index + 1
        previous = character
        if character == "," and depth == 1:
            parts.append("")
        else:
            parts[-1] += character
    return None


class _Structures:
    def __init__(self, program):
        self.program = program
        self.templates = {
            structure.name: structure
            for structure in program.structs or []
            if any(
                str(item).split()[:1] == ["const"]
                for item in getattr(structure, "generics", None) or []
            )
        }
        self.implementations = {name: [] for name in self.templates}
        for block in program.impl_blocks or []:
            name = str(block.struct_name).partition("<")[0].strip()
            if name in self.templates and block.generics:
                self.implementations[name].append(block)
        self.integers = {}
        for constant in program.global_variables or []:
            match = _INTEGER.fullmatch(str(getattr(constant, "value", None)))
            if match and hasattr(constant, "const_type"):
                self.integers[constant.name] = match[1].replace("_", "")
        self.taken = {
            getattr(item, "name", None)
            for item in (*(program.structs or []), *(program.functions or []))
        }
        self.made, self.pending = {}, []
        self.names = re.compile(
            rf"(?<![\w.])({'|'.join(map(re.escape, self.templates))})\s*(?:::\s*)?(?=<)"
        )

    def argument(self, text):
        text = text.strip()
        while text.startswith("{") and text.endswith("}"):
            text = text[1:-1].strip()
        match = _INTEGER.fullmatch(text)
        if match:
            return match[1].replace("_", "")
        return self.integers[text] if text in self.integers else text

    def instance(self, name, arguments):
        """The name of the structure ``name`` for ``arguments``, or ``None`` where they are too few or too many."""
        template = self.templates[name]
        parameters = [str(item) for item in template.generics]
        names = list(generic_parameter_names(parameters))
        parameters = [item for item in parameters if not item.strip().startswith("'")]
        arguments = [item for item in arguments if not item.startswith("'")]
        for parameter in parameters[len(arguments) :]:
            default = parameter.partition("=")[2]
            if not default:
                return None
            arguments.append(default)
        if len(arguments) != len(names):
            return None
        arguments = tuple(map(self.argument, arguments))
        if (name, arguments) in self.made:
            return self.made[name, arguments]
        if len(self.made) >= _MOST_INSTANCES:
            return None
        stem = re.sub(r"\W+", "_", "_".join((name, *arguments))).strip("_")
        made, index = stem, 1
        while made in self.taken:
            made, index = f"{stem}_{index}", index + 1
        self.taken.add(made)
        self.made[name, arguments] = made
        structure = _substitute(copy.deepcopy(template), dict(zip(names, arguments)))
        structure.name, structure.generics = made, []
        blocks = []
        for block in self.implementations[name]:
            values = self.bound(block, arguments)
            if values is not None:
                block = _substitute(copy.deepcopy(block), values)
                block.struct_name, block.generics = made, []
                blocks.append(block)
        self.pending.append((name, structure, blocks))
        return made

    def bound(self, block, arguments):
        """The parameters of ``block`` for a structure with ``arguments``, or ``None`` where it does not fit."""
        pattern = str(block.struct_name)
        found = _split(pattern[pattern.index("<") :]) if "<" in pattern else None
        names, values = generic_parameter_names(block.generics), {}
        patterns = (
            [item for item in found[0] if not item.startswith("'")] if found else []
        )
        if len(patterns) != len(arguments):
            return None
        for item, argument in zip(patterns, arguments):
            if item in names:
                values[item] = argument
            elif self.argument(item) != argument:
                return None
        return values

    def text(self, text, own):
        """``text`` with every structure that it names with arguments as its instance; ``own`` are generic names."""
        done, start = "", 0
        while (match := self.names.search(text, start)) is not None:
            found = _split(text[match.end() :])
            if found is None:
                break
            arguments = [self.text(item, own) for item in found[0]]
            made = None
            if not any(
                word in own for item in arguments for word in _WORD.findall(item)
            ):
                made = self.instance(match[1], arguments)
            end = match.end() + found[1]
            done += text[start : match.start()] + (made or text[match.start() : end])
            start = end
        return done + text[start:]

    def expected(self, value, type_name):
        """``value`` with the structure that ``type_name`` tells, where it names it without arguments."""
        if type_name not in self.made.values():
            return
        template = next(
            name for (name, _a), made in self.made.items() if made == type_name
        )
        if (
            isinstance(value, StructInitializationNode)
            and value.struct_name == template
        ):
            value.struct_name = type_name
        elif isinstance(value, FunctionCallNode) and isinstance(value.name, str):
            if value.name.startswith(f"{template}::"):
                value.name = type_name + value.name[len(template) :]

    def visit(self, node, own, result=None):
        if isinstance(node, str):
            return self.text(node, own) if "<" in node else node
        if isinstance(node, list):
            node[:] = [self.visit(item, own, result) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.visit(item, own, result) for item in node)
        if not isinstance(node, ASTNode):
            return node
        own = own | set(generic_parameter_names(getattr(node, "generics", None)))
        if hasattr(node, "return_type") and hasattr(node, "body"):
            result = node.return_type = self.visit(node.return_type, own)
        for name, value in list(vars(node).items()):
            setattr(node, name, self.visit(value, own, result))
        if isinstance(node, LetNode):
            self.expected(node.value, node.vtype)
        elif isinstance(node, ReturnNode):
            self.expected(node.value, result)
        elif hasattr(node, "return_type") and isinstance(node.body, list) and node.body:
            self.expected(node.body[-1], result)
            for item in node.body:
                if isinstance(item, LetNode) and item.name == node.body[-1]:
                    self.expected(item.value, result)
        return node

    def run(self):
        program = self.program
        own = {
            id(item)
            for item in (
                *self.templates.values(),
                *(
                    block
                    for blocks in self.implementations.values()
                    for block in blocks
                ),
            )
        }
        for name, value in list(vars(program).items()):
            if isinstance(value, list):
                value[:] = [
                    item if id(item) in own else self.visit(item, frozenset())
                    for item in value
                ]
        instances = {name: [] for name in self.templates}
        while self.pending:
            name, structure, blocks = self.pending.pop(0)
            self.visit(structure, frozenset())
            self.visit(blocks, frozenset())
            instances[name].append(structure)
            program.impl_blocks.extend(blocks)
        program.structs = [
            item
            for structure in program.structs
            for item in instances.get(structure.name) or [structure]
        ]
        program.impl_blocks = [
            block
            for block in program.impl_blocks
            if not (
                id(block) in own
                and instances[str(block.struct_name).partition("<")[0].strip()]
            )
        ]


def instantiate_structures(program) -> None:
    """Write the structures of ``program`` with constant parameters once for each use."""
    structures = _Structures(program)
    if structures.templates:
        structures.run()

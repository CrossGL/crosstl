"""Array parameters of CUDA, HIP and OpenCL C functions, which are pointers to the caller's elements.

C and C++ adjust a parameter declared ``T v[3]``, ``T v[]`` or ``T m[2][3]`` to a pointer to its first element (C99
6.7.5.3 paragraph 7, C++17 [dcl.fct]/5), so what the function writes through it stays in the caller's array. An
array parameter of a CrossGL function is a copy, so a write imported that way was lost.

:func:`adjust_array_parameters` respells such a parameter before the program is converted, by what its calls pass:

* a function every call of which passes a whole array of the parameter's own extents takes it as ``T (&v)[3]``, which
  :class:`~.reference_parameters.ReferenceParameters` imports as ``inout`` where the function writes it and by value
  where it only reads it. The array is a local of the caller, a member of one, or such a parameter of the caller;
* any other call, as one that passes a pointer, shared memory, or an array of another length, gets the pointer
  ``T* v`` that the parameter is;
* a function that changes the parameter itself, ``v = w`` or ``++v``, takes its address or passes it as a
  ``T *&``, gets the pointer as well: the caller's array stays as it is;
* ``T v[]`` has the extents that its calls pass, where all of them agree;
* a parameter with several extents, whose pointer would point to arrays, stays a reference when the function writes
  it, and unchanged otherwise.
"""

from __future__ import annotations

import re

from ..common_ast import (
    AssignmentNode,
    FunctionCallNode,
    MemberAccessNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
)
from .array_pointers import index_array_pointers, point_to_kernel_arrays
from .reference_parameters import (
    _STORAGE_QUALIFIERS,
    _parameter_name,
    _parameter_type,
    _parameters,
    _program_parts,
    _root,
    _short_name,
    _walk,
)

__all__ = ["adjust_array_parameters"]

_ARRAY = re.compile(r"(?P<element>[^\[\]&*()]+?)\s*(?P<extents>(?:\[[^\[\]]*\]\s*)+)")
_STEPS = ("++", "--")


def _extents(type_text):
    """The extents of the array type ``type_text`` as written, or ``None`` for another type."""
    match = _ARRAY.fullmatch(str(type_text or "").strip())
    if match is None:
        return None
    return re.findall(r"\[([^\[\]]*)\]", re.sub(r"\s+", "", match["extents"]))


def _set_type(parameter, text):
    if isinstance(parameter, dict):
        parameter["type"] = text
    else:
        parameter.vtype = text


def _is_kernel(function):
    return type(function).__name__ == "KernelNode"


class _ArrayParameters:
    def __init__(self, program, moved):
        self.moved = moved
        self.functions = _program_parts(program)[0]
        self.by_name = {}
        self.candidates = {}
        for function in self.functions:
            self.by_name.setdefault(_short_name(function.name), []).append(function)
            # An entry point's arrays are its launch arguments.
            self.candidates[id(function)] = {
                _parameter_name(parameter): (parameter, extents)
                for parameter in ([] if _is_kernel(function) else _parameters(function))
                if (extents := _extents(_parameter_type(parameter))) is not None
            }
        self.found = any(self.candidates.values())
        if not self.found:
            return
        self.members = {}
        for node in _walk(program):
            if isinstance(node, StructNode):
                for member in getattr(node, "members", None) or []:
                    if isinstance(member, VariableNode):
                        self.members.setdefault(str(member.name), []).append(
                            _extents(member.vtype)
                        )
        self.locals = {
            id(function): self._local_arrays(function) for function in self.functions
        }
        self.pointers, self.changed = set(), set()

    def _local_arrays(self, function):
        """The arrays and values that ``function`` declares in its own frame, by name, with their extents."""
        found = {}
        for parameter in _parameters(function):
            text = _parameter_type(parameter)
            if "*" not in text and "[" not in text:
                found[_parameter_name(parameter)] = None
        for node in _walk(getattr(function, "body", None)):
            if type(node) is VariableNode:
                qualifiers = {str(q) for q in getattr(node, "qualifiers", None) or []}
                text = str(getattr(node, "vtype", "") or "")
                if (
                    "*" in text
                    or (qualifiers | set(text.split())) & _STORAGE_QUALIFIERS
                ):
                    found.pop(str(node.name), None)
                else:
                    found[str(node.name)] = _extents(text)
        return found

    def passed_extents(self, function, argument):
        """The extents of the whole array ``argument`` of ``function``'s own that a call passes, or ``None``."""
        if isinstance(argument, str):
            name = argument.strip()
            if name in self.locals[id(function)]:
                return self.locals[id(function)][name]
            if (id(function), name) in self.pointers:
                return None
            candidate = self.candidates[id(function)].get(name)
            return candidate[1] if candidate else None
        if (
            isinstance(argument, MemberAccessNode)
            and getattr(argument, "operator", ".") == "."
            and not getattr(argument, "is_pointer", False)
            and _root(argument) in self.locals[id(function)]
        ):
            declared = self.members.get(str(argument.member)) or [None]
            return declared[0] if all(d == declared[0] for d in declared) else None
        return None

    def calls(self):
        """``(caller, callee, position, argument)`` of each argument passed to an array parameter."""
        for caller in self.functions:
            for node in _walk(getattr(caller, "body", None)):
                if not isinstance(node, FunctionCallNode):
                    continue
                arguments = list(getattr(node, "args", None) or [])
                for callee in self.by_name.get(_short_name(node.name), ()):
                    parameters = _parameters(callee)
                    if len(parameters) < len(arguments):
                        continue
                    for parameter, argument in zip(parameters, arguments):
                        name = _parameter_name(parameter)
                        if name in self.candidates[id(callee)]:
                            yield caller, callee, name, argument

    def _find_lengths(self, passed):
        """Give ``T v[]`` the one length that every call passes; without one it is a pointer."""
        given = {}
        for caller, callee, name, argument in passed:
            given.setdefault((id(callee), name), []).append((caller, argument))
        unsized = {
            (id(function), name)
            for function in self.functions
            for name, (_, extents) in self.candidates[id(function)].items()
            if not extents[0] and (id(function), name) not in self.moved | self.pointers
        }
        found = True
        while found:
            found = False
            for key in sorted(unsized):
                parameter, extents = self.candidates[key[0]][key[1]]
                lengths = [
                    self.passed_extents(caller, argument)
                    for caller, argument in given.get(key, ())
                ]
                if (
                    lengths
                    and lengths[0]
                    and lengths[0][0]
                    and lengths[0][1:] == extents[1:]
                    and all(length == lengths[0] for length in lengths)
                ):
                    self.candidates[key[0]][key[1]] = (parameter, lengths[0])
                    unsized.discard(key)
                    found = True
        self.pointers |= unsized | self.moved

    def _find_moved(self):
        """The array parameters that their function changes as the pointers they are, not what they point to."""
        for function in self.functions:
            names = self.candidates[id(function)]
            for node in _walk(getattr(function, "body", None)) if names else ():
                if isinstance(node, FunctionCallNode):
                    self.changed |= {
                        (id(function), name)
                        for name in self._pointer_references(node)
                        if name in names
                    }
                    continue
                if isinstance(node, AssignmentNode):
                    target = node.left
                elif hasattr(node, "operand") and (
                    str(getattr(node, "op", "")) == "&"
                    or any(step in str(getattr(node, "op", "")) for step in _STEPS)
                ):
                    target = node.operand
                else:
                    continue
                if not isinstance(target, str) or target.strip() not in names:
                    continue
                self.changed.add((id(function), target.strip()))
                value = str(getattr(node, "right", None) or "").strip()
                if len(names[target.strip()][1]) > 1 and value in names:
                    # Both are pointers to rows then, which have one type.
                    self.changed.add((id(function), value))
        self.pointers |= self.changed

    def _pointer_references(self, call):
        """The names that ``call`` passes to a parameter ``T *&``, which can change the pointer."""
        for callee in self.by_name.get(_short_name(call.name), ()):
            for parameter, argument in zip(_parameters(callee), call.args or []):
                text = "".join(_parameter_type(parameter).split())
                if isinstance(argument, str) and re.search(r"\*(const)?&", text):
                    yield argument.strip()

    def find_pointers(self):
        self._find_moved()
        passed = list(self.calls())
        self._find_lengths(passed)
        changed = True
        while changed:
            changed = False
            for caller, callee, name, argument in passed:
                key = (id(callee), name)
                if key in self.pointers:
                    continue
                if (
                    self.passed_extents(caller, argument)
                    != self.candidates[id(callee)][name][1]
                ):
                    self.pointers.add(key)
                    changed = True

    def written(self):
        """The array parameters that their function writes, itself or through a function it passes them to."""
        written, passed = set(), []
        for function in self.functions:
            names = self.candidates[id(function)]
            if not names:
                continue
            for node in _walk(getattr(function, "body", None)):
                targets = []
                if isinstance(node, AssignmentNode):
                    targets = [node.left]
                elif hasattr(node, "operand") and (
                    any(step in str(getattr(node, "op", "")) for step in _STEPS)
                    or (isinstance(node, UnaryOpNode) and node.op == "&")
                ):
                    targets = [node.operand]
                elif isinstance(node, FunctionCallNode):
                    for position, argument in enumerate(node.args or []):
                        root = _root(argument)
                        if root in names:
                            passed.append((function, root, node, position, argument))
                written |= {
                    (id(function), _root(target))
                    for target in targets
                    if _root(target) in names
                }
        changed = True
        while changed:
            changed = False
            for function, name, node, position, argument in passed:
                key = (id(function), name)
                if key not in written and self._may_write(
                    node, position, argument, written
                ):
                    written.add(key)
                    changed = True
        return written

    def _may_write(self, node, position, argument, written):
        callees = self.by_name.get(_short_name(node.name), ())
        for callee in callees:
            parameters = _parameters(callee)
            if position >= len(parameters):
                continue
            text = _parameter_type(parameters[position])
            if "const" in text.split():
                continue
            if "*" in text or "&" in text:
                return True
            if (id(callee), _parameter_name(parameters[position])) in written:
                return True
        # A built-in that takes the array itself, such as ``memcpy``, may write it.
        return not callees and isinstance(argument, str)

    def respell(self):
        self.find_pointers()
        written = self.written()
        for function in self.functions:
            for name, (parameter, extents) in self.candidates[id(function)].items():
                match = _ARRAY.fullmatch(_parameter_type(parameter).strip())
                element = match["element"]
                key = (id(function), name)
                if key in self.changed or (
                    key in self.pointers and not (len(extents) > 1 and extents[0])
                ):
                    rest = "".join(f"[{extent}]" for extent in extents[1:])
                    _set_type(parameter, f"{element} {f'(*){rest}' if rest else '*'}")
                elif extents[0]:
                    dimensions = "".join(f"[{extent}]" for extent in extents)
                    reference = "& " if key in written else ""
                    _set_type(parameter, f"{element} {reference}{dimensions}")


def adjust_array_parameters(program):
    """Give the array parameters of ``program``'s functions the references or pointers they stand for."""
    point_to_kernel_arrays(program)
    moved = index_array_pointers(program)
    parameters = _ArrayParameters(program, moved)
    if parameters.found:
        parameters.respell()
